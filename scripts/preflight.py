"""Check a training machine and a config before a long run, and measure throughput.

Checks: GPU and bfloat16 support, fast Gated DeltaNet kernels, data files and
images (counts per split and stream), answer labels as single tokens, and the
longest prompt against data.max_length. With --bench, runs a few training
micro-steps per batch size (forward + backward, no optimizer update) and
reports seconds per step, peak memory and the projected time of the run.

Usage:
    .venv-train/bin/python scripts/preflight.py configs/train_qwen3.5-4b_v2.yaml
    .venv-train/bin/python scripts/preflight.py configs/train_qwen3.5-4b_v2.yaml --bench --batch-sizes 4 8 16

Exit code 1 when a check fails (warnings do not fail).
"""
import argparse
import collections
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.config import load_config  # noqa: E402
from src.training.data import DecisionCollator, DecisionDataset, load_splits  # noqa: E402
from src.training.evaluation import to_device  # noqa: E402
from src.training.model import (DTYPES, decision_logits, decision_loss, label_token_ids,  # noqa: E402
                                load_model, load_processor)
from src.training.prompting import chat_messages  # noqa: E402

FAILED = []


def check(ok, msg, warn_only=False):
    tag = "ok  " if ok else ("WARN" if warn_only else "FAIL")
    print(f"[{tag}] {msg}", flush=True)
    if not ok and not warn_only:
        FAILED.append(msg)


def check_environment(cfg):
    import transformers

    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}")
    cuda = torch.cuda.is_available()
    check(cuda, "CUDA available")
    if cuda:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"      GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB, sm_{p.major}{p.minor}")
        if cfg["model"].get("dtype") == "bfloat16":
            check(torch.cuda.is_bf16_supported(), "bfloat16 supported (model.dtype)")
        free, _ = torch.cuda.mem_get_info()
        check(free / 2**30 >= 20 or "0.8B" in cfg["model"]["name"],
              f"free GPU memory {free / 2**30:.1f} GB (4B LoRA wants >= 20 GB)", warn_only=True)
    for mod, what in (("fla", "flash-linear-attention"), ("causal_conv1d", "causal-conv1d")):
        try:
            importlib.import_module(mod)
            check(True, f"{what} installed")
        except Exception as e:  # ImportError, or a CUDA build mismatch
            check(False, f"{what} not usable ({type(e).__name__}): Gated DeltaNet falls back to the "
                         "slow PyTorch path", warn_only=True)
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    print(f"      HF cache: {hf}")


def check_data(cfg):
    t = time.time()
    splits, stats = load_splits(cfg["data"])
    print(f"      loaded in {time.time() - t:.0f} s")
    for split, recs in splits.items():
        c = collections.Counter(f"{r['_stream']}:{r['qtype']}" for r in recs)
        print(f"      {split:5s} {len(recs):7d}  {dict(sorted(c.items()))}")
    missing_files = [k for k in stats if k.startswith("missing_file:")]
    check(not missing_files, f"all data files present {missing_files[:5]}")
    for stream in cfg["data"]["streams"]:
        n = sum(1 for r in splits["train"] if r["_stream"] == stream)
        check(n > 0, f"stream {stream}: {n} train questions")
    unavailable = {k: v for k, v in stats.items() if k.endswith("image_unavailable")}
    check(not unavailable, f"images resolved (unavailable: {unavailable})", warn_only=True)
    invalid = {k: v for k, v in stats.items() if k.endswith(":invalid")}
    check(not invalid, f"no invalid records {invalid}")
    check(len(splits["val"]) > 0 and len(splits["test"]) > 0, "val and test not empty")
    return splits


def image_tokens(processor, image):
    out = processor.image_processor(images=[image.convert("RGB")], return_tensors="pt")
    merge = getattr(processor.image_processor, "merge_size", 2)
    return int(out["image_grid_thw"].prod()) // (merge * merge)


def check_lengths(cfg, processor, splits, sample):
    """Longest prompt (text tokens + image tokens) against data.max_length."""
    recs = [r for s in splits.values() for r in s]
    if sample and sample < len(recs):
        random.Random(0).shuffle(recs)
        recs = recs[:sample]
    tok, worst = processor.tokenizer, collections.defaultdict(int)
    n_img = {}
    for r in recs:
        has_img = r["_image_path"] is not None
        text = processor.apply_chat_template(chat_messages(r, has_img, cfg["data"].get("include_state", True)),
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n = len(tok(text)["input_ids"])
        if has_img:
            with Image.open(r["_image_path"]) as im:  # reads the header only, unless the size is new
                if im.size not in n_img:
                    n_img[im.size] = image_tokens(processor, im)
                n += n_img[im.size]
        worst[r["source"]] = max(worst[r["source"]], n)
    longest = max(worst.values())
    print(f"      longest prompt per source ({len(recs)} checked): {dict(sorted(worst.items()))}")
    limit = cfg["data"].get("max_length")
    check(limit is None or longest <= limit, f"longest prompt {longest} <= data.max_length {limit}")


def bench(cfg, processor, splits, batch_sizes, steps):
    device = torch.device("cuda")
    collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                include_state=cfg["data"].get("include_state", True),
                                max_length=cfg["data"].get("max_length"))
    model = load_model(cfg["model"], cfg["lora"]).to(device)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.train()
    amp = DTYPES[cfg["model"].get("dtype", "bfloat16")]
    # Longest prompts first: the measured peak memory is then an upper bound.
    recs = sorted(splits["train"], key=lambda r: (r["_image_path"] is not None, len(json.dumps(r))),
                  reverse=True)
    tcfg = cfg["train"]
    results = []
    for bs in batch_sizes:
        loader = torch.utils.data.DataLoader(DecisionDataset(recs[: bs * (steps + 1)]), batch_size=bs,
                                             collate_fn=collator, num_workers=2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times = []
        try:
            for i, (batch, _) in enumerate(loader):
                if i > steps:
                    break
                torch.cuda.synchronize()
                t = time.time()
                batch = to_device(batch, device)
                with torch.autocast("cuda", dtype=amp):
                    loss = decision_loss(decision_logits(model, batch), batch["target"])
                loss.backward()
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if i > 0:  # the first step includes kernel compilation / autotuning
                    times.append(time.time() - t)
        except torch.cuda.OutOfMemoryError:
            print(f"      batch {bs}: out of memory", flush=True)
            model.zero_grad(set_to_none=True)
            break
        sec = sum(times) / len(times)
        accum = max(1, round(tcfg["batch_size"] * tcfg.get("grad_accum", 1) / bs))
        hours = sec * accum * tcfg["max_steps"] / 3600
        peak = torch.cuda.max_memory_allocated() / 2**30
        results.append({"batch_size": bs, "sec_per_micro_step": round(sec, 3), "peak_mem_gb": round(peak, 2),
                        "grad_accum_for_same_effective_batch": accum, "projected_hours": round(hours, 2)})
        print(f"      batch {bs}: {sec:.2f} s/micro-step, peak {peak:.1f} GB, "
              f"grad_accum {accum} -> {tcfg['max_steps']} steps in ~{hours:.1f} h (worst-case lengths)",
              flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--length-sample", type=int, default=50000,
                        help="questions checked for prompt length (0 = all)")
    parser.add_argument("--bench", action="store_true", help="also measure training throughput")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--bench-steps", type=int, default=5)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    print("== environment")
    check_environment(cfg)
    print("== data")
    splits = check_data(cfg)
    print("== model and prompts")
    processor = load_processor(cfg["model"])
    try:
        label_token_ids(processor.tokenizer)
        check(True, "answer labels are single tokens")
    except ValueError as e:
        check(False, str(e))
    check_lengths(cfg, processor, splits, args.length_sample)
    if args.bench and torch.cuda.is_available() and not FAILED:
        print("== throughput (forward + backward)")
        results = bench(cfg, processor, splits, args.batch_sizes or [cfg["train"]["batch_size"]],
                        args.bench_steps)
        out = Path(cfg["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "preflight_bench.json", "w") as f:
            json.dump(results, f, indent=1)
    print("== result:", "FAILED: " + "; ".join(FAILED) if FAILED else "all checks passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
