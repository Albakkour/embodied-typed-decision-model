"""Train LoRA adapters on the typed-decision mixture.

Usage:
    .venv-train/bin/python scripts/train.py configs/train_smoke_v2.yaml
    .venv-train/bin/python scripts/train.py configs/train_qwen3.5-4b_v2.yaml --set train.max_steps=2000
    .venv-train/bin/python scripts/train.py configs/train_qwen3.5-4b_v2.yaml --resume none   # start over

Writes to <output_dir>: config.yaml, data_stats.json, train_log.jsonl,
checkpoint-<step>/ (adapter + trainer_state.pt, the last `train.keep_last` kept),
best/ (adapter with the lowest mean validation NLL) and final/.

By default the run resumes from the latest complete checkpoint in <output_dir>,
so a job that hit its time limit can simply be started again. SIGTERM and
SIGUSR1 (sent by SLURM before the time limit) save a checkpoint and exit with
code 3.

A config with `init_adapter: <adapter folder>` starts from that adapter's weights (fresh optimizer and
step counter), for short continued fine-tuning on a new mixture.
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.checkpoint import (STATE_FILE, prune_checkpoints, resolve_resume,  # noqa: E402
                                     save_best, validation_score)
from src.training.config import load_config  # noqa: E402
from src.training.data import DecisionCollator, DecisionDataset, load_splits, stream_weights  # noqa: E402
from src.training.evaluation import collect_logits, report, to_device  # noqa: E402
from src.training.model import (DTYPES, decision_logits, decision_loss, label_token_ids,  # noqa: E402
                                load_model, load_processor, trainable_summary)

EXIT_INTERRUPTED = 3


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


class StopFlag:
    """Set by SIGTERM / SIGUSR1; the loop checks it after each optimizer step."""

    def __init__(self):
        self.raised = None
        self.pid = os.getpid()
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, self.handle)

    def handle(self, signum, _frame):
        if os.getpid() != self.pid:  # a DataLoader worker (forked with this handler): just stop
            os._exit(0)
        self.raised = signal.Signals(signum).name
        print(f"received {self.raised}: saving a checkpoint at the next step", flush=True)


def save_checkpoint(model, optimizer, scheduler, scaler, out_dir, step, best_score, keep_last):
    path = out_dir / f"checkpoint-{step}"
    model.save_pretrained(path)
    # trainer_state.pt is written last: its presence marks the checkpoint as complete.
    torch.save({"step": step, "best_score": best_score,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}},
               path / (STATE_FILE + ".tmp"))
    os.replace(path / (STATE_FILE + ".tmp"), path / STATE_FILE)
    removed = prune_checkpoints(out_dir, keep_last)
    return path, removed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--set", action="append", default=[], help="override, e.g. train.lr=1e-4")
    parser.add_argument("--resume", default="auto",
                        help="auto (latest checkpoint in output_dir), none, or a checkpoint folder")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    tcfg = cfg["train"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = resolve_resume(out_dir, args.resume)
    if resume is None and (out_dir / "final").exists() and args.resume == "auto":
        sys.exit(f"{out_dir / 'final'} exists: this run is finished (pass --resume none to start over "
                 "in the same folder, or change output_dir)")
    with open(out_dir / ("config.yaml" if resume is None else f"config_resume_{resume.name}.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    random.seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    torch.manual_seed(tcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    splits, stats = load_splits(cfg["data"])
    stats.update({f"n_{k}": len(v) for k, v in splits.items()})
    with open(out_dir / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in stats.items() if k.startswith("n_")}))
    if not splits["train"]:
        sys.exit("no training records; check data.root, data.streams and image_roots")

    processor = load_processor(cfg["model"])
    collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                include_state=cfg["data"].get("include_state", True),
                                max_length=cfg["data"].get("max_length"))
    # init_adapter (config key): start a new run from a trained adapter's weights, with a fresh optimizer,
    # schedule and step counter (continued fine-tuning); a checkpoint of this run still takes precedence.
    init = cfg.get("init_adapter")
    if init and resume is None and not (Path(init) / "adapter_config.json").exists():
        sys.exit(f"init_adapter {init} has no adapter_config.json")
    start_from = str(resume) if resume else init
    if init and resume is None:
        print(f"initialising LoRA weights from {init}", flush=True)
    model = load_model(cfg["model"], cfg["lora"], adapter_path=start_from).to(device)
    # Trainable (LoRA) weights in fp32; the frozen backbone stays in its dtype.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    summary = trainable_summary(model)
    print(json.dumps(summary))
    assert summary["trainable"] > 0, "no trainable parameters"
    assert summary["trainable_in_visual"] == 0, "vision tower must stay frozen"

    total_steps = tcfg["max_steps"]
    accum = tcfg.get("grad_accum", 1)
    bs = tcfg["batch_size"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_lambda(s, tcfg.get("warmup_steps", 0), total_steps))
    amp_dtype = DTYPES[cfg["model"].get("dtype", "bfloat16")] if device.type == "cuda" else None
    if amp_dtype == torch.float32:
        amp_dtype = None
    if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        sys.exit("this GPU has no bfloat16; use --set model.dtype=float16")
    # fp16 only (bf16 needs no scaler). With fp16 weights the backward pass of Qwen3.5
    # overflows from a loss scale of 2^8 on (measured on the 0.8B smoke run); the default
    # initial scale (2^16) would skip the first optimizer steps.
    scaler = torch.amp.GradScaler(init_scale=2.0**6, enabled=amp_dtype == torch.float16)

    start_step, best_score = 0, float("inf")
    if resume is not None:
        state = torch.load(resume / STATE_FILE, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_step, best_score = state["step"], state["best_score"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        if state["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        print(f"resumed from {resume} at step {start_step}", flush=True)
    if start_step >= total_steps:
        sys.exit(f"checkpoint step {start_step} >= max_steps {total_steps}; nothing to do")

    # A resumed run draws a fresh sample stream (seeded by the start step) for the remaining steps.
    sample_seed = tcfg["seed"] + 1_000_003 * start_step
    weights = stream_weights(splits["train"], {s: v["weight"] for s, v in cfg["data"]["streams"].items()})
    sampler = WeightedRandomSampler(weights, num_samples=(total_steps - start_step) * accum * bs,
                                    replacement=True, generator=torch.Generator().manual_seed(sample_seed))
    workers = tcfg.get("num_workers", 2)
    loader_kw = dict(collate_fn=collator, num_workers=workers, pin_memory=device.type == "cuda",
                     persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)
    train_loader = DataLoader(DecisionDataset(splits["train"], shuffle_choice_options=True, seed=sample_seed),
                              batch_size=bs, sampler=sampler, **loader_kw)
    # Fixed random subset, so every stream and question type shows up in the val metrics.
    val_records = list(splits["val"])
    random.Random(tcfg["seed"]).shuffle(val_records)
    val_records = val_records[: tcfg.get("max_eval_records", 2000)]
    val_loader = DataLoader(DecisionDataset(val_records), batch_size=tcfg.get("eval_batch_size", bs), **loader_kw)

    stop = StopFlag()
    log = open(out_dir / "train_log.jsonl", "a")
    log.write(json.dumps({"event": "start", "step": start_step, "resume": str(resume) if resume else None,
                          "n_train": len(splits["train"]), "effective_batch": bs * accum,
                          "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}) + "\n")
    eval_every, keep_last = tcfg.get("eval_every", 500), tcfg.get("keep_last", 3)
    step, micro, running, t0, t_last, step_last = start_step, 0, [], time.time(), time.time(), start_step
    model.train()
    for batch, _ in train_loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = decision_loss(decision_logits(model, batch), batch["target"]) / accum
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        scaler.scale(loss).backward()
        running.append(loss.item() * accum)
        micro += 1
        if micro % accum:
            continue
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        if step % tcfg.get("log_every", 10) == 0 or step == total_steps:
            now = time.time()
            sec_per_step = (now - t_last) / max(step - step_last, 1)
            entry = {"step": step, "loss": float(np.mean(running)), "grad_norm": float(grad_norm),
                     "lr": scheduler.get_last_lr()[0], "sec": round(now - t0, 1),
                     "sec_per_step": round(sec_per_step, 2),
                     "eta_min": round(sec_per_step * (total_steps - step) / 60, 1)}
            if device.type == "cuda":
                entry["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            running, t_last, step_last = [], now, step
        done = step >= total_steps
        if step % eval_every == 0 or done:
            metrics = report(collect_logits(model, val_loader, device, amp_dtype))
            val = {k: v for k, v in metrics.items() if k.endswith("/ALL")}
            score = validation_score(metrics)
            path, removed = save_checkpoint(model, optimizer, scheduler, scaler, out_dir, step,
                                            min(best_score, score), keep_last)
            if score < best_score:
                best_score = score
                save_best(path, out_dir, step, score, metrics)
            entry = {"step": step, "val_score": score, "best_score": best_score, "val": val,
                     "removed": removed}
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            model.train()
        elif stop.raised:
            save_checkpoint(model, optimizer, scheduler, scaler, out_dir, step, best_score, keep_last)
        if stop.raised and not done:
            log.write(json.dumps({"event": "interrupted", "signal": stop.raised, "step": step}) + "\n")
            log.close()
            print(f"stopped at step {step}; rerun the same command to resume", flush=True)
            sys.exit(EXIT_INTERRUPTED)
        if done:
            break
    model.save_pretrained(out_dir / "final")
    log.write(json.dumps({"event": "done", "step": step, "best_score": best_score}) + "\n")
    log.close()
    print(f"done: {out_dir / 'final'} (best val score {best_score:.4f} in {out_dir / 'best'})")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
