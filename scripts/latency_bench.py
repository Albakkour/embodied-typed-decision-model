"""Single-request decision latency: one question with one camera image, batch 1, as on a robot.

Measures the time of one forward pass that returns the answer distribution (processor + model + softmax
over the candidate labels), after warm-up, on real test records. Reports p50 / p90 / mean in ms and peak
GPU memory. This stands in for the spec's Jetson measurement (d1 protocol) on the hardware at hand.

Usage:
    .venv-train/bin/python scripts/latency_bench.py configs/train_qwen3.5-4b_v2.yaml \
        --adapter runs/qwen3.5-4b-lora_v2/best --n 100
    .venv-train/bin/python scripts/latency_bench.py configs/train_qwen3.5-0.8b_v2.yaml --set model.dtype=float16
Writes <adapter or output_dir>/latency.json.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.config import load_config  # noqa: E402
from src.training.data import DecisionCollator, DecisionDataset, load_splits  # noqa: E402
from src.training.model import DTYPES, decision_logits, label_token_ids, load_model, load_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--n", type=int, default=100, help="timed requests")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--merge", action="store_true", help="merge LoRA into the weights (deployment form)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    device = torch.device("cuda")

    splits, _ = load_splits(cfg["data"])
    records = [r for r in splits["test"] if len(r.get("_image_paths") or []) == 1]
    random.Random(0).shuffle(records)
    records = records[: args.n + args.warmup]
    processor = load_processor(cfg["model"])
    collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                include_state=cfg["data"].get("include_state", True))
    model = load_model(cfg["model"], adapter_path=args.adapter)
    if args.merge and args.adapter:
        model = model.merge_and_unload()
    model = model.to(device).eval()
    dtype = DTYPES[cfg["model"].get("dtype", "bfloat16")]
    dataset = DecisionDataset(records)

    times = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        for i in range(len(records)):
            item = dataset[i]  # image decoding is not timed (the camera frame is already in memory)
            torch.cuda.synchronize()
            start = time.perf_counter()
            batch, _ = collator([item])
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            probs = torch.softmax(decision_logits(model, batch), dim=-1)
            probs.cpu()
            torch.cuda.synchronize()
            if i >= args.warmup:
                times.append((time.perf_counter() - start) * 1000)
    t = np.array(times)
    result = {"model": cfg["model"]["name"], "adapter": args.adapter, "merged": bool(args.merge and args.adapter),
              "gpu": torch.cuda.get_device_name(), "dtype": str(dtype).replace("torch.", ""),
              "max_image_pixels": cfg["model"].get("max_image_pixels"), "n": len(t),
              "p50_ms": float(np.percentile(t, 50)), "p90_ms": float(np.percentile(t, 90)),
              "mean_ms": float(t.mean()), "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
    out = Path(args.adapter or cfg["output_dir"]) / "latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
