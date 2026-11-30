"""Evaluate a trained adapter (or the base model) on val and test.

Fits one temperature per question type on val, then reports test metrics
(accuracy, NLL, Brier, ECE; MAE for Score) per source, before and after
temperature scaling.

Usage:
    .venv-train/bin/python scripts/evaluate.py configs/train_smoke.yaml --adapter runs/smoke/final
    .venv-train/bin/python scripts/evaluate.py configs/train_smoke.yaml            # base model, no LoRA

Writes <adapter or output_dir>/eval/: metrics.json, temperatures.json, predictions_test.jsonl.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.config import load_config  # noqa: E402
from src.training.data import DecisionCollator, DecisionDataset, load_splits  # noqa: E402
from src.training.evaluation import collect_logits, fit_temperatures, report  # noqa: E402
from src.training.model import DTYPES, label_token_ids, load_model, load_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--max-records", type=int, default=None, help="per split, for quick checks")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.adapter or cfg["output_dir"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits, _ = load_splits(cfg["data"])
    processor = load_processor(cfg["model"])
    collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                include_state=cfg["data"].get("include_state", True),
                                max_length=cfg["data"].get("max_length"))
    model = load_model(cfg["model"], adapter_path=args.adapter).to(device)
    amp_dtype = DTYPES[cfg["model"].get("dtype", "bfloat16")] if device.type == "cuda" else None
    if amp_dtype == torch.float32:
        amp_dtype = None
    bs = cfg["train"].get("eval_batch_size", cfg["train"]["batch_size"])

    rows = {}
    for split in ("val", "test"):
        records = list(splits[split])
        if args.max_records:  # fixed random subset so every stream and qtype is covered
            random.Random(0).shuffle(records)
            records = records[: args.max_records]
        loader = DataLoader(DecisionDataset(records), batch_size=bs, collate_fn=collator,
                            num_workers=cfg["train"].get("num_workers", 2))
        rows[split] = collect_logits(model, loader, device, amp_dtype)
        print(f"{split}: {len(rows[split])} questions")

    temperatures = fit_temperatures(rows["val"])
    metrics = {"temperatures": temperatures,
               "test_raw": report(rows["test"]),
               "test_calibrated": report(rows["test"], temperatures)}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    with open(out_dir / "temperatures.json", "w") as f:
        json.dump(temperatures, f, indent=1)
    with open(out_dir / "predictions_test.jsonl", "w") as f:
        for r in rows["test"]:
            f.write(json.dumps(r) + "\n")
    for name, m in metrics["test_calibrated"].items():
        if name.endswith("/ALL"):
            raw = metrics["test_raw"][name]
            print(f"{name:14s} n={m['n']:6d} acc={m['accuracy']:.3f} "
                  f"ece_raw={raw['ece']:.3f} ece_cal={m['ece']:.3f} nll_cal={m['nll']:.3f}")
    print(f"T = {temperatures}  ->  {out_dir}")


if __name__ == "__main__":
    main()
