"""Evaluate a trained adapter (or the base model) on val and test.

Fits one temperature per question type on val, then reports test metrics
(accuracy, NLL, Brier, ECE; MAE for Score) per source, before and after
temperature scaling.

Usage:
    .venv-train/bin/python scripts/evaluate.py configs/train_smoke.yaml --adapter runs/smoke/final
    .venv-train/bin/python scripts/evaluate.py configs/train_smoke.yaml            # base model, no LoRA

Writes <adapter or output_dir>/eval/: metrics.json, temperatures.json, predictions_test.jsonl.

Benchmarks (e.g. ERQA, configs/eval_erqa.yaml) are test-only: take the model from the training config,
the data from --data-config, and the temperatures fitted on the training val split:
    .venv-train/bin/python scripts/evaluate.py configs/train_qwen3.5-4b_v2.yaml \
        --adapter runs/qwen3.5-4b-lora_v2/best --data-config configs/eval_erqa.yaml \
        --temperatures runs/qwen3.5-4b-lora_v2/best/eval/temperatures.json --name eval_erqa
Writes <adapter or output_dir>/<name>/ (metrics.json, predictions_test.jsonl).

--adapter-scale s multiplies the LoRA update by s (0 = base model, 1 = as trained) and appends `_s<s>`
to the output folder name, e.g. best/eval_s0.5 and best/eval_erqa_s0.5. Fit the temperatures for a scale
on val first (no --temperatures), then pass that folder's temperatures.json to the benchmark run.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.config import load_config  # noqa: E402
from src.training.data import DecisionCollator, DecisionDataset, load_splits  # noqa: E402
from src.training.evaluation import collect_logits, fit_temperatures, report  # noqa: E402
from src.training.model import DTYPES, label_token_ids, load_model, load_processor, scale_lora  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--max-records", type=int, default=None, help="per split, for quick checks")
    parser.add_argument("--data-config", default=None,
                        help="YAML whose `data` section replaces the config's (benchmark data)")
    parser.add_argument("--temperatures", default=None,
                        help="temperatures.json to apply instead of fitting on val (val is then not evaluated)")
    parser.add_argument("--name", default="eval", help="output folder name under the adapter / output_dir")
    parser.add_argument("--adapter-scale", type=float, default=1.0,
                        help="multiply the LoRA update by this factor; the folder name gets the suffix _s<scale>")
    args = parser.parse_args()
    if args.adapter_scale != 1.0 and not args.adapter:
        parser.error("--adapter-scale needs --adapter")
    cfg = load_config(args.config, args.set)
    if args.data_config:
        with open(args.data_config) as f:
            data = yaml.safe_load(f)["data"]
        root_override = [s for s in args.set if s.startswith("data.root=")]
        if root_override:  # e.g. the node-local copy of the data on a cluster
            data["root"] = yaml.safe_load(root_override[-1].split("=", 1)[1])
        cfg["data"] = data
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = args.name if args.adapter_scale == 1.0 else f"{args.name}_s{args.adapter_scale:g}"
    out_dir = Path(args.adapter or cfg["output_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    splits, stats = load_splits(cfg["data"])
    problems = {k: v for k, v in stats.items() if "unavailable" in k or "invalid" in k or "missing_file" in k}
    if problems:
        print(f"data problems: {problems}")
    processor = load_processor(cfg["model"])
    collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                include_state=cfg["data"].get("include_state", True),
                                max_length=cfg["data"].get("max_length"))
    model = load_model(cfg["model"], adapter_path=args.adapter).to(device)
    if args.adapter_scale != 1.0:
        print(f"LoRA scaled by {args.adapter_scale:g} in {scale_lora(model, args.adapter_scale)} layers")
    amp_dtype = DTYPES[cfg["model"].get("dtype", "bfloat16")] if device.type == "cuda" else None
    if amp_dtype == torch.float32:
        amp_dtype = None
    bs = cfg["train"].get("eval_batch_size", cfg["train"]["batch_size"])

    rows = {}
    for split in (("test",) if args.temperatures else ("val", "test")):
        records = list(splits[split])
        if args.max_records:  # fixed random subset so every stream and qtype is covered
            random.Random(0).shuffle(records)
            records = records[: args.max_records]
        loader = DataLoader(DecisionDataset(records), batch_size=bs, collate_fn=collator,
                            num_workers=cfg["train"].get("num_workers", 2))
        rows[split] = collect_logits(model, loader, device, amp_dtype)
        print(f"{split}: {len(rows[split])} questions")

    if args.temperatures:
        with open(args.temperatures) as f:
            temperatures = {k: float(v) for k, v in json.load(f).items()}
    else:
        temperatures = fit_temperatures(rows["val"])
    metrics = {"temperatures": temperatures, "adapter_scale": args.adapter_scale,
               "temperatures_from": args.temperatures or "val",
               "test_raw": report(rows["test"]),
               "test_calibrated": report(rows["test"], temperatures)}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    if not args.temperatures:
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
    if args.data_config:  # benchmarks: accuracy per source (e.g. ERQA question type)
        for name, m in metrics["test_calibrated"].items():
            if not name.endswith("/ALL"):
                print(f"  {name:40s} n={m['n']:4d} acc={m['accuracy']:.3f}")
    print(f"T = {temperatures}  ->  {out_dir}")


if __name__ == "__main__":
    main()
