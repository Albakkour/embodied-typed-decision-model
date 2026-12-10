"""Collect evaluation results of several runs into tables (Markdown + CSV) for the report.

Metrics are recomputed from every predictions_test.jsonl (logits + gold index), so they can be grouped
freely: by stream (S1..S4), by question type, by ERQA question type. Each evaluation folder is used with
the temperatures stored in its metrics.json (fitted on the training val split).

For every run folder given, the evaluations found are:
    <run>/eval              base model (train_full.sh with BASELINE=1)
    <run>/best/eval         LoRA, best validation checkpoint
    <run>/final/eval        LoRA, last step
    ... and the same three with eval_erqa (scripts/evaluate.py --name eval_erqa)
    ... and eval_s<x> / eval_erqa_s<x> (scripts/evaluate.py --adapter-scale x), shown as "<variant> x<x>"

Usage:
    .venv-train/bin/python scripts/collect_results.py runs/qwen3.5-4b-lora_v2 runs/qwen3.5-0.8b-lora_v2 \
        runs/qwen3.5-0.8b-lora_v2_noS1S2 --out results
Writes <out>/results.md, <out>/test_by_stream.csv, <out>/erqa.csv.
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.calibration import softmax  # noqa: E402
from src.training.metrics import summarize  # noqa: E402

VARIANTS = (("base", "."), ("LoRA best", "best"), ("LoRA final", "final"))
METRICS = ("n", "accuracy", "brier", "ece_raw", "ece")


def run_label(run_dir):
    cfg = run_dir / "config.yaml"
    name = run_dir.name
    if cfg.exists():
        import yaml

        with open(cfg) as f:
            model = (yaml.safe_load(f) or {}).get("model", {}).get("name", "")
        name = f"{model.split('/')[-1]} ({run_dir.name})" if model else name
    return name


def load_eval(folder):
    """(temperatures, rows) of one evaluation folder, or None."""
    pred, metrics = folder / "predictions_test.jsonl", folder / "metrics.json"
    if not pred.exists() or not metrics.exists():
        return None
    with open(metrics) as f:
        temps = json.load(f).get("temperatures", {})
    with open(pred) as f:
        rows = [json.loads(line) for line in f]
    return temps, rows


def group_metrics(rows, temps, key):
    """{group: metrics} with ece_raw (T = 1) and the calibrated accuracy / Brier / ECE."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
        groups["ALL"].append(r)
    out = {}
    for g, rs in groups.items():
        targets = [r["target_index"] for r in rs]
        raw = summarize([softmax(r["logits"]) for r in rs], targets)
        cal = summarize([softmax(r["logits"], temps.get(r["qtype"], 1.0)) for r in rs], targets)
        out[g] = {"n": cal["n"], "accuracy": cal["accuracy"], "brier": cal["brier"],
                  "ece_raw": raw["ece"], "ece": cal["ece"]}
    return out


def eval_folders(parent, name):
    """[(folder, scale)]: <name> (scale None) plus the <name>_s<scale> folders of evaluate.py --adapter-scale."""
    found = [(parent / name, None)]
    if parent.is_dir():
        pattern = re.compile(re.escape(name) + r"_s(\d+(?:\.\d+)?)$")
        scaled = [(d, m.group(1)) for d in parent.iterdir() if (m := pattern.match(d.name)) and d.is_dir()]
        found += sorted(scaled, key=lambda x: float(x[1]))
    return found


def stream_of(r):
    return r.get("_stream") or r["source"].split("/")[0]


def erqa_type(r):
    return r["source"].split("/", 1)[1] if "/" in r["source"] else r["source"]


def fmt(v, metric):
    if v is None:
        return "-"
    return str(v) if metric == "n" else f"{v:.3f}"


def markdown_table(title, table, groups, metric_names):
    lines = [f"### {title}", ""]
    header = ["model", "variant"] + [f"{g} {m}" for g in groups for m in metric_names]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for (label, variant), res in table:
        cells = [label, variant] + [fmt(res.get(g, {}).get(m), m) for g in groups for m in metric_names]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_csv(path, table):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "variant", "group"] + list(METRICS))
        for (label, variant), res in table:
            for g, m in sorted(res.items()):
                w.writerow([label, variant, g] + [m.get(k) for k in METRICS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    test, erqa, missing = [], [], []
    for run in args.runs:
        label = run_label(run)
        for variant, sub in VARIANTS:
            for name, table, key in (("eval", test, stream_of), ("eval_erqa", erqa, erqa_type)):
                for folder, scale in eval_folders(run / sub, name):
                    loaded = load_eval(folder)
                    if loaded is None:
                        missing.append(str(folder))
                        continue
                    temps, rows = loaded
                    shown = variant if scale is None else f"{variant} x{scale}"
                    table.append(((label, shown), group_metrics(rows, temps, key)))

    md = ["# Results", "",
          "Accuracy, Brier and ECE after temperature scaling (temperatures fitted on the training val split); "
          "ece_raw is before scaling. Test questions are never trained on.", ""]
    if test:
        streams = sorted({g for _, res in test for g in res if g != "ALL"}) + ["ALL"]
        md.append(markdown_table("Own test split, by stream", test, streams, ("accuracy", "ece")))
        md.append(markdown_table("Own test split, all streams", test, ["ALL"], METRICS))
        write_csv(args.out / "test_by_stream.csv", test)
    if erqa:
        types = sorted({g for _, res in erqa for g in res if g != "ALL"})
        md.append(markdown_table("ERQA (400 questions), overall", erqa, ["ALL"], METRICS))
        md.append(markdown_table("ERQA accuracy by question type", erqa, types + ["ALL"], ("accuracy",)))
        write_csv(args.out / "erqa.csv", erqa)
    if missing:
        md.append("Not found (not evaluated yet): " + ", ".join(f"`{m}`" for m in missing) + "\n")
    (args.out / "results.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"-> {args.out}/results.md")


if __name__ == "__main__":
    main()
