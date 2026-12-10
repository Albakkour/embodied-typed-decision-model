"""Error analysis of one evaluation: next_action confusion per robot source and a reliability table.

Reads <folder>/predictions_test.jsonl and metrics.json (temperatures) written by scripts/evaluate.py and
the test records of the training config (for option ids). No GPU.

Usage:
    .venv-train/bin/python scripts/error_analysis.py configs/train_qwen3.5-4b_v2.yaml \
        runs/qwen3.5-4b-lora_v2/best/eval --compare runs/qwen3.5-4b-lora_v2/eval --out results/error_analysis.json

Output JSON: confusion[source] = {labels, counts[gold][pred], accuracy, per_gold}, and reliability[model] =
[{lo, hi, n, confidence, accuracy}] over all test questions (top-answer confidence, calibrated; the
compared model also uncalibrated). A Markdown summary is printed.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.calibration import softmax  # noqa: E402
from src.training.config import load_config  # noqa: E402
from src.training.data import load_splits  # noqa: E402

ROBOT_SOURCES = ("S1/libero", "S2/bridge", "S2/rt1")
ACTION_ORDER = ("move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
                "open_gripper", "close_gripper")


def load(folder):
    folder = Path(folder)
    with open(folder / "metrics.json") as f:
        temps = json.load(f).get("temperatures", {})
    with open(folder / "predictions_test.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return rows, temps


def confusion(records, rows, source):
    by_id = {r["id"]: r for r in rows}
    labels = [a for a in ACTION_ORDER]
    counts = {g: {p: 0 for p in labels} for g in labels}
    for rec in records:
        if rec["source"] != source or rec["question_name"] != "next_action" or rec["id"] not in by_id:
            continue
        logits = by_id[rec["id"]]["logits"]
        pred = rec["option_keys"][max(range(len(logits)), key=logits.__getitem__)]
        counts[rec["answer"]][pred] += 1
    labels = [a for a in labels if sum(counts[a].values()) or any(counts[g][a] for g in counts)]
    n = sum(sum(counts[g].values()) for g in labels)
    ok = sum(counts[g][g] for g in labels)
    per_gold = {g: {"n": sum(counts[g].values()),
                    "accuracy": counts[g][g] / max(sum(counts[g].values()), 1)} for g in labels}
    return {"labels": labels, "counts": [[counts[g][p] for p in labels] for g in labels],
            "n": n, "accuracy": ok / max(n, 1), "per_gold": per_gold}


def reliability(rows, temps, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for r in rows:
        p = softmax(r["logits"], temps.get(r["qtype"], 1.0))
        top = int(p.argmax())
        conf = float(p[top])
        bins[min(int(conf * n_bins), n_bins - 1)].append((conf, top == r["target_index"]))
    out = []
    for i, b in enumerate(bins):
        if b:
            out.append({"lo": i / n_bins, "hi": (i + 1) / n_bins, "n": len(b),
                        "confidence": sum(c for c, _ in b) / len(b), "accuracy": sum(k for _, k in b) / len(b)})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("folder", help="evaluation folder of the model to analyse")
    parser.add_argument("--compare", default=None, help="evaluation folder of a reference model (e.g. the base)")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--out", type=Path, default=Path("results/error_analysis.json"))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    records = load_splits(cfg["data"])[0]["test"]
    rows, temps = load(args.folder)
    result = {"folder": args.folder, "confusion": {s: confusion(records, rows, s) for s in ROBOT_SOURCES},
              "reliability": {"model": reliability(rows, temps)}}
    if args.compare:
        crow, ctemps = load(args.compare)
        result["compare"] = args.compare
        result["reliability"]["compare_calibrated"] = reliability(crow, ctemps)
        result["reliability"]["compare_raw"] = reliability(crow, {})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)

    for source, c in result["confusion"].items():
        print(f"\n### {source} next_action: accuracy {c['accuracy']:.3f} (n={c['n']})\n")
        print("| gold \\ predicted | " + " | ".join(c["labels"]) + " | n | accuracy |")
        print("|---" * (len(c["labels"]) + 3) + "|")
        for g, row in zip(c["labels"], c["counts"]):
            tot = max(sum(row), 1)
            cells = " | ".join(f"{v / tot:.0%}" for v in row)
            print(f"| {g} | {cells} | {sum(row)} | {c['per_gold'][g]['accuracy']:.0%} |")
    for name, rel in result["reliability"].items():
        print(f"\n### Reliability ({name}): confidence bin -> mean confidence / accuracy (n)\n")
        print(", ".join(f"{b['lo']:.1f}-{b['hi']:.1f}: {b['confidence']:.2f}/{b['accuracy']:.2f} ({b['n']})" for b in rel))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
