"""Compare two scripts/evaluate.py results per stream (did a new adapter get worse anywhere?).

Reads <adapter>/eval/metrics.json of both (calibrated metrics by default) and prints a Markdown table of
accuracy and NLL per qtype/source, the difference, and a flag when the accuracy change is larger than two
standard errors of a difference of two proportions. Sources only one of the two runs has are listed apart,
and the qtype/ALL rows are recomputed over the shared sources only (n-weighted), so a stream added to the
new run does not move the comparison.

Usage:
    python scripts/compare_eval.py runs/qwen3.5-4b-lora_v2/best runs/qwen3.5-4b-lora_v2_oracle/best \
        [--raw] [--names old new]
"""
import argparse
import json
import math
from pathlib import Path


def load(adapter, raw):
    m = json.loads((Path(adapter) / "eval" / "metrics.json").read_text())
    return m["test_raw" if raw else "test_calibrated"]


def pooled(metrics, keys):
    n = sum(metrics[k]["n"] for k in keys)
    return {"n": n, **{f: sum(metrics[k][f] * metrics[k]["n"] for k in keys) / n for f in ("accuracy", "nll")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--raw", action="store_true", help="uncalibrated metrics (default: calibrated)")
    ap.add_argument("--names", nargs=2, default=["old", "new"])
    args = ap.parse_args()
    a, b = load(args.old, args.raw), load(args.new, args.raw)
    o, n = args.names

    print(f"| qtype / source | n | acc {o} | acc {n} | Δ acc | NLL {o} | NLL {n} | |")
    print("|---|---|---|---|---|---|---|---|")
    for qtype in sorted({k.split("/")[0] for k in a}):
        shared = sorted(k for k in a if k.startswith(qtype + "/") and k in b and not k.endswith("/ALL"))
        rows = [(k, a[k], b[k]) for k in shared]
        if shared:
            rows.append((f"{qtype}/ALL (shared sources)", pooled(a, shared), pooled(b, shared)))
        for key, x, y in rows:
            d = y["accuracy"] - x["accuracy"]
            se = math.sqrt(sum(m["accuracy"] * (1 - m["accuracy"]) / max(m["n"], 1) for m in (x, y)))
            flag = "" if abs(d) <= 2 * se else ("**worse**" if d < 0 else "better")
            bold = "**" if key.endswith("(shared sources)") else ""
            print(f"| {bold}{key}{bold} | {y['n']} | {x['accuracy']:.3f} | {y['accuracy']:.3f} | {d:+.3f} | "
                  f"{x['nll']:.3f} | {y['nll']:.3f} | {flag} |")
    only = sorted((set(a) ^ set(b)) - {k for k in a if k.endswith("/ALL")} - {k for k in b if k.endswith("/ALL")})
    for key in only:
        side, m = (n, b[key]) if key in b else (o, a[key])
        print(f"\nonly in {side}: {key}  n={m['n']}  accuracy={m['accuracy']:.3f}  nll={m['nll']:.3f}")


if __name__ == "__main__":
    main()
