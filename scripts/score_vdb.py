"""Score VisualDecisionBench-Image runs of scripts/evaluate.py the way the benchmark defines accuracy.

The benchmark's accuracy is the argmax accuracy over its 1,700 hard-label questions (1,200 choice, 400 noul,
100 score); the 300 soft-label AVA score questions are left out of it. scripts/convert_vdb.py drops 19
hard-label questions that have more than 10 options or levels, so two accuracies are reported:
  covered  over the questions the model answered
  strict   over all 1,700, with every excluded question counted as wrong (the number to compare with
           Valen-4B's 83.06 %)
Temperature scaling does not change the argmax, so the logits are read uncalibrated.

With two or more runs (the first is the reference, normally the base model), each other run gets an exact
paired McNemar test against it on the questions both answered.

Usage:
    .venv/bin/python -I scripts/score_vdb.py runs/<run>/eval_vdb runs/<run>/best/eval_vdb \
        --excluded out/v2/eval/vdb_image/excluded.jsonl [--output score.json]
Each argument is an evaluate.py output folder (holding predictions_test.jsonl).
"""
import argparse
import collections
import json
import math
from pathlib import Path

HARD_PREFIX = "VDB-Image/"
OFFICIAL_HARD = {"choice": 1200, "noul": 400, "score": 100}
VALEN_4B = 0.8306


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load_hard(folder):
    """{question id: (qtype, upstream source, correct)} for the hard-label questions of one run."""
    rows = {}
    with open(Path(folder) / "predictions_test.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if not r["source"].startswith(HARD_PREFIX):
                continue
            logits = r["logits"]
            pred = max(range(len(logits)), key=logits.__getitem__)
            rows[r["id"]] = (r["qtype"], r["source"][len(HARD_PREFIX):], pred == r["target_index"])
    return rows


def summarize(rows, excluded):
    out = {}
    for qtype in ("choice", "noul", "score", "all"):
        sel = [ok for t, _, ok in rows.values() if qtype in ("all", t)]
        n_exc = sum(1 for e in excluded if qtype in ("all", e["type"]))
        k, n = sum(sel), len(sel)
        out[qtype] = {"n": n, "correct": k, "excluded": n_exc,
                      "covered": k / n if n else None, "covered_ci95": wilson(k, n),
                      "strict": k / (n + n_exc) if n + n_exc else None}
    by_source = collections.defaultdict(list)
    for _, src, ok in rows.values():
        by_source[src].append(ok)
    out["by_source"] = {s: {"n": len(v), "accuracy": sum(v) / len(v)} for s, v in sorted(by_source.items())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="evaluate.py output folders; the first is the reference")
    parser.add_argument("--excluded", required=True, help="excluded.jsonl written by convert_vdb.py")
    parser.add_argument("--output", default=None, help="write all numbers to this JSON file")
    args = parser.parse_args()

    with open(args.excluded) as f:
        excluded = [e for e in (json.loads(line) for line in f if line.strip()) if e["hard_label"]]
    runs = {name: load_hard(name) for name in args.runs}
    result = {"excluded_hard": len(excluded), "valen_4b_reference": VALEN_4B, "runs": {}, "paired": {}}
    for name, rows in runs.items():
        s = summarize(rows, excluded)
        result["runs"][name] = s
        expected = sum(OFFICIAL_HARD.values())
        if s["all"]["n"] + len(excluded) != expected:
            print(f"warning: {name}: {s['all']['n']} answered + {len(excluded)} excluded != {expected}")
        print(f"\n{name}")
        for qtype in ("choice", "noul", "score", "all"):
            m = s[qtype]
            lo, hi = m["covered_ci95"]
            print(f"  {qtype:6s} n={m['n']:5d} (+{m['excluded']:2d} excluded)  covered={m['covered']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  strict={m['strict']:.3f}")
    ref_name, ref = args.runs[0], runs[args.runs[0]]
    for name in args.runs[1:]:
        common = sorted(set(ref) & set(runs[name]))
        b = sum(1 for q in common if ref[q][2] and not runs[name][q][2])   # reference right, run wrong
        c = sum(1 for q in common if not ref[q][2] and runs[name][q][2])   # reference wrong, run right
        delta = (c - b) / len(common) if common else float("nan")
        p = mcnemar_exact(b, c)
        result["paired"][name] = {"reference": ref_name, "n": len(common), "ref_only_correct": b,
                                  "run_only_correct": c, "delta": delta, "mcnemar_p": p}
        print(f"\n{name} vs {ref_name}: n={len(common)}  delta={delta:+.3f}  "
              f"(reference-only correct {b}, run-only correct {c}, exact McNemar p={p:.3g})")
    print(f"\nValen-4B reference: {VALEN_4B:.2%} over the 1,700 hard-label questions (compare with strict)")
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
