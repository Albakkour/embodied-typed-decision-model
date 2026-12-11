"""Per-task success table of several scripts/libero_loop.py runs (Markdown, and optionally JSON).

Each argument is NAME=FOLDER with the folder holding episodes.jsonl (e.g. runs/<run>/libero_loop/lora).
Successes are recounted from episodes.jsonl, so a run cut short is shown with the episodes it has.
Besides success, the table lists how often the gripper was closed and opened, and the share of decisions in
which a control rule replaced the model's own pick.

Usage:
    python scripts/libero_table.py "model=runs/qwen3.5-4b-lora_v2/libero_loop/lora" \
        "model + no_undo=runs/qwen3.5-4b-lora_v2/libero_loop/lora_no_undo" [--json out.json]
"""
import argparse
import collections
import json
from pathlib import Path


def load(folder):
    rows = {}
    for line in (Path(folder) / "episodes.jsonl").open():
        r = json.loads(line)
        rows[(r["task_id"], r["init_id"])] = r
    return list(rows.values())


def stats(rows):
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    n_dec = sum(len(r["trace"]) for r in rows) or 1
    return {
        "tasks": {t: (sum(r["success"] for r in v), len(v)) for t, v in by_task.items()},
        "names": {t: v[0]["task"] for t, v in by_task.items()},
        "success": sum(r["success"] for r in rows), "episodes": len(rows),
        "closed": sum(any(t["choice"] == "close_gripper" for t in r["trace"]) for r in rows),
        "opened": sum(any(t["choice"] == "open_gripper" for t in r["trace"]) for r in rows),
        "rule_share": sum(bool(t.get("rule")) for r in rows for t in r["trace"]) / n_dec,
    }


def short(task):
    t = task.replace("pick up the black bowl ", "").replace(" and place it on the plate", "")
    return t[:38]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="NAME=FOLDER")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    runs = []
    for spec in args.runs:
        name, folder = spec.split("=", 1)
        runs.append((name, stats(load(folder))))
    tasks = sorted({t for _, s in runs for t in s["tasks"]})
    names = {t: n for _, s in runs for t, n in s["names"].items()}
    head = "| task | " + " | ".join(n for n, _ in runs) + " |"
    print(head)
    print("|" + "---|" * (len(runs) + 1))
    for t in tasks:
        cells = [f"{s['tasks'][t][0]}/{s['tasks'][t][1]}" if t in s["tasks"] else "–" for _, s in runs]
        print(f"| {t} {short(names[t])} | " + " | ".join(cells) + " |")
    print("| **total** | " + " | ".join(f"**{s['success']}/{s['episodes']}**" for _, s in runs) + " |")
    print("| gripper closed (episodes) | " + " | ".join(f"{s['closed']}/{s['episodes']}" for _, s in runs) + " |")
    print("| gripper opened (episodes) | " + " | ".join(f"{s['opened']}/{s['episodes']}" for _, s in runs) + " |")
    print("| decisions changed by a rule | " + " | ".join(f"{s['rule_share']:.0%}" for _, s in runs) + " |")
    if args.json:
        args.json.write_text(json.dumps({n: {k: v for k, v in s.items() if k != "names"} for n, s in runs},
                                        indent=1, default=str))


if __name__ == "__main__":
    main()
