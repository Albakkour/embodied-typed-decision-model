"""Visual audit of S1/S2 next_action labels, with decoys to measure the auditor.

build: draws a stratified sample of decisions per source (one per episode, about the
    same number per primitive, only decisions whose next window has a stored frame),
    replaces the label of a fraction of items with a wrong primitive (decoys), and
    renders contact sheets: frame t | frame t + window, with the shown label, gripper
    state and task. The key (true label, decoy flag) is written to a separate file.
score: reads the auditor's verdicts (consistent | inconsistent | unclear per item) and
    reports, per source, the share of real labels judged inconsistent (with a Wilson
    95 % interval) and the share of decoys caught (auditor sensitivity).

Usage (from the project root):
    .venv/bin/python -I embodied-typed-decision-model/scripts/visual_label_audit.py build \
        --out out/audit/visual_audit_v2
    .venv/bin/python -I embodied-typed-decision-model/scripts/visual_label_audit.py score \
        --out out/audit/visual_audit_v2
"""
import argparse
import collections
import json
import math
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SOURCES = {
    "libero": {"files": ["out/v2/s1/libero_demo/decisions_train.jsonl",
                         "out/v2/s1/libero_demo/decisions_test.jsonl"],
               "root": "out/v2/s1/libero_demo"},
    "bridge": {"files": ["out/v2/s2/bridge/decisions_train.jsonl",
                         "out/v2/s2/bridge/decisions_test.jsonl"],
               "root": "out/s2/bridge"},
    "rt1": {"files": ["out/v2/s2/rt1/decisions_train.jsonl",
                      "out/v2/s2/rt1/decisions_test.jsonl"],
            "root": "out/s2/rt1"},
}
PRIMITIVES = ["move_forward", "move_backward", "move_left", "move_right",
              "move_up", "move_down", "open_gripper", "close_gripper"]
ROWS_PER_SHEET = 5
CELL = 384
TEXT_W = 360
PREVIOUS_AUDIT = "out/audit/visual_sample_audit.json"


def image_path(rec, root):
    return Path(root) / rec["image"].split(":", 1)[1]


def load_candidates(name, cfg, excluded_ids):
    """Records with a next_action label and a stored frame for the next window."""
    recs = [json.loads(line) for f in cfg["files"] for line in open(f)]
    by_step = {(r["meta"]["episode"], r["meta"]["step"]): r for r in recs}
    out = collections.defaultdict(list)
    for r in recs:
        gold = r["gold"].get("next_action")
        if not gold or r["id"] in excluded_ids:
            continue
        nxt = by_step.get((r["meta"]["episode"], r["meta"]["step"] + r["meta"]["window_steps"]))
        if nxt is None or not image_path(nxt, cfg["root"]).exists():
            continue
        out[gold["label"]].append((r, nxt))
    return out


def sample_source(cands, n, rng):
    """Round-robin over primitives so rare ones are represented; one decision per episode."""
    pools = {p: rng.sample(v, len(v)) for p, v in cands.items()}
    chosen, episodes = [], set()
    while len(chosen) < n and any(pools.values()):
        for p in PRIMITIVES:
            while pools.get(p):
                r, nxt = pools[p].pop()
                if r["meta"]["episode"] not in episodes:
                    episodes.add(r["meta"]["episode"])
                    chosen.append((r, nxt))
                    break
            if len(chosen) >= n:
                break
    return chosen


def font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def fit(path):
    img = Image.open(path).convert("RGB")
    img.thumbnail((CELL, CELL))
    canvas = Image.new("RGB", (CELL, CELL), "white")
    canvas.paste(img, ((CELL - img.width) // 2, (CELL - img.height) // 2))
    return canvas


def render_sheet(items, cfgs, path):
    big, small = font(22), font(15)
    sheet = Image.new("RGB", (TEXT_W + 2 * CELL + 30, len(items) * (CELL + 10)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, it in enumerate(items):
        y = i * (CELL + 10)
        root = cfgs[it["source"]]["root"]
        draw.text((10, y + 10), f"#{it['item']}", fill="black", font=big)
        draw.text((10, y + 45), it["shown_label"], fill="red", font=big)
        draw.text((10, y + 80), f"gripper: {it['gripper']}", fill="black", font=small)
        draw.text((10, y + 100), f"steps {it['step']} -> {it['step'] + it['window_steps']}",
                  fill="black", font=small)
        for j, line in enumerate(textwrap.wrap(it["task"], 40)[:8]):
            draw.text((10, y + 130 + 18 * j), line, fill="black", font=small)
        sheet.paste(fit(root + "/" + it["image"]), (TEXT_W, y))
        sheet.paste(fit(root + "/" + it["next_image"]), (TEXT_W + CELL + 30, y))
        draw.text((TEXT_W + CELL + 5, y + CELL // 2 - 12), ">", fill="black", font=big)
    sheet.save(path, quality=90)


def build(args):
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excluded = set()
    if Path(PREVIOUS_AUDIT).exists():
        excluded = {e["id"] for e in json.load(open(PREVIOUS_AUDIT))["episodes"]}
    items = []
    for name, cfg in SOURCES.items():
        chosen = sample_source(load_candidates(name, cfg, excluded), args.per_source, rng)
        decoys = set(rng.sample(range(len(chosen)), round(args.decoy_rate * len(chosen))))
        for k, (r, nxt) in enumerate(chosen):
            true = r["gold"]["next_action"]["label"]
            shown = true
            if k in decoys:  # a wrong but legal-looking primitive
                shown = rng.choice([p for p in PRIMITIVES if p != true])
            items.append({"source": name, "id": r["id"], "true_label": true, "shown_label": shown,
                          "decoy": k in decoys, "gripper": r["state"].get("gripper"),
                          "task": r["state"].get("task", ""), "step": r["meta"]["step"],
                          "window_steps": r["meta"]["window_steps"],
                          "image": r["image"].split(":", 1)[1],
                          "next_image": nxt["image"].split(":", 1)[1]})
    rng.shuffle(items)  # sources and decoys mixed across sheets
    for n, it in enumerate(items, 1):
        it["item"] = n
    for s in range(0, len(items), ROWS_PER_SHEET):
        render_sheet(items[s:s + ROWS_PER_SHEET], SOURCES, out / f"sheet_{s // ROWS_PER_SHEET:02d}.jpg")
    with open(out / "key.json", "w") as f:
        json.dump({"seed": args.seed, "per_source": args.per_source, "decoy_rate": args.decoy_rate,
                   "items": items}, f, indent=1)
    print(f"{len(items)} items, {math.ceil(len(items) / ROWS_PER_SHEET)} sheets in {out}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def score(args):
    out = Path(args.out)
    key = {it["item"]: it for it in json.load(open(out / "key.json"))["items"]}
    verdicts = {int(k): v for k, v in json.load(open(out / "verdicts.json"))["verdicts"].items()}
    missing = sorted(set(key) - set(verdicts))
    if missing:
        raise SystemExit(f"no verdict for items {missing}")
    report = {}
    for name in SOURCES:
        real = [i for i, it in key.items() if it["source"] == name and not it["decoy"]]
        dec = [i for i, it in key.items() if it["source"] == name and it["decoy"]]
        cnt = collections.Counter(verdicts[i]["verdict"] for i in real)
        judged = cnt["consistent"] + cnt["inconsistent"]
        caught = sum(verdicts[i]["verdict"] == "inconsistent" for i in dec)
        report[name] = {
            "real": dict(cnt), "n_real": len(real),
            "inconsistent_rate_of_judged": round(cnt["inconsistent"] / max(judged, 1), 3),
            "inconsistent_rate_ci95": wilson(cnt["inconsistent"], judged),
            "unclear_rate": round(cnt["unclear"] / max(len(real), 1), 3),
            "decoys": len(dec), "decoys_caught": caught,
            "decoy_sensitivity": round(caught / max(len(dec), 1), 3),
            "inconsistent_items": [{"item": i, "id": key[i]["id"], "label": key[i]["true_label"],
                                    "note": verdicts[i].get("note", "")}
                                   for i in real if verdicts[i]["verdict"] == "inconsistent"],
            "missed_decoys": [{"item": i, "shown": key[i]["shown_label"], "true": key[i]["true_label"],
                               "verdict": verdicts[i]["verdict"]}
                              for i in dec if verdicts[i]["verdict"] != "inconsistent"],
        }
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=1)
    for name, r in report.items():
        print(f"{name}: real {r['real']} -> inconsistent {r['inconsistent_rate_of_judged']} "
              f"CI {r['inconsistent_rate_ci95']}, unclear {r['unclear_rate']}; "
              f"decoys caught {r['decoys_caught']}/{r['decoys']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--out", default="out/audit/visual_audit_v2")
    ap.add_argument("--per-source", type=int, default=50)
    ap.add_argument("--decoy-rate", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    main()
