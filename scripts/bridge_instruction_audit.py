"""Visual audit of Bridge instructions (first vs last stored frame), with decoys.

build: samples Bridge episodes not judged by an earlier audit (one per meta.group), adds decoys whose
    instruction is replaced by the most similar instruction of another episode (word Jaccard), and
    renders contact sheets: instruction | first frame | last frame. key.json holds the truth.
    `--split test --every-episode --decoys 0` builds a full manual review of the test split instead
    (all test episodes not judged before, also writes verdicts_template.csv to fill in).
score: reads verdicts.json ({"verdicts": {item: {"verdict": matches | wrong_label | no_change |
    unclear, "note": ...}}}) or verdicts.csv (item,episode,instruction,verdict,note), reports the wrong / no-change rate among real episodes (Wilson 95 %)
    and the share of decoys caught, and writes exclusions.json in the format of
    out/audit/bridge_label_audit.json for convert_rlds_actions.py --exclude-audit.

Usage (from the data workspace):
    .venv/bin/python -I <repo>/scripts/bridge_instruction_audit.py build --out out/audit/bridge_instruction_audit
    .venv/bin/python -I <repo>/scripts/bridge_instruction_audit.py score --out out/audit/bridge_instruction_audit
    .venv/bin/python -I <repo>/scripts/bridge_instruction_audit.py build --out out/audit/bridge_test_review \
        --split test --every-episode --decoys 0
"""
import argparse
import collections
import csv
import json
import math
import random
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FILES = ["out/v2/s2/bridge/decisions_train.jsonl", "out/v2/s2/bridge/decisions_test.jsonl"]
IMAGE_ROOT = Path("out/s2/bridge")
EARLIER_AUDITS = ["out/audit/bridge_label_audit.json", "out/audit/bridge_instruction_audit/key.json"]
ROWS_PER_SHEET = 5
CELL = 384
TEXT_W = 360
EXCLUDE_VERDICTS = ["wrong_label", "no_change"]
STOPWORDS = {"the", "a", "an", "to", "of", "and", "on", "in", "into", "from", "it", "put", "move", "place",
             "pick", "up", "with", "at", "near", "side", "table", "left", "right", "top", "bottom"}


def episodes():
    eps = {}
    for path in FILES:
        for line in open(path):
            r = json.loads(line)
            m = r["meta"]
            e = eps.setdefault(m["episode"], {"episode": m["episode"], "task": r["state"]["task"],
                                              "split": r["split"],
                                              "group": m.get("group") or m["episode"], "frames": {}})
            e["frames"][m["step"]] = r["image"].split(":", 1)[1]
    return eps


def content_words(text):
    return frozenset(w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS)


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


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


def render_sheet(items, path):
    big, small = font(22), font(16)
    sheet = Image.new("RGB", (TEXT_W + 2 * CELL + 30, len(items) * (CELL + 10)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, it in enumerate(items):
        y = i * (CELL + 10)
        draw.text((10, y + 10), f"#{it['item']}", fill="black", font=big)
        draw.text((10, y + 42), f"steps {it['first_step']} -> {it['last_step']}", fill="black", font=small)
        for j, line in enumerate(textwrap.wrap(it["shown_instruction"], 34)[:12]):
            draw.text((10, y + 75 + 21 * j), line, fill="red", font=small)
        sheet.paste(fit(IMAGE_ROOT / it["first"]), (TEXT_W, y))
        sheet.paste(fit(IMAGE_ROOT / it["last"]), (TEXT_W + CELL + 30, y))
        draw.text((TEXT_W + CELL + 5, y + CELL // 2 - 12), ">", fill="black", font=big)
    sheet.save(path, quality=90)


def build(args):
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    judged = set()
    for path in EARLIER_AUDITS:
        if Path(path).exists():
            a = json.load(open(path))
            rows = a.get("episodes", []) + a.get("outside_sample", []) + a.get("items", [])
            judged |= {e["episode"] for e in rows if out.resolve() != Path(path).parent.resolve()}
    eps = episodes()
    by_group = collections.defaultdict(list)
    for e in eps.values():
        if e["episode"] not in judged and len(e["frames"]) >= 2 and args.split in ("all", e["split"]):
            by_group[e["group"]].append(e)
    if args.every_episode:
        pool = [e for _, v in sorted(by_group.items()) for e in sorted(v, key=lambda e: e["episode"])]
        args.n = min(args.n, len(pool)) if args.n else len(pool)
    else:
        pool = [rng.choice(sorted(v, key=lambda e: e["episode"])) for _, v in sorted(by_group.items())]
    rng.shuffle(pool)
    real, decoy_src = pool[:args.n], pool[args.n:args.n + args.decoys]
    words = {e["episode"]: content_words(e["task"]) for e in eps.values()}
    items = []
    for e in real + decoy_src:
        decoy = e in decoy_src
        shown = e["task"]
        if decoy:  # the most similar instruction of an episode outside this one's group
            cands = [o for o in eps.values() if o["group"] != e["group"]
                     and o["task"].strip().lower() != e["task"].strip().lower()]
            shown = max(cands, key=lambda o: (jaccard(words[o["episode"]], words[e["episode"]]),
                                              rng.random()))["task"]
        steps = sorted(e["frames"])
        items.append({"episode": e["episode"], "true_instruction": e["task"], "shown_instruction": shown,
                      "decoy": decoy, "first_step": steps[0], "last_step": steps[-1],
                      "first": e["frames"][steps[0]], "last": e["frames"][steps[-1]]})
    rng.shuffle(items)
    for n, it in enumerate(items, 1):
        it["item"] = n
    for s in range(0, len(items), ROWS_PER_SHEET):
        render_sheet(items[s:s + ROWS_PER_SHEET], out / f"sheet_{s // ROWS_PER_SHEET:02d}.jpg")
    with open(out / "key.json", "w") as f:
        json.dump({"seed": args.seed, "n": args.n, "decoys": args.decoys, "items": items}, f, indent=1)
    with open(out / "verdicts_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "episode", "instruction", "verdict", "note"])
        for it in items:
            w.writerow([it["item"], it["episode"], it["shown_instruction"], "", ""])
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
    if (out / "verdicts.csv").exists():
        verdicts = {int(r["item"]): {"verdict": r["verdict"].strip() or "matches", "note": r["note"]}
                    for r in csv.DictReader(open(out / "verdicts.csv"))}
    else:
        verdicts = {int(k): v for k, v in json.load(open(out / "verdicts.json"))["verdicts"].items()}
    unknown = {v["verdict"] for v in verdicts.values()} - {"matches", "wrong_label", "no_change", "unclear"}
    if unknown:
        raise SystemExit(f"unknown verdicts {sorted(unknown)}")
    missing = sorted(set(key) - set(verdicts))
    if missing:
        raise SystemExit(f"no verdict for items {missing}")
    real = [i for i, it in key.items() if not it["decoy"]]
    dec = [i for i, it in key.items() if it["decoy"]]
    cnt = collections.Counter(verdicts[i]["verdict"] for i in real)
    bad = cnt["wrong_label"] + cnt["no_change"]
    judged = len(real) - cnt["unclear"]
    caught = [i for i in dec if verdicts[i]["verdict"] == "wrong_label"]
    report = {
        "real": dict(cnt), "n_real": len(real),
        "excluded_rate_of_judged": round(bad / max(judged, 1), 3),
        "excluded_rate_ci95": wilson(bad, judged),
        "wrong_label_rate_of_judged": round(cnt["wrong_label"] / max(judged, 1), 3),
        "wrong_label_rate_ci95": wilson(cnt["wrong_label"], judged),
        "decoys": len(dec), "decoys_caught": len(caught),
        "decoy_sensitivity": round(len(caught) / max(len(dec), 1), 3),
        "missed_decoys": [{"item": i, "shown": key[i]["shown_instruction"], "true": key[i]["true_instruction"],
                           "verdict": verdicts[i]["verdict"], "note": verdicts[i].get("note", "")}
                          for i in dec if i not in caught],
    }
    with open(out / "report.json", "w") as f:
        json.dump(report, f, indent=1)
    rows = [{"n": i, "episode": key[i]["episode"], "instruction": key[i]["true_instruction"],
             "verdict": verdicts[i]["verdict"], "note": verdicts[i].get("note", "")} for i in sorted(real)]
    with open(out / "exclusions.json", "w") as f:
        json.dump({"method": "first vs last stored frame (out/s2/bridge/img) of random Bridge episodes not "
                             "judged before, with hidden decoys; see report.json",
                   "summary": dict(cnt), "exclude_verdicts": EXCLUDE_VERDICTS, "episodes": rows}, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "missed_decoys"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--out", default="out/audit/bridge_instruction_audit")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--decoys", type=int, default=36)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--split", choices=["all", "train", "test"], default="all")
    ap.add_argument("--every-episode", action="store_true",
                    help="all episodes not judged before (every member of a frame group), --n 0 = no cap")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    main()
