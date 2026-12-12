"""Overlay the model's decisions on a LIBERO closed-loop video from scripts/libero_loop.py.

Each output frame shows the simulator image on the left and, on the right, the decision the model is executing:
every option with its calibrated probability (the chosen one highlighted), the gripper state, and how far the
previous move actually went. No GPU and no simulator needed: it only reads episodes.jsonl and the saved video.

    .venv-train/bin/python -I scripts/render_libero_overlay.py runs/qwen3.5-4b-lora_v2/libero_loop/lora \
        --task 6 --init 0 [--slow 2] [--out path.mp4]

Frame layout of a libero_loop.py video (frames every 2 env steps, 12 steps per decision): frame 0 is the start,
then 6 frames while decision d runs plus one more after it, so decision d covers frames 1 + 7d .. 7 + 7d.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.conversion.shared_contract import ID_TO_PRIMITIVE, MOVE  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
LABELS = {"move_forward": "move forward", "move_backward": "move backward", "move_left": "move left",
          "move_right": "move right", "move_up": "move up", "move_down": "move down",
          "close_gripper": "close gripper", "open_gripper": "open gripper"}
BG, FG, DIM, BAR, PICK, OK, BAD = (24, 26, 31), (235, 235, 235), (140, 144, 152), (78, 84, 96), (80, 170, 255), \
    (90, 200, 120), (235, 110, 90)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def moved_text(choice, delta):
    prim = ID_TO_PRIMITIVE.get(choice)
    if prim in MOVE:  # measured along the chosen direction, as libero_loop.py logs it
        return f"moved {float(np.asarray(delta) @ MOVE[prim]) * 100:+.1f} cm in that direction"
    return "gripper command sent"


def panel(row, d, frame_h, width, note, heading=None):
    """Right-hand panel for decision d of the episode. A trace entry with a "reason" (the scripted oracle of
    scripts/render_libero_compare.py) shows it in place of the probability and the model latency."""
    t = row["trace"][d]
    img = Image.new("RGB", (width, frame_h), BG)
    dr = ImageDraw.Draw(img)
    f_title, f_txt, f_small, f_bold = font(17, True), font(16), font(14), font(16, True)
    x, y = 18, 14
    if heading:
        dr.text((x, y), heading, fill=PICK, font=f_bold)
        y += 26
    for line in wrap(dr, row["task"].capitalize(), f_title, width - 2 * x)[:3]:
        dr.text((x, y), line, fill=FG, font=f_title)
        y += 22
    y += 6
    dr.text((x, y), f"Decision {d + 1} / {len(row['trace'])}   t = {d * 0.6:.1f} s   gripper: {t['gripper']}",
            fill=DIM, font=f_small)
    y += 30
    bar_x, bar_w = x + 150, width - x - 150 - 58
    for key, p in t["options"].items():
        chosen = key == t["choice"]
        dr.text((x, y), LABELS.get(key, key), fill=PICK if chosen else FG, font=f_bold if chosen else f_txt)
        dr.rectangle([bar_x, y + 3, bar_x + bar_w, y + 17], fill=(40, 43, 50))
        dr.rectangle([bar_x, y + 3, bar_x + max(2, int(bar_w * p)), y + 17], fill=PICK if chosen else BAR)
        if "reason" not in t:  # the oracle has no probabilities, only its pick
            dr.text((bar_x + bar_w + 8, y), f"{p * 100:4.0f}%", fill=PICK if chosen else DIM, font=f_small)
        y += 30
    y += 8
    chosen = LABELS.get(t["choice"], t["choice"])
    dr.text((x, y), f"Chosen: {chosen}" + ("" if "reason" in t else f"  (p = {t['p']:.2f})"), fill=PICK, font=f_bold)
    y += 24
    if "reason" in t:
        for line in wrap(dr, t["reason"], f_small, width - 2 * x)[:3]:
            dr.text((x, y), line, fill=FG, font=f_small)
            y += 20
    elif t.get("rule"):  # a control rule of libero_loop.py --rule replaced the model's own pick
        mc = t.get("model_choice", "")
        dr.text((x, y), f"rule {t['rule']}: model's pick {LABELS.get(mc, mc)} skipped", fill=BAD, font=f_small)
        y += 20
    elif t.get("sampled"):
        dr.text((x, y), "sampled from the probabilities", fill=DIM, font=f_small)
        y += 20
    dr.text((x, y), moved_text(t["choice"], t["delta_m"]), fill=DIM, font=f_small)
    y += 20
    if "latency_ms" in t:
        dr.text((x, y), f"model latency {t['latency_ms']:.0f} ms", fill=DIM, font=f_small)
    last = d == len(row["trace"]) - 1
    if note:
        y = frame_h - 64
        for line in wrap(dr, note, f_small, width - 2 * x)[:3]:
            dr.text((x, y), line, fill=DIM, font=f_small)
            y += 18
    if last:
        label, color = ("TASK DONE", OK) if row["success"] else ("NOT DONE (decision budget used)", BAD)
        dr.text((x, frame_h - 96), label, fill=color, font=f_bold)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="libero_loop output for one model, e.g. runs/<run>/libero_loop/lora")
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--init", type=int, required=True)
    ap.add_argument("--out", help="default: <run>/videos_overlay/task<tt>_init<ii>.mp4")
    ap.add_argument("--fps", type=int, default=20, help="fps of the source video (libero_loop default 20)")
    ap.add_argument("--slow", type=float, default=1.0, help="slow-motion factor, e.g. 2 = half speed")
    ap.add_argument("--panel-width", type=int, default=440)
    ap.add_argument("--frames-per-decision", type=int, default=7)
    ap.add_argument("--note", default="Every 0.6 s the model sees this camera image, the instruction and the robot "
                    "state, and picks one option. The simulator executes it.")
    args = ap.parse_args()

    import imageio.v2 as imageio

    run = Path(args.run)
    row = next((r for r in map(json.loads, open(run / "episodes.jsonl"))
                if r["task_id"] == args.task and r["init_id"] == args.init), None)
    if row is None:
        sys.exit(f"no episode task {args.task} init {args.init} in {run / 'episodes.jsonl'}")
    name = f"task{args.task:02d}_init{args.init:02d}"
    src = run / "videos" / f"{name}.mp4"
    if not src.exists():
        sys.exit(f"{src} not found: only the first --video-episodes inits of each task have a video")
    frames = imageio.mimread(src, memtest=False)
    n_dec, fpd = len(row["trace"]), args.frames_per_decision
    out = Path(args.out) if args.out else run / "videos_overlay" / f"{name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    panels = {}
    with imageio.get_writer(out, fps=args.fps / args.slow, macro_block_size=1) as w:
        for i, fr in enumerate(frames):
            d = min(max(i - 1, 0) // fpd, n_dec - 1)
            if d not in panels:
                panels[d] = panel(row, d, fr.shape[0], args.panel_width, args.note)
            canvas = Image.new("RGB", (fr.shape[1] + args.panel_width, fr.shape[0]), BG)
            canvas.paste(Image.fromarray(fr), (0, 0))
            canvas.paste(panels[d], (fr.shape[1], 0))
            w.append_data(np.asarray(canvas))
        for _ in range(int(args.fps * 2)):  # hold the last frame for 2 s
            w.append_data(np.asarray(canvas))
    print(f"{out}  ({len(frames)} frames, {n_dec} decisions, success={row['success']})")


if __name__ == "__main__":
    main()
