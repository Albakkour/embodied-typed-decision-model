"""Overlay the model's decisions on a pick-and-place servo video from scripts/pick_place_loop.py.

Each output frame shows the simulator images (front and top camera) on the left and, on the right, the two
questions the model answered at that step: every option with its calibrated probability (the chosen one
highlighted), the phase, whether the zoomed view was used, and at the end whether the cube reached the tray.
No GPU and no simulator needed: it only reads episodes.jsonl and the saved videos.

    .venv-train/bin/python -I scripts/render_pickplace_overlay.py \
        runs/qwen3.5-4b-lora_v2_pp/pick_place/lora_replay_servo [--seeds 1 2] [--fps 2]

Frame layout of a servo video (arm_env.episode_servo): one frame per servo step, in the order of the episode's
`steps`, then one final frame after the release. Each frame carries a 28 px caption strip at the bottom, which is
cropped here because the panel shows the same numbers.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BG, FG, DIM, BAR, PICK, OK, BAD = (24, 26, 31), (235, 235, 235), (140, 144, 152), (78, 84, 96), (80, 170, 255), \
    (90, 200, 120), (235, 110, 90)
CAPTION_PX = 28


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


def questions(row, phase):
    """The two questions as arm_env.servo asks them in this phase."""
    if phase.startswith("1"):
        what, ref = f"{row['target']} cube", "black dot"
    else:
        what, ref = "yellow tray", f"{row['target']} cube held by the gripper"
    return (f"Is the {what} to the left or to the right of the {ref}?",
            f"Is the {what} above or below the {ref}?")


def option_bars(dr, x, y, width, names, probs, fonts):
    f_txt, f_bold, f_small = fonts
    chosen = int(np.argmax(probs))
    bar_x, bar_w = x + 80, width - x - 80 - 58
    for i, (name, p) in enumerate(zip(names, probs)):
        pick = i == chosen
        dr.text((x, y), name, fill=PICK if pick else FG, font=f_bold if pick else f_txt)
        dr.rectangle([bar_x, y + 3, bar_x + bar_w, y + 17], fill=(40, 43, 50))
        dr.rectangle([bar_x, y + 3, bar_x + max(2, int(bar_w * p)), y + 17], fill=PICK if pick else BAR)
        dr.text((bar_x + bar_w + 8, y), f"{p * 100:4.0f}%", fill=PICK if pick else DIM, font=f_small)
        y += 26
    return y


def panel(row, i, frame_h, width, note):
    """Right-hand panel for frame i of the episode (step i, or the final frame after the last step)."""
    img = Image.new("RGB", (width, frame_h), BG)
    dr = ImageDraw.Draw(img)
    f_title, f_txt, f_small, f_bold = font(16, True), font(15), font(13), font(15, True)
    x, y, steps = 16, 12, row["steps"]
    title = f"Pick up the {row['target']} cube and put it in the yellow tray."
    for line in wrap(dr, title, f_title, width - 2 * x)[:2]:
        dr.text((x, y), line, fill=FG, font=f_title)
        y += 20
    y += 4
    if i < len(steps):
        s = steps[i]
        zoom = "top + 2.5x zoom" if s["zoom"] else "top camera only"
        dr.text((x, y), f"Step {i + 1} / {len(steps)}   phase {s['phase']}", fill=DIM, font=f_small)
        y += 18
        dr.text((x, y), f"images: {zoom}   decisions so far: {2 * (i + 1)}", fill=DIM, font=f_small)
        y += 26
        for q, names, key in zip(questions(row, s["phase"]), (["left", "right"], ["above", "below"]),
                                 ("p_left_right", "p_above_below")):
            for line in wrap(dr, q, f_txt, width - 2 * x)[:2]:
                dr.text((x, y), line, fill=FG, font=f_txt)
                y += 19
            y = option_bars(dr, x + 8, y + 4, width, names, s[key], (f_txt, f_bold, f_small)) + 8
        lr = ["left", "right"][int(np.argmax(s["p_left_right"]))]
        ud = ["above", "below"][int(np.argmax(s["p_above_below"]))]
        dr.text((x, y), f"Gripper moves: {lr} + {ud}", fill=PICK, font=f_bold)
        if s["phase"].startswith("2"):
            dr.text((x, y + 20), f"cube grasped: {'yes' if row['grasped'] else 'no'}", fill=DIM, font=f_small)
    else:
        label, color = ("CUBE PLACED IN THE TRAY", OK) if row["success"] else ("MISSED", BAD)
        dr.text((x, y + 10), label, fill=color, font=font(18, True))
        y += 44
        for line in (f"{row['decisions']} decisions in {len(steps)} steps",
                     f"gripper to cube when lowering: {row['err_cube_cm']} cm",
                     f"grasped: {'yes' if row['grasped'] else 'no'}",
                     f"gripper to tray centre at release: {row['err_tray_cm']} cm"):
            dr.text((x, y), line, fill=FG, font=f_txt)
            y += 22
    if note:
        y = frame_h - 50
        for line in wrap(dr, note, f_small, width - 2 * x)[:3]:
            dr.text((x, y), line, fill=DIM, font=f_small)
            y += 16
    return img


def render(run, row, out, fps, hold_s, width, height, note):
    import imageio.v2 as imageio

    src = run / "videos" / f"seed{row['seed']:02d}.mp4"
    if not src.exists():
        print(f"skip seed {row['seed']}: {src} not found", flush=True)
        return
    frames = [fr[: fr.shape[0] - CAPTION_PX] for fr in imageio.mimread(src, memtest=False)]
    if len(frames) != len(row["steps"]) + 1:
        sys.exit(f"{src}: {len(frames)} frames for {len(row['steps'])} steps (expected steps + 1)")
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=fps, macro_block_size=1) as w:
        for i, fr in enumerate(frames):
            h = max(fr.shape[0], height)  # the panel is taller than the simulator images
            canvas = Image.new("RGB", (fr.shape[1] + width, h), BG)
            canvas.paste(Image.fromarray(fr), (0, (h - fr.shape[0]) // 2))
            canvas.paste(panel(row, i, h, width, note), (fr.shape[1], 0))
            w.append_data(np.asarray(canvas))
        for _ in range(int(fps * hold_s)):  # hold the last frame
            w.append_data(np.asarray(canvas))
    print(f"{out}  ({len(frames)} frames, success={row['success']})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="pick_place_loop output with videos/, e.g. runs/<run>/pick_place/lora_replay_servo")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed with a video")
    ap.add_argument("--out", help="output folder, default <run>/videos_overlay")
    ap.add_argument("--fps", type=float, default=2, help="frames (servo steps) per second")
    ap.add_argument("--hold", type=float, default=2, help="seconds the last frame is held")
    ap.add_argument("--panel-width", type=int, default=420)
    ap.add_argument("--height", type=int, default=420, help="minimum frame height; the panel needs about 420 px")
    ap.add_argument("--note", default="At every step the model answers two questions about the top camera image; "
                    "the gripper moves toward its answers with halving steps.")
    args = ap.parse_args()

    run = Path(args.run)
    rows = [json.loads(line) for line in open(run / "episodes.jsonl")]
    if rows and rows[0].get("protocol") != "servo":
        sys.exit("only servo episodes are supported")
    out_dir = Path(args.out) if args.out else run / "videos_overlay"
    for row in sorted(rows, key=lambda r: r["seed"]):
        if args.seeds and row["seed"] not in args.seeds:
            continue
        render(run, row, out_dir / f"seed{row['seed']:02d}.mp4", args.fps, args.hold, args.panel_width, args.height, args.note)


if __name__ == "__main__":
    main()
