"""Side-by-side video of one LIBERO episode: the scripted oracle (left) and the model (right), same scene.

The oracle (scripts/libero_oracle.py, which reads the true bowl and plate positions) plays the same task and
initial state live in the simulator; the model's episode comes from a scripts/libero_loop.py run (its
episodes.jsonl and saved video, or one rendered by scripts/libero_replay_progress.py --video). Both halves
use the decision panel of scripts/render_libero_overlay.py and advance decision by decision: the model's
panel shows its probabilities, the oracle's panel the option it takes and why (the offset to its current
target). When one side finishes first, its last frame is held.

    MUJOCO_GL=egl .venv-train/bin/python scripts/render_libero_compare.py \
        runs/qwen3.5-4b-lora_v2/libero_loop/lora_no_undo --task 2 --init 8 --slow 2 \
        [--label "4B + LoRA, no-undo rule"] [--out path.mp4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from libero_loop import libero_setup  # noqa: E402
from libero_oracle import make_env, oracle_for  # noqa: E402
from render_libero_overlay import BG, panel  # noqa: E402
from src.conversion.shared_contract import PRIMITIVE_IDS, legal_primitives, libero_action  # noqa: E402

FRAMES_PER_DECISION = 7  # libero_loop.py: a frame every 2 of the 12 control steps, plus one after the decision


def offset_words(err):
    """Offset to the target in robot terms, e.g. '4.2 cm left, 1.0 cm forward'."""
    names = (("forward", "backward"), ("left", "right"), ("up", "down"))
    parts = [f"{abs(v) * 100:.1f} cm {pos if v > 0 else neg}"
             for v, (pos, neg) in zip(err, names) if abs(v) >= 0.005]
    return ", ".join(parts) or "on target"


def reason(prim, phase, err):
    if phase == "regrasp":
        return "regrasp: the gripper is closed but not holding the bowl, so open it"
    if phase == "retreat":
        return "retreat: the bowl is on the plate, move away and let it settle"
    if phase == "approach":
        if prim == "close":
            return "approach: at the grasp point on the bowl's rim, so close"
        return f"approach: grasp point on the bowl is {offset_words(err)}"
    if prim == "open":
        return "carry: the bowl is over the plate centre and low, so release"
    if prim in ("up", "down"):
        return f"carry: {'lift to carry height' if prim == 'up' else 'lower the bowl onto the plate'}"
    return f"carry: plate centre is {offset_words(err)} of the bowl"


def oracle_episode(tid, iid, task_text, max_decisions, steps, magnitude, size, libero_root):
    """Play the oracle; returns (row in libero_loop episodes.jsonl format, frames in its video layout)."""
    libero_setup(libero_root)
    env, _, inits = make_env("libero_spatial", tid, 64)
    oracle = oracle_for(env, tid)
    env.reset()
    obs = env.set_init_state(inits[iid])
    for _ in range(10):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))

    def shot():
        return np.ascontiguousarray(env.env.sim.render(camera_name="agentview", height=size, width=size)[::-1])

    frames, trace, gripper_cmd, success, n = [shot()], [], -1.0, False, 0
    for _ in range(max_decisions):
        closed = gripper_cmd > 0
        prim, phase, err = oracle.decide(obs, closed)
        action = libero_action(prim, gripper_cmd, magnitude)
        if prim in ("open", "close"):
            gripper_cmd = float(action[6])
        before = np.asarray(obs["robot0_eef_pos"], float)
        for _ in range(steps):
            obs, _, done, _ = env.step(action)
            n += 1
            if n % 2 == 0:
                frames.append(shot())
            if done or env.check_success():
                success = True
                break
        frames.append(shot())
        key = PRIMITIVE_IDS[prim]
        trace.append({"options": {PRIMITIVE_IDS[p]: float(p == prim) for p in legal_primitives(closed)},
                      "choice": key, "p": 1.0, "gripper": "closed" if closed else "open",
                      "delta_m": (np.asarray(obs["robot0_eef_pos"], float) - before).tolist(),
                      "reason": reason(prim, phase, err)})
        if success:
            break
    env.close()
    return {"task": task_text, "success": success, "trace": trace}, frames


def per_decision(frames, n_dec):
    """Frames of each decision (frame 0, the start, goes with decision 0)."""
    out = [frames[1 + FRAMES_PER_DECISION * d: 1 + FRAMES_PER_DECISION * (d + 1)] for d in range(n_dec)]
    out[0] = [frames[0]] + out[0]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="libero_loop output of the model, e.g. runs/<run>/libero_loop/lora")
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--init", type=int, required=True)
    ap.add_argument("--label", default=None, help="model heading (default: the run folder name)")
    ap.add_argument("--slow", type=float, default=2.0)
    ap.add_argument("--stack", action="store_true", help="oracle above the model instead of side by side")
    ap.add_argument("--panel-width", type=int, default=440)
    ap.add_argument("--libero-root", default=str(ROOT.parent / "external" / "LIBERO"))
    ap.add_argument("--out", default=None,
                    help="default: <run>/videos_compare/task<tt>_init<ii>[_stack].mp4")
    args = ap.parse_args()

    import imageio.v2 as imageio

    run = Path(args.run)
    name = f"task{args.task:02d}_init{args.init:02d}"
    row = next((r for r in map(json.loads, open(run / "episodes.jsonl"))
                if r["task_id"] == args.task and r["init_id"] == args.init), None)
    if row is None:
        sys.exit(f"no episode task {args.task} init {args.init} in {run / 'episodes.jsonl'}")
    src = run / "videos" / f"{name}.mp4"
    if not src.exists():
        sys.exit(f"{src} not found: render it with scripts/libero_replay_progress.py --video {args.task} {args.init}")
    summary = json.loads((run / "summary.json").read_text())
    m_frames = imageio.mimread(src, memtest=False)
    size = m_frames[0].shape[0]
    o_row, o_frames = oracle_episode(args.task, args.init, row["task"], summary["max_decisions"],
                                     summary["steps_per_decision"], summary["magnitude"], size, args.libero_root)

    sides = [(o_row, per_decision(o_frames, len(o_row["trace"])),
              "Scripted oracle (reads true object positions)",
              "Not a learned model: a fixed rule that knows where the bowl and plate are. Reference only."),
             (row, per_decision(m_frames, len(row["trace"])), args.label or f"Model: {run.name}",
              "Every 0.6 s the model sees the camera image, the instruction and the robot state, and picks one "
              "option.")]
    n_dec = max(len(s[0]["trace"]) for s in sides)
    out = Path(args.out) if args.out else run / "videos_compare" / f"{name}{'_stack' if args.stack else ''}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    half = size + args.panel_width
    gap = 8
    dims = (half, 2 * size + gap) if args.stack else (2 * half + gap, size)
    pos = (lambda j: (0, j * (size + gap))) if args.stack else (lambda j: (j * (half + gap), 0))
    with imageio.get_writer(out, fps=20 / args.slow, macro_block_size=1) as w:
        for d in range(n_dec):
            n_fr = max(len(chunks[min(d, len(chunks) - 1)]) for _, chunks, _, _ in sides)
            pans = [panel(r, min(d, len(r["trace"]) - 1), size, args.panel_width, note, heading)
                    for r, _, heading, note in sides]
            for k in range(n_fr):
                canvas = Image.new("RGB", dims, BG)
                for j, ((r, chunks, _, _), pan) in enumerate(zip(sides, pans)):
                    chunk = chunks[min(d, len(chunks) - 1)]
                    fr = chunk[min(k, len(chunk) - 1)] if d < len(chunks) else chunk[-1]
                    x, y = pos(j)
                    canvas.paste(Image.fromarray(fr), (x, y))
                    canvas.paste(pan, (x + size, y))
                w.append_data(np.asarray(canvas))
        for _ in range(int(20 / args.slow * 2)):  # hold the end for 2 s
            w.append_data(np.asarray(canvas))
    print(f"{out}  oracle success={o_row['success']} ({len(o_row['trace'])} decisions), "
          f"model success={row['success']} ({len(row['trace'])} decisions)")


if __name__ == "__main__":
    main()
