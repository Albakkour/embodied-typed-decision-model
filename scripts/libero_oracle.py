"""Scripted LIBERO-Spatial oracle over the shared primitives, reading object positions from the simulator.

It answers the next_action question of scripts/libero_loop.py (move forward/backward/left/right/up/down,
open/close gripper) with the action a careful operator would take now, given the true positions of the
bowl and the plate. It is only a labeller for training data (scripts/generate_libero_dagger.py); the
model never sees these positions.

Phases, decided from the current state alone (so it can label any state the model visits):
  approach   gripper open: rise if low and far, then move over the grasp point, then lower onto it, close
  regrasp    gripper closed but the bowl is not between the fingers: open
  carry      holding the bowl: lift to carry height, move over the plate, lower, open

The grasp point (bowl origin + GRASP_OFFSET) and the release point (plate + RELEASE_OFFSET) come from the
LIBERO-Spatial human demonstrations (eef relative to the bowl when the gripper closes, relative to the
plate when it opens): the demos take the bowl by its rim on the robot's right side.

Usage (oracle alone, to check that its labels solve the tasks with these primitives):
    MUJOCO_GL=egl .venv-train/bin/python scripts/libero_oracle.py --inits 10 49
"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.conversion.shared_contract import LIBERO_MOVE_MAGNITUDE, PRIMITIVE_IDS, libero_action  # noqa: E402

GRASP_OFFSET = np.array([0.012, -0.043, 0.045])    # eef - bowl at the grasp (side -1), from the demos
# Rim side taken per task: -1 = the robot's right side (as in the demos), +1 = the left side, where the right
# side is blocked (bowl next to the wooden cabinet). Chosen by running both sides (--side) on initial states
# 10-14 (successes out of 5, side -1 / +1): task 0 5/3, 1 4/3, 2 3/5, 3 4/3, 4 0/0, 5 3/3, 6 0/2, 7 4/4,
# 8 3/5, 9 1/4.
GRASP_SIDE = {0: -1, 1: -1, 2: 1, 3: -1, 4: -1, 5: -1, 6: 1, 7: -1, 8: 1, 9: 1}
# Task 4 (bowl inside the top drawer): the drawer walls block the fingers on both sides, the oracle never
# succeeds, so its labels are not used (generate_libero_dagger.py skips it).
UNSOLVED_TASKS = {4}
XY_TOL = 0.018           # about half a primitive step (3.4 cm)
CARRY_HEIGHT = 0.10      # bowl bottom above the plate while carrying
RELEASE_HEIGHT = 0.035   # lower the held bowl until its bottom is at most this above the plate, then open
SAFE_CLEARANCE = 0.10    # eef height above the grasp point before moving far sideways with an open gripper
HOLD_DIST = 0.09         # bowl origin within this of the eef with closed, blocked fingers = holding
EMPTY_WIDTH = 0.0025     # finger opening above this when closed = something between the fingers (empty: 1.8 mm)
RELEASED_XY = 0.05       # bowl within this of the plate centre (and low) with an open gripper = released


class Oracle:
    def __init__(self, bowl="akita_black_bowl_1", plate="plate_1", side=-1):
        self.bowl, self.plate = bowl, plate
        self.grasp_offset = GRASP_OFFSET * np.array([1.0, float(-side), 1.0])  # written for side -1

    def holding(self, obs, closed):
        if not closed:
            return False
        rel = np.asarray(obs["robot0_eef_pos"]) - np.asarray(obs[f"{self.bowl}_pos"])
        width = abs(obs["robot0_gripper_qpos"][0]) + abs(obs["robot0_gripper_qpos"][1])
        return float(np.linalg.norm(rel)) < HOLD_DIST and width > EMPTY_WIDTH  # fingers stopped by the rim

    @staticmethod
    def _horizontal(err, tol=XY_TOL):
        """Primitive that reduces the larger horizontal error, or None if both are within tolerance."""
        ax = int(np.argmax(np.abs(err[:2])))
        if abs(err[ax]) < tol:
            return None
        if ax == 0:
            return "forward" if err[0] > 0 else "backward"
        return "left" if err[1] > 0 else "right"

    def __call__(self, obs, closed):
        """The primitive to take now (shared_contract names: forward ... down, open, close) and the phase."""
        prim, phase, _ = self.decide(obs, closed)
        return prim, phase

    def decide(self, obs, closed):
        """(primitive, phase, err): err is the remaining offset to the current target (None in regrasp)."""
        eef = np.asarray(obs["robot0_eef_pos"], float)
        bowl = np.asarray(obs[f"{self.bowl}_pos"], float)
        plate = np.asarray(obs[f"{self.plate}_pos"], float)
        if closed and not self.holding(obs, closed):
            return "open", "regrasp", None
        if not closed and np.linalg.norm(bowl[:2] - plate[:2]) < RELEASED_XY and bowl[2] < plate[2] + 0.06:
            return "up", "retreat", np.array([0.0, 0.0, 1.0])  # bowl let go on the plate: back off, let it settle
        if not closed:
            target = bowl + self.grasp_offset
            err = target - eef
            far = np.linalg.norm(err[:2]) > 2 * XY_TOL
            if far and eef[2] < target[2] + SAFE_CLEARANCE - XY_TOL and err[2] < 0.06:
                return "up", "approach", err
            h = self._horizontal(err)
            if h:
                return h, "approach", err
            if err[2] < 0:  # lower until at or below the grasp height (the table stops the fingers)
                return "down", "approach", err
            return "close", "approach", err
        # Carrying: the bowl itself is steered over the plate centre.
        err = np.array([plate[0] - bowl[0], plate[1] - bowl[1], 0.0])
        lift = bowl[2] - plate[2]
        h = self._horizontal(err)
        if h and lift < CARRY_HEIGHT - XY_TOL:
            return "up", "carry", np.array([0.0, 0.0, 1.0])
        if h:
            return h, "carry", err
        if lift > RELEASE_HEIGHT:
            return "down", "carry", np.array([0.0, 0.0, -1.0])
        return "open", "carry", err


def legal_key(prim, closed):
    """Option key of a primitive (shared_contract.PRIMITIVE_IDS); the no-op gripper action never happens."""
    if (prim == "close" and closed) or (prim == "open" and not closed):
        raise ValueError(f"oracle chose a no-op: {prim}")
    return PRIMITIVE_IDS[prim]


def make_env(suite_name, tid, camera_size):
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(tid)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    # LIBERO's own init-state files are trusted package data (numpy arrays pickled by torch).
    inits = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file),
                       weights_only=False)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=camera_size, camera_widths=camera_size)
    env.seed(0)
    return env, task, inits


def oracle_for(env, tid, side=None):
    bowl, plate = env.env.obj_of_interest[:2]
    return Oracle(bowl, plate, side if side is not None else GRASP_SIDE.get(tid, -1))


def run_oracle_episode(env, init_state, oracle, max_decisions, steps, magnitude, settle=10, shot=None):
    """shot(caption), if given, is called every second control step (video frames)."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(settle):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    gripper_cmd, trace = -1.0, []
    if shot:
        shot("start")
    for d in range(max_decisions):
        closed = gripper_cmd > 0
        prim, phase = oracle(obs, closed)
        action = libero_action(prim, gripper_cmd, magnitude)
        if prim in ("open", "close"):
            gripper_cmd = float(action[6])
        trace.append((prim, phase))
        for k in range(steps):
            obs, _, done, _ = env.step(action)
            ok = done or env.check_success()
            if shot and (k % 2 == 1 or ok):
                shot(f"decision {d + 1}/{max_decisions}: {CAPTION.get(prim, prim)}  ({phase})"
                     + ("  -> task done" if ok else ""))
            if ok:
                return True, trace
    return False, trace


CAPTION = {"left": "move left", "right": "move right", "forward": "move forward", "backward": "move backward",
           "up": "move up", "down": "move down", "close": "close gripper", "open": "open gripper"}


class VideoShot:
    """Frames of one oracle episode with a caption bar under the agentview image."""

    def __init__(self, env, title, size=512):
        self.env, self.title, self.size, self.frames = env, title, size, []

    def __call__(self, caption):
        from PIL import Image, ImageDraw, ImageFont

        img = self.env.env.sim.render(camera_name="agentview", height=self.size, width=self.size)[::-1]
        canvas = Image.new("RGB", (self.size, self.size + 64), (24, 26, 31))
        canvas.paste(Image.fromarray(np.ascontiguousarray(img)), (0, 0))
        draw = ImageDraw.Draw(canvas)
        try:
            f1 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
            f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        except OSError:
            f1 = f2 = ImageFont.load_default()
        draw.text((10, self.size + 8), self.title, fill=(235, 235, 235), font=f1)
        draw.text((10, self.size + 36), caption, fill=(80, 170, 255), font=f2)
        self.frames.append(np.asarray(canvas))

    def save(self, path, fps=10):
        import imageio.v2 as imageio

        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps, macro_block_size=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--libero-root", default=str(ROOT.parent / "external" / "LIBERO"))
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", type=int, nargs="*", default=None)
    ap.add_argument("--inits", type=int, nargs=2, default=[10, 49], help="inclusive range of initial states")
    ap.add_argument("--max-decisions", type=int, default=40)
    ap.add_argument("--magnitude", type=float, default=LIBERO_MOVE_MAGNITUDE)
    ap.add_argument("--steps-per-decision", type=int, default=12)
    ap.add_argument("--side", type=int, choices=[-1, 1], default=None, help="override GRASP_SIDE for every task")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON with per-episode results")
    ap.add_argument("--video-dir", type=Path, default=None,
                    help="save a captioned video (half speed) of the episodes in --video-inits")
    ap.add_argument("--video-inits", type=int, nargs="*", default=[0, 1])
    args = ap.parse_args()

    from libero_loop import libero_setup

    libero_setup(args.libero_root)
    results, phases = collections.defaultdict(list), collections.Counter()
    rows = []
    for tid in args.tasks if args.tasks is not None else range(10):
        env, task, inits = make_env(args.suite, tid, 64)
        oracle = oracle_for(env, tid, args.side)
        t0 = time.time()
        for i in range(args.inits[0], min(args.inits[1], len(inits) - 1) + 1):
            shot = None
            if args.video_dir and i in args.video_inits:
                shot = VideoShot(env, "Scripted oracle (reads the true object positions)")
            ok, trace = run_oracle_episode(env, inits[i], oracle, args.max_decisions, args.steps_per_decision,
                                           args.magnitude, shot=shot)
            if shot:
                shot.save(args.video_dir / f"task{tid:02d}_init{i:02d}.mp4")
            results[tid].append(ok)
            phases.update(p for _, p in trace)
            rows.append({"task_id": tid, "init_id": i, "success": ok, "decisions": len(trace),
                         "trace": [p for p, _ in trace]})
        env.close()
        print(f"task {tid}: {sum(results[tid])}/{len(results[tid])}  ({time.time() - t0:.0f} s)  {task.language}",
              flush=True)
    n = sum(len(v) for v in results.values())
    s = sum(sum(v) for v in results.values())
    print(f"oracle success {s}/{n} = {s / max(n, 1):.2f}; phases {dict(phases)}")
    if args.out:
        args.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
