"""How close did each failed closed-loop episode get? Replays scripts/libero_loop.py episodes in the simulator.

The executed primitives in episodes.jsonl are replayed from the same initial state (MuJoCo is deterministic,
checked against the recorded end-effector moves), and the true object positions give per-episode progress:
whether the bowl was ever held (scripts/libero_oracle.py's grasp test) or lifted (> 3 cm, which it cannot do
by itself), its highest lift, its closest horizontal distance to the plate centre while lifted, and where it
ended. A progress stage summarises it:
0 never held, 1 held, 2 lifted >= 3 cm, 3 lifted and brought within 10 cm of the plate, 4 within 5 cm.

    MUJOCO_GL=egl .venv-train/bin/python scripts/libero_replay_progress.py runs/<run>/libero_loop/lora \
        [--episodes all|video] [--out progress.jsonl]
    ... --video 2 8   also writes <run>/videos/task02_init08.mp4 from the replay (same frame layout as
                      libero_loop.py, for episodes it did not record; then scripts/render_libero_overlay.py)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from libero_loop import libero_setup, save_video  # noqa: E402
from libero_oracle import make_env, oracle_for  # noqa: E402
from src.conversion.shared_contract import ID_TO_PRIMITIVE, libero_action  # noqa: E402

LIFT = 0.03


def replay(env, init_state, row, oracle, settle, steps, magnitude, frames=None, every=2, size=512):
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(settle):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    def shot():
        if frames is not None:
            frames.append(np.ascontiguousarray(env.env.sim.render(camera_name="agentview", height=size,
                                                                  width=size)[::-1]))

    shot()
    n_steps = 0
    bowl0 = np.asarray(obs[f"{oracle.bowl}_pos"], float)
    gripper_cmd = -1.0
    held = lifted = 0
    max_lift, best_xy, drift = 0.0, np.inf, 0.0
    for t in row["trace"]:
        prim = ID_TO_PRIMITIVE[t["choice"]]
        action = libero_action(prim, gripper_cmd, magnitude)
        if prim in ("open", "close"):
            gripper_cmd = float(action[6])
        before = np.asarray(obs["robot0_eef_pos"], float)
        for _ in range(steps):
            obs, _, _, _ = env.step(action)
            n_steps += 1
            if n_steps % every == 0:
                shot()
        shot()
        delta = np.asarray(obs["robot0_eef_pos"], float) - before
        drift = max(drift, float(np.abs(delta - np.asarray(t["delta_m"])).max()))
        bowl = np.asarray(obs[f"{oracle.bowl}_pos"], float)
        plate = np.asarray(obs[f"{oracle.plate}_pos"], float)
        lift = bowl[2] - bowl0[2]
        is_held = oracle.holding(obs, gripper_cmd > 0)
        held += int(is_held)
        max_lift = max(max_lift, lift)
        if lift > LIFT:  # the bowl cannot rise by itself: carried (the grasp test misses tight rim grasps)
            lifted += 1
            best_xy = min(best_xy, float(np.linalg.norm(bowl[:2] - plate[:2])))
    end_xy = float(np.linalg.norm(bowl[:2] - plate[:2]))
    stage = 0
    if held or lifted:
        stage = 1
    if lifted:
        stage = 2
    if best_xy < 0.10:
        stage = 3
    if best_xy < 0.05:
        stage = 4
    return {"held_decisions": held, "lifted_decisions": lifted, "max_lift_cm": round(100 * max_lift, 1),
            "closest_to_plate_cm": None if best_xy == np.inf else round(100 * best_xy, 1),
            "end_bowl_to_plate_cm": round(100 * end_xy, 1), "stage": stage,
            "replay_drift_mm": round(1000 * drift, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="libero_loop output folder holding episodes.jsonl")
    ap.add_argument("--episodes", choices=["all", "video"], default="video",
                    help="video: only the episodes with a saved video")
    ap.add_argument("--libero-root", default=str(ROOT.parent / "external" / "LIBERO"))
    ap.add_argument("--video", type=int, nargs=2, metavar=("TASK", "INIT"), default=None,
                    help="replay only this episode and save its video to <run>/videos/")
    ap.add_argument("--out", type=Path, default=None, help="default: <run>/progress.jsonl")
    args = ap.parse_args()
    run = Path(args.run)
    summary = json.loads((run / "summary.json").read_text())
    rows = [json.loads(line) for line in (run / "episodes.jsonl").open()]
    if args.episodes == "video" and not args.video:
        rows = [r for r in rows if (run / "videos" / f"task{r['task_id']:02d}_init{r['init_id']:02d}.mp4").exists()]
    libero_setup(args.libero_root)
    if args.video:
        tid, iid = args.video
        row = next(r for r in rows if r["task_id"] == tid and r["init_id"] == iid)
        env, _, inits = make_env(summary.get("suite", "libero_spatial"), tid, 64)
        frames = []
        p = replay(env, inits[iid], row, oracle_for(env, tid), 10, summary["steps_per_decision"],
                   summary["magnitude"], frames)
        path = run / "videos" / f"task{tid:02d}_init{iid:02d}.mp4"
        path.parent.mkdir(exist_ok=True)
        save_video(frames, path, 20)
        print(json.dumps(p), path, len(frames), "frames")
        env.close()
        return
    out = []
    for tid in sorted({r["task_id"] for r in rows}):
        env, _, inits = make_env(summary.get("suite", "libero_spatial"), tid, 64)
        oracle = oracle_for(env, tid)
        for r in sorted((r for r in rows if r["task_id"] == tid), key=lambda r: r["init_id"]):
            p = replay(env, inits[r["init_id"]], r, oracle, 10, summary["steps_per_decision"], summary["magnitude"])
            out.append({"task_id": tid, "init_id": r["init_id"], "success": r["success"], **p})
            print(json.dumps(out[-1]), flush=True)
        env.close()
    path = args.out or run / "progress.jsonl"
    path.write_text("".join(json.dumps(o) + "\n" for o in out))


if __name__ == "__main__":
    main()
