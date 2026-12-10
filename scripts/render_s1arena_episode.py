"""Re-play one cached System1-Arena tabletop episode in Meta-World and render it to a video and a JSON for the demo.

S1-Arena caches every closed-loop episode with its seed and the trace of the model's choices
(results/episodes/<model>/<env>.jsonl). Meta-World is deterministic for a seed, so re-building the
environment with that seed and applying the same choices reproduces the episode; the script checks this
against the cached outcome (success and simulation steps) and says so.

Which episode, by a fixed rule unless --seed is given: the successful episode with the fewest decisions,
else the episode that used the most decisions (lowest seed on ties).

Usage (S1-Arena next to the repository; MUJOCO_GL=egl on a headless node):
    MUJOCO_GL=egl .venv-train/bin/python scripts/render_s1arena_episode.py \
        ../external/S1-Arena/results/episodes/<model>/embodied__tabletop_loop__reach.jsonl --out demo/loop_reach
Writes <out>/episode.mp4 (if imageio-ffmpeg is installed, else episode.gif) and <out>/episode.json
(one JPEG per decision, the choice, its confidence and the outcome) for scripts/make_demo.py.
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_rows(path):
    rows = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if "trace" in row and not row.get("error"):
                    rows[row["seed"]] = row  # later rows replace earlier ones for a seed
    if not rows:
        sys.exit(f"no finished episodes in {path}")
    return rows


def pick(rows, seed=None):
    if seed is not None:
        if seed not in rows:
            sys.exit(f"seed {seed} not in the file (seeds: {sorted(rows)})")
        return rows[seed], "chosen by hand"
    wins = [r for r in rows.values() if r["outcome"].get("success")]
    if wins:
        return min(wins, key=lambda r: (r["decisions"], r["seed"])), "the successful episode with the fewest decisions"
    return min(rows.values(), key=lambda r: (-r["decisions"], r["seed"])), "no success: the episode with the most decisions"


def env_class(name):
    from s1arena.envs.embodied import tabletop_loop as T
    for obj in vars(T).values():
        if isinstance(obj, type) and getattr(obj, "name", None) == name:
            return obj
    sys.exit(f"no tabletop environment named {name}")


def jpeg(frame, width):
    im = Image.fromarray(frame)
    im.thumbnail((width, width))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", type=Path, help="S1-Arena results/episodes/<model>/<env>.jsonl")
    parser.add_argument("--arena", type=Path, default=Path(__file__).resolve().parents[1].parent / "external" / "S1-Arena")
    parser.add_argument("--env", default=None, help="environment name (default: from the file name)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--camera", default="corner")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--every", type=int, default=4, help="simulation steps per video frame")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--json-width", type=int, default=480)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.arena))
    import mujoco

    env_name = args.env or args.episodes.stem.replace("__", "/")
    rows = load_rows(args.episodes)
    row, rule = pick(rows, args.seed)
    env = env_class(env_name)()
    env.reset(row["seed"])
    height = args.width * 3 // 4
    renderer = mujoco.Renderer(env.env.model, height, args.width)

    def shot():
        renderer.update_scene(env.env.data, camera=args.camera)
        return np.ascontiguousarray(np.flipud(renderer.render()))  # Meta-World's cameras render upside down

    frames = [shot()]
    step = env._step

    def recording_step(move):
        step(move)
        if env.steps % args.every == 0:
            frames.append(shot())

    env._step = recording_step
    decisions = []
    for entry in row["trace"]:
        if env.done():
            break
        state = env.observe().state
        env.act(entry["c"])
        frames.append(shot())
        decisions.append({"choice": entry["c"]["action"], "confidence": entry["p"], "failed": bool(entry.get("x")),
                          "gripper": state.get("gripper", ""), "frame": jpeg(frames[-1], args.json_width),
                          "video_frame": len(frames) - 1, "result": env.last})
    outcome = env.outcome()
    cached = row["outcome"]
    same = bool(outcome["success"]) == bool(cached.get("success")) and outcome["env_steps"] == cached.get("env_steps")
    env.close()
    renderer.close()  # free the GL context now, not at interpreter exit (EGL complains there)

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
        video = args.out / "episode.mp4"
        imageio.mimsave(video, frames, fps=args.fps, macro_block_size=1)
    except Exception as error:  # no ffmpeg backend: a GIF still plays everywhere
        print(f"mp4 failed ({type(error).__name__}: {error}); writing a GIF")
        video = args.out / "episode.gif"
        Image.fromarray(frames[0]).save(video, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]],
                                        duration=int(1000 / args.fps), loop=0)
    summary = {"env": env_name, "model": row.get("model"), "seed": row["seed"], "rule": rule,
               "episodes_in_file": len(rows), "successes_in_file": sum(bool(r["outcome"].get("success")) for r in rows.values()),
               "success": bool(cached.get("success")), "env_steps": cached.get("env_steps"),
               "replay_matches_cache": same, "video": video.name, "decisions": decisions}
    with open(args.out / "episode.json", "w") as f:
        json.dump(summary, f)
    print(f"{env_name} seed {row['seed']} ({rule}): success={summary['success']}, {len(decisions)} decisions, "
          f"{len(frames)} frames -> {video}; replay matches cache: {same}")
    if not same:
        print(f"warning: replay gave {outcome}, cache says {cached}")


if __name__ == "__main__":
    main()
