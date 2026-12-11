"""Pick-and-place closed loop of the JEV model card's robot-arm protocol, answered by our typed-decision model.

The scene and the two protocols are copied unchanged in integrations/pickplace/arm_env.py (MuJoCo gantry arm,
three cubes, a yellow tray, scenes from seeds 1..20). Only the model call differs: every question is asked as
one choice record through our collator and answered at the decision token, with images placed where the
protocol puts them (record `image_positions`, as for ERQA).

  servo   two binary questions per step on the top camera (left/right, above/below), bisection steps,
          scripted descent/grasp/lift/release; the JEV-27B-VL card reports 75 % of 20 scenes.
  direct  one choice among 8 motor actions per step (front + top camera, gripper state, last actions);
          the card reports 0 of 10 for JEV-27B-VL.

--oracle answers from the simulator state instead of a model, to check the harness (should solve ~all scenes).
--replay <episodes.jsonl> answers with the probabilities saved there, in order: the simulation is deterministic, so
this re-renders a saved episode (e.g. as video) without the model or a GPU.

Writes <out>/<tag>_<protocol>/episodes.jsonl (one line per seed, every decision's probabilities), summary.json
and, with --video-episodes, videos/seed<NN>.mp4 (needs imageio). Seeds already in episodes.jsonl are skipped.

Usage (repository root):
    MUJOCO_GL=egl .venv-train/bin/python scripts/pick_place_loop.py configs/train_qwen3.5-4b_v2.yaml \
        --adapter runs/qwen3.5-4b-lora_v2/best --protocol servo
    MUJOCO_GL=egl .venv-train/bin/python scripts/pick_place_loop.py configs/train_qwen3.5-4b_v2.yaml --oracle
Without --adapter (and without --oracle) the base model runs.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integrations" / "pickplace"))
import arm_env  # noqa: E402

SOURCE = "PP/arm"


class Decider:
    """Our model (base or with an adapter) answering one choice question with one or more images."""

    def __init__(self, config, adapter, temperatures, both_orders):
        import torch
        import yaml

        from src.training.data import DecisionCollator
        from src.training.model import label_token_ids, load_model, load_processor

        with open(config) as f:
            cfg = yaml.safe_load(f)
        model_cfg = dict(cfg["model"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            model_cfg["dtype"] = "float16"
        if self.device.type == "cpu":
            model_cfg["dtype"] = "float32"
        processor = load_processor(model_cfg)
        self.collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                         include_state=(cfg.get("data") or {}).get("include_state", True))
        self.model = load_model(model_cfg, adapter_path=adapter).to(self.device).eval()
        self.temperature = 1.0
        if temperatures and Path(temperatures).exists():
            with open(temperatures) as f:
                self.temperature = float(json.load(f).get("choice", 1.0))
        self.both_orders = both_orders
        self.torch = torch
        self.n = 0

    def _probs(self, images, question, options):
        from src.training.model import decision_logits

        text, positions = "", []
        for title, _ in images:
            text += title + " "
            positions.append(len(text))
            text += "\n"
        rec = {"id": f"pp{self.n}", "source": SOURCE, "qtype": "choice", "question": text + question,
               "options": list(options), "answer": options[0], "image_positions": positions}
        self.n += 1
        enc, _ = self.collator([(rec, [im for _, im in images])])
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            logits = decision_logits(self.model, enc)[0].float() / self.temperature
        return self.torch.softmax(logits, -1).tolist()

    def __call__(self, images, question, options, env=None):
        t0 = time.time()
        p = self._probs(images, question, options)
        if self.both_orders:  # average over the reversed option order, to cancel any letter bias
            q = self._probs(images, question, options[::-1])[::-1]
            p = [(a + b) / 2 for a, b in zip(p, q)]
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        return [round(float(x), 5) for x in p], time.time() - t0


def oracle(images, question, options, env=None):
    """Correct answer from the simulator state (top camera: image right = +x, image up = +y)."""
    if options == ["left", "right"] or options == ["above", "below"]:
        if "black dot" in question:
            what, ref = env.cube_pos(env.target), env.g
        else:
            what, ref = np.array([*env.tray, 0.0]), env.g
        if options[0] == "left":
            first = what[0] < ref[0]
        else:
            first = what[1] > ref[1]
        return ([1.0, 0.0] if first else [0.0, 1.0]), 0.0
    # direct protocol: a scripted policy over the 8 actions (indices of arm_env.ACTIONS)
    goal = env.cube_pos(env.target)[:2] if env.held is None else np.array(env.tray)
    dx, dy = goal[0] - env.g[0], goal[1] - env.g[1]
    aligned = abs(dx) <= arm_env.STEP / 2 and abs(dy) <= arm_env.STEP / 2
    top = env.g[2] >= arm_env.ZTOP - 1e-6
    low = env.g[2] <= arm_env.ZLOW + 1e-6
    if env.held is None and env.closed:
        a = 7  # missed grasp: open again
    elif not aligned:
        if not top:
            a = 5  # raise before moving sideways
        elif abs(dx) > arm_env.STEP / 2:
            a = 1 if dx > 0 else 0
        else:
            a = 2 if dy > 0 else 3
    elif env.held is None:
        a = 6 if low else 4
    else:
        a = 7
    p = [0.0] * len(options)
    p[a] = 1.0
    return p, 0.0


class Replay:
    """Answers each question with the next saved probabilities of one episode (servo or direct)."""

    def __init__(self, path):
        self.rows = {json.loads(line)["seed"]: json.loads(line) for line in open(path)}
        self.queue = []

    def start(self, seed):
        steps = self.rows[seed]["steps"]
        if self.rows[seed]["protocol"] == "servo":
            self.queue = [p for s in steps for p in (s["p_left_right"], s["p_above_below"])]
        else:
            self.queue = [s["probs"] for s in steps]

    def __call__(self, images, question, options, env=None):
        if not self.queue:
            raise RuntimeError("replay ran out of saved answers: the episode diverged")
        return self.queue.pop(0), 0.0


def compose(front, top, caption):
    from PIL import Image, ImageDraw

    can = Image.new("RGB", (front.width + top.width, max(front.height, top.height) + 28), (248, 248, 250))
    can.paste(front, (0, 0))
    can.paste(top, (front.width, 0))
    ImageDraw.Draw(can).text((6, can.height - 22), caption, fill=(20, 20, 20))
    return np.asarray(can)


def save_video(frames, path, fps=4):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed: no video", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, [compose(*fr) for fr in frames], fps=fps, macro_block_size=1)


def summarize(rows, protocol):
    n = len(rows)
    lat = sorted(x for r in rows for x in r["latency_s"])
    s = {"protocol": protocol, "episodes": n, "success": sum(r["success"] for r in rows) / max(n, 1),
         "successes": sum(r["success"] for r in rows),
         "mean_decisions": float(np.mean([r["decisions"] for r in rows])) if rows else 0.0,
         "median_ms": 1000 * lat[len(lat) // 2] if lat else None}
    if protocol == "servo":
        s["grasped"] = sum(r["grasped"] for r in rows) / max(n, 1)
        s["median_err_cube_cm"] = float(np.median([r["err_cube_cm"] for r in rows])) if rows else None
        s["median_err_tray_cm"] = float(np.median([r["err_tray_cm"] for r in rows])) if rows else None
    else:
        acts = [a for r in rows for a in r["actions"]]
        s["action_shares"] = {a.split(" (")[0]: round(acts.count(a.split(" (")[0]) / max(len(acts), 1), 3)
                              for a in arm_env.ACTIONS}
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--oracle", action="store_true", help="answer from the simulator state (harness check)")
    ap.add_argument("--replay", default=None, help="episodes.jsonl whose saved answers are replayed")
    ap.add_argument("--protocol", choices=["servo", "direct"], default="servo")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)),
                    help="scene seeds (default 1..20, the card's protocol)")
    ap.add_argument("--temperatures", default=None,
                    help="default: <adapter>/eval/temperatures.json, or <output_dir>/eval/temperatures.json")
    ap.add_argument("--both-orders", action="store_true", help="average each question over both option orders")
    ap.add_argument("--out", default=None, help="default: <output_dir>/pick_place")
    ap.add_argument("--tag", default=None, help="default: lora, base or oracle")
    ap.add_argument("--video-episodes", type=int, default=0)
    args = ap.parse_args()

    import yaml

    with open(args.config) as f:
        output_dir = Path(yaml.safe_load(f)["output_dir"])
    tag = args.tag or ("oracle" if args.oracle else ("replay" if args.replay else ("lora" if args.adapter else "base")))
    if args.both_orders:
        tag += "_both"
    out = Path(args.out or output_dir / "pick_place") / f"{tag}_{args.protocol}"
    out.mkdir(parents=True, exist_ok=True)

    if args.oracle:
        ask = oracle
    elif args.replay:
        ask = Replay(args.replay)
    else:
        temps = args.temperatures or str((Path(args.adapter) if args.adapter else output_dir) / "eval" / "temperatures.json")
        ask = Decider(args.config, args.adapter, temps, args.both_orders)
        print(f"model ready, choice temperature {ask.temperature:.3f}", flush=True)

    ep_file = out / "episodes.jsonl"
    rows = [json.loads(line) for line in ep_file.open()] if ep_file.exists() else []
    done = {r["seed"] for r in rows}
    run_episode = arm_env.episode_servo if args.protocol == "servo" else arm_env.episode_direct
    for i, seed in enumerate(args.seeds):
        if seed in done:
            continue
        frames = [] if i < args.video_episodes else None
        if args.replay:
            ask.start(seed)
        t0 = time.time()
        row = run_episode(seed, ask, frames)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        with ep_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        extra = (f"grasp {row['grasped']} err cube/tray {row['err_cube_cm']}/{row['err_tray_cm']} cm"
                 if args.protocol == "servo" else f"actions {' '.join(a.split()[0][:2] + a.split()[-1][:2] for a in row['actions'])}")
        print(f"seed {seed:2d} {row['target']:5s} success {row['success']!s:5s} decisions {row['decisions']:3d} "
              f"{extra} ({row['seconds']} s)", flush=True)
        if frames:
            save_video(frames, out / "videos" / f"seed{seed:02d}.mp4")

    rows = [r for r in rows if r["seed"] in set(args.seeds)]
    summary = summarize(rows, args.protocol)
    summary.update({"tag": tag, "adapter": args.adapter, "config": args.config})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
