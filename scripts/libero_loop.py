"""Closed-loop LIBERO evaluation: the typed-decision model drives the simulated robot on its own.

At every decision the model gets exactly what an S1 training record holds: the agentview camera image
(256 x 256, flipped upright as in out/v2/s1/libero_demo), the task, the gripper state and the 8-D robot
state, and the next_action question over every legal primitive (src/conversion/shared_contract.py). The
most probable option is executed for 0.6 s (12 control steps at 20 Hz) with the same normalized OSC
command as the S1 data (libero_action, magnitude 0.25, about 3.5 cm), until LIBERO reports success or the
decision budget runs out. No history, no replanning, no image other than the current frame.

The training data are LIBERO-Spatial demonstrations, so the default suite is libero_spatial: the same
10 tasks, started from LIBERO's own initial states (which the demonstrations do not use).

Optional control rules (--rule, --sample) are reported apart as "model + rule": they only use what the
loop itself knows (the model's probabilities and the actions it already executed), never simulator state.
  no_undo      the top option is skipped if it reverses the previous move (up right after down, ...)
  break_cycle  if the last four executed actions alternate A B A B, both A and B are skipped now
  --sample     draw the action from the model's (calibrated) probabilities instead of taking the argmax
Every decision keeps the model's own argmax (model_choice) next to the executed action (choice).

Writes <out>/<tag>/:
  episodes.jsonl   one line per episode: success, decisions, and per decision every option's probability
  summary.json     success per task and overall, chosen-action shares
  videos/          task<tt>_init<ii>.mp4 for the first --video-episodes episodes of each task
  demo/            task<tt>_init<ii>.json, the same episodes in the scripts/make_demo.py --loop format
Episodes already in episodes.jsonl are skipped, so a job cut by its time limit can be restarted.

Usage (from the repository root, GPU node, LIBERO installed as in jobs/setup_libero.sh):
    MUJOCO_GL=egl .venv-train/bin/python scripts/libero_loop.py configs/train_qwen3.5-4b_v2.yaml \
        --adapter runs/qwen3.5-4b-lora_v2/best --out runs/qwen3.5-4b-lora_v2/libero_loop
Without --adapter the base model runs (temperatures from <output_dir>/eval/temperatures.json).
"""
import argparse
import base64
import collections
import fnmatch
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.conversion.shared_contract import (  # noqa: E402
    ID_TO_PRIMITIVE, LIBERO_MOVE_MAGNITUDE, MOVE, legal_primitives, libero_action,
    next_action_question, robot_state_fields, steps_per_decision)

CONTROL_HZ = 20
SOURCE = "S1/libero"  # the training source whose prompt settings (hidden fields) apply


def libero_setup(libero_root):
    """Make the LIBERO clone importable and point it at its bundled files without its interactive
    first-run question. The repository's top-level `libero` has no __init__.py (namespace package), which
    an editable install does not expose, so the clone is put on sys.path directly."""
    root = str(Path(libero_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    cfg_dir = Path(os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path.home() / ".libero")))
    cfg_file = cfg_dir / "config.yaml"
    if not cfg_file.exists():
        base = Path(libero_root).resolve() / "libero" / "libero"
        if not (base / "bddl_files").is_dir():
            sys.exit(f"LIBERO not found under {libero_root} (expected {base}/bddl_files)")
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text("".join(f"{k}: {v}\n" for k, v in {
            "benchmark_root": base, "bddl_files": base / "bddl_files", "init_states": base / "init_files",
            "datasets": base.parent / "datasets", "assets": base / "assets"}.items()))


class Decider:
    """The trained model (or the base model) answering one next_action question at a time."""

    def __init__(self, config, adapter, temperatures):
        import torch
        import yaml

        from src.training.data import DecisionCollator
        from src.training.model import label_token_ids, load_model, load_processor

        with open(config) as f:
            cfg = yaml.safe_load(f)
        self.model_cfg = dict(cfg["model"])
        hide = (cfg.get("data") or {}).get("hide_state_fields") or {}
        self.hidden = {fld for pat, fields in hide.items() if fnmatch.fnmatch(SOURCE, pat) for fld in fields}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            self.model_cfg["dtype"] = "float16"
        if self.device.type == "cpu":
            self.model_cfg["dtype"] = "float32"
        processor = load_processor(self.model_cfg)
        self.collator = DecisionCollator(processor, label_token_ids(processor.tokenizer),
                                         include_state=(cfg.get("data") or {}).get("include_state", True))
        self.model = load_model(self.model_cfg, adapter_path=adapter).to(self.device).eval()
        self.temperature = 1.0
        if temperatures and Path(temperatures).exists():
            with open(temperatures) as f:
                self.temperature = float(json.load(f).get("choice", 1.0))
        self.torch = torch

    def probs(self, rec, image):
        from src.training.model import decision_logits

        enc, _ = self.collator([(rec, [image])])
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            logits = decision_logits(self.model, enc)[0].float() / self.temperature
        return self.torch.softmax(logits, -1).tolist()


def axis_angle(quat_xyzw):
    """Axis-angle vector of a quaternion (x, y, z, w), as robosuite's quat2axisangle (the RLDS state)."""
    q = np.asarray(quat_xyzw, float)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(1.0 - w * w)
    if den < 1e-8:
        return np.zeros(3)
    return q[:3] * 2.0 * np.arccos(w) / den


def state_vector(obs):
    """8-D LIBERO RLDS state: end-effector position, axis-angle orientation, two finger joints."""
    v = np.concatenate([obs["robot0_eef_pos"], axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
    return [round(float(x), 4) for x in v]


def camera_image(obs):
    from PIL import Image

    return Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1]))  # OpenGL renders upside down


def decision_record(instruction, closed, obs, hidden, name):
    """The flat next_action example of an S1 record (src/data/decision_v2.py flatten), without a gold label."""
    q = next_action_question(legal_primitives(closed))
    fields = robot_state_fields(instruction, 1.0 if closed else 0.0, None)
    fields = {k: v for k, v in fields.items() if k not in hidden}
    keys = list(q["criteria"])
    return {"id": name, "source": SOURCE, "qtype": "choice", "question": q["instructions"],
            "state_fields": fields, "state_vector": state_vector(obs), "option_keys": keys,
            "options": list(q["criteria"].values()), "answer": keys[0], "dist": None}


def jpeg(frame, width):
    from PIL import Image

    im = Image.fromarray(frame)
    im.thumbnail((width, width))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


OPPOSITE = {"move_up": "move_down", "move_down": "move_up", "move_left": "move_right",
            "move_right": "move_left", "move_forward": "move_backward", "move_backward": "move_forward"}
RULES = ("no_undo", "break_cycle")


def apply_rules(keys, probs, executed, rules, rng=None):
    """Executed option index and the rule that changed it (None if the model's own pick stands).

    keys/probs: the options and the model's probabilities; executed: earlier executed option keys.
    With rng the model's pick is sampled from probs, otherwise it is the argmax.
    """
    order = list(np.argsort(probs)[::-1])
    pick = int(rng.choice(len(probs), p=np.asarray(probs) / np.sum(probs))) if rng is not None else int(order[0])
    banned, why = set(), {}
    if "no_undo" in rules and executed and executed[-1] in OPPOSITE:
        banned.add(OPPOSITE[executed[-1]])
        why[OPPOSITE[executed[-1]]] = "no_undo"
    if "break_cycle" in rules and len(executed) >= 4:
        a, b, c, d = executed[-4:]
        if a == c and b == d and a != b:
            for k in (a, b):
                banned.add(k)
                why.setdefault(k, "break_cycle")
    if keys[pick] not in banned:
        return pick, None
    for k in order:
        if keys[k] not in banned:
            return int(k), why[keys[pick]]
    return pick, None


def describe_move(prim, delta):
    """What a primitive did, for the episode log (moves are measured along their own direction)."""
    if prim in MOVE:
        along = float(np.asarray(delta) @ MOVE[prim]) * 100
        return f"{prim}: moved {along:+.1f} cm along it"
    return f"{prim} gripper"


def run_episode(env, init_state, instruction, decider, args, record_video, rng=None):
    """Play one episode; returns (row, frames, demo decisions)."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.settle):  # let the objects settle, as LIBERO's own evaluation does
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    gripper_cmd, success, steps = -1.0, False, 0
    frames, demo, trace = [], [], []

    def shot(o):
        if args.video_size == args.camera_size:
            return np.ascontiguousarray(o["agentview_image"][::-1])
        return np.ascontiguousarray(env.env.sim.render(camera_name="agentview", height=args.video_size,
                                                       width=args.video_size)[::-1])

    if record_video:
        frames.append(shot(obs))
    for d in range(args.max_decisions):
        closed = gripper_cmd > 0
        image = camera_image(obs)
        rec = decision_record(instruction, closed, obs, decider.hidden, f"d{d}")
        t0 = time.perf_counter()
        probs = decider.probs(rec, image)
        latency = (time.perf_counter() - t0) * 1000
        model_k = int(np.argmax(probs))
        k, rule = apply_rules(rec["option_keys"], probs, [t["choice"] for t in trace], args.rules, rng)
        key = rec["option_keys"][k]
        prim = ID_TO_PRIMITIVE[key]
        action = libero_action(prim, gripper_cmd, args.magnitude)
        if prim in ("open", "close"):
            gripper_cmd = float(action[6])
        before = np.array(obs["robot0_eef_pos"], float)
        for _ in range(args.steps_per_decision):
            obs, _, done, _ = env.step(action)
            steps += 1
            if record_video and steps % args.every == 0:
                frames.append(shot(obs))
            if done or env.check_success():
                success = True
                break
        delta = np.array(obs["robot0_eef_pos"], float) - before
        result = describe_move(prim, delta) + (" -> task done" if success else "")
        if rule:
            result = f"[{rule}: model chose {rec['option_keys'][model_k].replace('_', ' ')}] " + result
        trace.append({"options": dict(zip(rec["option_keys"], [round(p, 4) for p in probs])), "choice": key,
                      "p": round(probs[k], 4), "model_choice": rec["option_keys"][model_k],
                      "rule": rule, "sampled": rng is not None, "gripper": rec["state_fields"].get("gripper"),
                      "delta_m": [round(float(x), 4) for x in delta], "latency_ms": round(latency, 1)})
        if record_video:
            frames.append(shot(obs))
            demo.append({"choice": key.replace("_", " "), "confidence": probs[k], "failed": False,
                         "gripper": rec["state_fields"].get("gripper", ""), "frame": jpeg(frames[-1], args.json_width),
                         "video_frame": len(frames) - 1, "result": result})
        if success:
            break
    row = {"success": success, "decisions": len(trace), "env_steps": steps, "trace": trace}
    return row, frames, demo


def save_video(frames, path, fps):
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


def summarize(rows, task_names):
    by_task = collections.defaultdict(list)
    choices = collections.Counter()
    for r in rows:
        by_task[r["task_id"]].append(r["success"])
        choices.update(t["choice"] for t in r["trace"])
    total = sum(choices.values()) or 1
    overrides = collections.Counter(t.get("rule") for r in rows for t in r["trace"] if t.get("rule"))
    tasks = {str(t): {"task": task_names.get(t, ""), "episodes": len(v), "successes": int(sum(v)),
                      "success_rate": round(sum(v) / len(v), 3)} for t, v in sorted(by_task.items())}
    n = sum(len(v) for v in by_task.values())
    return {"episodes": n, "successes": int(sum(sum(v) for v in by_task.values())),
            "success_rate": round(sum(sum(v) for v in by_task.values()) / max(n, 1), 3),
            "mean_decisions": round(float(np.mean([r["decisions"] for r in rows])), 1) if rows else None,
            "tasks": tasks, "rule_overrides": dict(overrides),
            "rule_override_share": round(sum(overrides.values()) / total, 3), "choice_share": {k: round(v / total, 3) for k, v in choices.most_common()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", help="training config (model settings, hidden state fields)")
    ap.add_argument("--adapter", default=None, help="LoRA folder, e.g. runs/<run>/best; omit for the base model")
    ap.add_argument("--temperatures", default=None,
                    help="default: <adapter>/eval/temperatures.json, or <output_dir>/eval/temperatures.json")
    ap.add_argument("--tag", default=None, help="output subfolder (default: lora or base)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--libero-root", default=str(ROOT.parent / "external" / "LIBERO"))
    ap.add_argument("--rule", default="", help=f"comma-separated control rules: {', '.join(RULES)} (default none)")
    ap.add_argument("--sample", action="store_true", help="sample the action from the model's probabilities")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", type=int, nargs="*", default=None, help="task ids (default: all)")
    ap.add_argument("--episodes", type=int, default=5, help="initial states per task (ids 0..n-1)")
    ap.add_argument("--max-decisions", type=int, default=40, help="decision budget (40 x 0.6 s = 24 s)")
    ap.add_argument("--magnitude", type=float, default=LIBERO_MOVE_MAGNITUDE)
    ap.add_argument("--steps-per-decision", type=int, default=steps_per_decision(CONTROL_HZ))
    ap.add_argument("--settle", type=int, default=10)
    ap.add_argument("--camera-size", type=int, default=256, help="model image (the S1 demos are 256 x 256)")
    ap.add_argument("--video-episodes", type=int, default=2, help="episodes per task saved as video and demo JSON")
    ap.add_argument("--video-size", type=int, default=512)
    ap.add_argument("--every", type=int, default=2, help="control steps per video frame")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--json-width", type=int, default=384)
    args = ap.parse_args()
    args.rules = [r for r in args.rule.split(",") if r]
    if set(args.rules) - set(RULES):
        ap.error(f"unknown rule(s) {sorted(set(args.rules) - set(RULES))}; choose from {RULES}")

    import yaml

    libero_setup(args.libero_root)
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    with open(args.config) as f:
        output_dir = Path(yaml.safe_load(f)["output_dir"])
    temps = args.temperatures or str((Path(args.adapter) if args.adapter else output_dir) / "eval" / "temperatures.json")
    tag = args.tag or "_".join(["lora" if args.adapter else "base", *args.rules] + (["sample"] if args.sample else [])
                               + ([f"d{args.max_decisions}"] if args.max_decisions != 40 else []))
    out = args.out / tag
    out.mkdir(parents=True, exist_ok=True)
    done_keys, rows = set(), []
    ep_file = out / "episodes.jsonl"
    if ep_file.exists():
        for line in ep_file.open():
            r = json.loads(line)
            rows.append(r)
            done_keys.add((r["task_id"], r["init_id"]))

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = args.tasks if args.tasks is not None else list(range(suite.n_tasks))
    decider = Decider(args.config, args.adapter, temps)
    print(f"model {decider.model_cfg['name']} adapter {args.adapter} T(choice)={decider.temperature:.3g}; "
          f"{args.suite} tasks {task_ids}, {args.episodes} episodes each, budget {args.max_decisions} decisions; "
          f"hidden state fields {sorted(decider.hidden)}; rules {args.rules or 'none'}"
          f"{f', sampling (seed {args.sample_seed})' if args.sample else ', argmax'}", flush=True)
    names = {}
    with ep_file.open("a") as log:
        for tid in task_ids:
            task = suite.get_task(tid)
            names[tid] = task.language
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            # LIBERO's own init-state files are trusted package data (numpy arrays pickled by torch).
            inits = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder,
                                            task.init_states_file), weights_only=False)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=args.camera_size,
                                     camera_widths=args.camera_size)
            env.seed(0)
            for i in range(min(args.episodes, len(inits))):
                if (tid, i) in done_keys:
                    continue
                t0 = time.time()
                video = i < args.video_episodes
                rng = np.random.default_rng([args.sample_seed, tid, i]) if args.sample else None
                row, frames, demo = run_episode(env, inits[i], task.language, decider, args, video, rng)
                row = {"suite": args.suite, "task_id": tid, "task": task.language, "init_id": i, "tag": tag, "rules": args.rules, "sample": args.sample,
                       "adapter": args.adapter, "wall_s": round(time.time() - t0, 1), **row}
                log.write(json.dumps(row) + "\n")
                log.flush()
                rows.append(row)
                name = f"task{tid:02d}_init{i:02d}"
                if video:
                    save_video(frames, out / "videos" / f"{name}.mp4", args.fps)
                    (out / "demo").mkdir(exist_ok=True)
                    with open(out / "demo" / f"{name}.json", "w") as f:
                        json.dump({"env": f"libero/{args.suite}/{task.language}", "model": tag, "seed": i,
                                   "rule": f"initial state {i}" + (f", control rules {'+'.join(args.rules)}" if args.rules else "")
                                   + (", sampled" if args.sample else ""), "episodes_in_file": None, "successes_in_file": None,
                                   "success": row["success"], "env_steps": row["env_steps"],
                                   "video": f"../videos/{name}.mp4", "decisions": demo}, f)
                share = collections.Counter(t["choice"] for t in row["trace"]).most_common(2)
                print(f"task {tid} init {i}: success={row['success']} decisions={row['decisions']} "
                      f"steps={row['env_steps']} top={share} ({row['wall_s']} s)", flush=True)
            env.close()
    for r in rows:
        names.setdefault(r["task_id"], r["task"])
    summary = summarize(rows, names)
    summary.update(tag=tag, adapter=args.adapter, rules=args.rules, sample=args.sample, suite=args.suite, max_decisions=args.max_decisions,
                   magnitude=args.magnitude, steps_per_decision=args.steps_per_decision)
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("episodes", "successes", "success_rate", "mean_decisions")}))
    for t, s in summary["tasks"].items():
        print(f"  task {t}: {s['successes']}/{s['episodes']}  {s['task']}")
    print("choices:", summary["choice_share"])


if __name__ == "__main__":
    main()
