"""Convert RLDS robot trajectories (Open X-Embodiment format) into schema v2 decisions (S2).

Each episode is cut into windows of ~DECISION_SECONDS. A window is labelled
with the dominant end-effector displacement (move forward/backward/left/
right/up/down) or with the gripper change (open/close); windows without a
clear motion are skipped as decisions but still listed in the history.

One v2 record per kept window (src/data/decision_v2.py), built only through
the shared S1/S2 helpers in src/conversion/shared_contract.py:

  state      task, gripper (before the window), previous_actions (last 5 windows)
  next_action        choice over EVERY legal primitive (the no-op gripper action
                     is left out), each with a description
  should_<answer>    noul, "yes"
  should_<other>     noul, "no": a primitive that clearly did not happen, chosen so that
                     every primitive gets "yes" and "no" about equally often (NoulBalancer)
  progress           score, 5 time-based levels (step / episode length)

Supported sources:
  bridge  - BridgeData V2 (OXE, gs://gresearch/robotics/bridge/0.1.0), S2
  droid   - DROID (OXE, gs://gresearch/robotics/droid/1.0.0; sample: droid_100), S2
  rt1     - RT-1 / fractal (OXE, gs://gresearch/robotics/fractal20220817_data/0.1.0), S2
  libero  - LIBERO RLDS (openvla/modified_libero_rlds), demo-only S1 baseline. Its images are
            the simulator renders rotated by 180 degrees, but the raw renders are only upside
            down (OpenGL origin), so the RLDS images are left-right mirrored: the robot's left
            (+y) shows on the image left although the camera faces the robot. They are mirrored
            back (`mirror`), checked against the raw HDF5 renders of data/s1/libero_hdf5.

Usage (TensorFlow environment, from the data workspace):
    .venv/bin/python -I <repo>/scripts/convert_rlds_actions.py bridge data/s2/bridge out/v2/s2/bridge \
        [--img-dir out/s2/bridge/img] [--max-episodes N]
`--img-dir` reuses images written by an earlier run (only missing ones are saved).
`--exclude-audit <audit.json> [...]` drops the episodes manual audits marked as "wrong_label" or
"no_change" (e.g. out/audit/bridge_label_audit.json and
out/audit/bridge_instruction_audit/exclusions.json in the data workspace).
Episodes whose instruction is an annotator note instead of a task ("Video frames not showing.",
"NOT MOVING ANYTHING." while the robot does move) are always dropped (NON_TASK_INSTRUCTION).
"""
import argparse
import collections
import glob
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conversion.action_vocab import wrong_candidates  # noqa: E402
from src.conversion.shared_contract import (  # noqa: E402
    IMG_SIZE, MIN_AXIS_RATIO, MIN_DISPLACEMENT_M, PRIMITIVE_IDS, classify_motion, gold_for,
    legal_primitives, next_action_question, NoulBalancer, progress_level, progress_question,
    robot_record, robot_state_fields, should_question, should_question_name)
from src.data.decision_v2 import dumps  # noqa: E402

# horizon = recorded steps per decision (Bridge 5 Hz, DROID 15 Hz, LIBERO 20 Hz -> ~0.6 s; RT-1 3 Hz -> ~0.67 s)
SOURCES = {
    "bridge": dict(stream="S2", horizon=3),
    "droid": dict(stream="S2", horizon=9),
    "rt1": dict(stream="S2", horizon=2),
    "libero": dict(stream="S1", horizon=12, mirror=True),
}


def floats(feat, key, dim):
    v = np.array(feat[key].float_list.value, dtype=np.float32)
    return v.reshape(-1, dim)


def parse_episode(raw, source):
    """Return dict with images (encoded bytes), state, gripper closed flags (1 = closed), instruction."""
    failed = False
    ex = tf.train.Example()
    ex.ParseFromString(raw)
    f = ex.features.feature
    if source == "droid":
        images = list(f["steps/observation/exterior_image_1_left"].bytes_list.value)
        cart = floats(f, "steps/observation/cartesian_position", 6)  # xyz + euler, base frame
        grip = floats(f, "steps/observation/gripper_position", 1)  # 0 open .. 1 closed
        state = np.concatenate([cart, grip], axis=1)
        closed = (floats(f, "steps/action_dict/gripper_position", 1)[:, 0] > 0.5).astype(int)
        instr = next((x for k in ("", "_2", "_3")
                      for x in f[f"steps/language_instruction{k}"].bytes_list.value[:1] if x.strip()), b"")
        assert len(images) == len(state), "image/state length mismatch"
        failed = b"/failure/" in f["episode_metadata/file_path"].bytes_list.value[0]
    elif source == "rt1":
        images = list(f["steps/observation/image"].bytes_list.value)
        state = floats(f, "steps/observation/base_pose_tool_reached", 7)  # xyz + quaternion
        # Measured closedness; `gripper_closedness_commanded` drops to 0 while closing.
        closed = (floats(f, "steps/observation/gripper_closed", 1)[:, 0] > 0.5).astype(int)
        instr = f["steps/observation/natural_language_instruction"].bytes_list.value[0]
    elif source == "bridge":
        images = list(f["steps/observation/image"].bytes_list.value)
        state = floats(f, "steps/observation/state", 7)
        closed = 1 - np.array(f["steps/action/open_gripper"].int64_list.value)
        instr = f["steps/observation/natural_language_instruction"].bytes_list.value[0]
    else:  # libero
        images = list(f["steps/observation/image"].bytes_list.value)
        state = floats(f, "steps/observation/state", 8)
        action = floats(f, "steps/action", 7)
        closed = (action[:, -1] > 0).astype(int)  # +1 close, -1 open
        instr = f["steps/language_instruction"].bytes_list.value[0]
    return dict(images=images, xyz=state[:, :3], state=state, closed=closed,
                instruction=clean_instruction(instr), failed=failed)


def window_labels(ep, horizon):
    """[(t, primitive or None, projections, gripper_closed_before)] for every window."""
    out = []
    for t in range(0, len(ep["images"]) - horizon, horizon):
        delta = ep["xyz"][t + horizon] - ep["xyz"][t]
        prev_closed = bool(ep["closed"][max(t - 1, 0)])
        prim, proj = classify_motion(delta, MIN_DISPLACEMENT_M, MIN_AXIS_RATIO)
        if bool(ep["closed"][t + horizon - 1]) != prev_closed:
            prim = "close" if ep["closed"][t + horizon - 1] else "open"
        out.append((t, prim, proj, prev_closed))
    return out


# Annotator notes found in place of a task (Bridge, 2026-12-09 audit: the robot still moves).
NON_TASK_INSTRUCTION = re.compile(
    r"not showing|aren't working|no images|not mov|do not move|not moment", re.IGNORECASE)


def clean_instruction(raw):
    """Decode an instruction; repairs UTF-8 text that was read as Mac Roman ("counter‚Äôs")."""
    text = raw.decode("utf-8").strip()
    if "‚Ä" in text:
        try:
            text = text.encode("mac_roman").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return " ".join(text.split())


def load_audit_exclusions(path):
    """Episode ids an audit marked with one of its `exclude_verdicts` (inside and outside the sample)."""
    audit = json.load(open(path))
    bad = set(audit.get("exclude_verdicts", ["wrong_label", "no_change"]))
    rows = audit.get("episodes", []) + audit.get("outside_sample", [])
    return {r["episode"] for r in rows if r.get("verdict") in bad}


def save_image(data, path, mirror=False):
    if os.path.exists(path):
        return
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if mirror:
        img = ImageOps.mirror(img)
    img.thumbnail((IMG_SIZE, IMG_SIZE))
    img.save(path, quality=90)


def episode_split(file_split, ep_id):
    if file_split:
        return file_split
    return "test" if int(hashlib.md5(ep_id.encode()).hexdigest(), 16) % 10 == 0 else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=sorted(SOURCES))
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--img-dir", default=None, help="image folder (default <out_dir>/img)")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--exclude-audit", nargs="+", default=[], help="audit JSONs with episodes to drop")
    args = ap.parse_args()
    excluded = set().union(*(load_audit_exclusions(p) for p in args.exclude_audit))

    cfg = SOURCES[args.source]
    H = cfg["horizon"]
    img_dir = args.img_dir or os.path.join(args.out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    pick_no = NoulBalancer(rng)
    stats, answers = collections.Counter(), collections.Counter()
    out = {s: open(os.path.join(args.out_dir, f"decisions_{s}.jsonl"), "w") for s in ("train", "test")}

    n_ep = 0
    for shard in sorted(glob.glob(os.path.join(args.src_dir, "*.tfrecord-*"))):
        name = os.path.basename(shard)
        file_split = "test" if "-test." in name else ("train" if args.source == "bridge" else None)
        try:
            records = list(tf.data.TFRecordDataset(shard).as_numpy_iterator())
        except tf.errors.DataLossError:
            print(f"skipping truncated shard {name}")
            stats["truncated_shards"] += 1
            continue
        for i, raw in enumerate(records):
            ep = parse_episode(raw, args.source)
            ep_id = f"{name.split('.tfrecord')[0]}-{name.split('-')[-3]}-{i}"
            stats["episodes"] += 1
            if ep["failed"]:
                stats["episodes_failed"] += 1
                continue
            if not ep["instruction"]:
                stats["episodes_no_instruction"] += 1
                continue
            if ep_id in excluded:
                stats["episodes_excluded_by_audit"] += 1
                continue
            if NON_TASK_INSTRUCTION.search(ep["instruction"]):
                stats["episodes_non_task_instruction"] += 1
                continue
            split = episode_split(file_split, ep_id)
            windows = window_labels(ep, H)
            T = len(ep["images"])
            for k, (t, answer, proj, prev_closed) in enumerate(windows):
                stats["windows"] += 1
                if answer is None:
                    stats["windows_ambiguous"] += 1
                    continue
                img_name = f"{ep_id}_t{t:03d}.jpg"
                closedness = 1.0 if prev_closed else 0.0
                fields = robot_state_fields(ep["instruction"], closedness, [w[1] for w in windows[:k]])
                questions = {"next_action": next_action_question(legal_primitives(prev_closed)),
                             should_question_name(answer): should_question(answer),
                             "progress": progress_question()}
                golds = {"next_action": gold_for(PRIMITIVE_IDS[answer]),
                         should_question_name(answer): gold_for("yes"),
                         "progress": gold_for(progress_level(t, T))}
                wrong = wrong_candidates(answer, proj, prev_closed)
                if wrong:
                    other = pick_no(answer, wrong)
                    questions[should_question_name(other)] = should_question(other)
                    golds[should_question_name(other)] = gold_for("no")
                else:
                    stats["windows_no_negative_noul"] += 1
                rec = robot_record(
                    source=f"{cfg['stream']}/{args.source}", split=split, rec_id=f"{ep_id}-t{t}",
                    image=f"{args.source}:img/{img_name}",
                    state_vector=[round(float(x), 4) for x in ep["state"][t]],
                    fields=fields, questions=questions, golds=golds,
                    meta={"episode": ep_id, "step": t, "episode_length": T, "window_steps": H})
                save_image(ep["images"][t], os.path.join(img_dir, img_name), cfg.get("mirror", False))
                out[split].write(dumps(rec) + "\n")
                stats[f"records_{split}"] += 1
                stats[f"questions_{split}"] += len(questions)
                answers[answer] += 1
            n_ep += 1
            if args.max_episodes and n_ep >= args.max_episodes:
                break
        if args.max_episodes and n_ep >= args.max_episodes:
            break

    for f in out.values():
        f.close()
    report = {"source": args.source, "config": cfg, "stats": dict(stats), "answers": dict(answers)}
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
