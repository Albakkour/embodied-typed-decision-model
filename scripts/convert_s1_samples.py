"""Convert S1 LIBERO candidate-selection samples into schema v2 decisions (shared with S2).

Input: the `dataset.jsonl` written by `scripts/generate_libero_dataset.py`
(one `DecisionSample` per line, see `src/data/schema.py`). Used fields:

  task.suite / task_id / instruction / initial_state_id
  input.image_path, input.robot_state, input.candidate_actions
  label.target_choice / training_eligible / scores / method
  teacher_outcomes[*].candidate_id / eef_position_before / eef_position_after
  metadata.preview_duration_seconds

Output (in <out_dir>): one schema v2 record per kept sample
(src/data/decision_v2.py), built with the same helpers as the S2 converter
(src/conversion/shared_contract.py), so wording and option ids are identical:

  decisions_<split>.jsonl
    state            task, gripper, previous_actions ("none" at step 0, else
                     "not recorded" unless the sample carries `history`)
    next_action      choice: the teacher's target + EVERY candidate verified as
                     wrong in simulation (candidates that are neither are left out)
    should_<target>  noul "yes"; should_<wrong> noul "no"
    score_<cand>     only with --score-scale-mm: one score per candidate, 4 levels
                     (moves away / no clear change / slightly closer / much closer)
  img/               observation images, upright, longest side <= 384 px
  stats.json         counts, label distribution, measured displacements

A candidate counts as wrong when its teacher score is at least --wrong-margin
below the target's score, or when it is a move that the simulation blocked
(the gripper did not move along the commanded direction).

Usage (from the repository root):
    python scripts/convert_s1_samples.py data/processed/libero_s1_pilot/dataset.jsonl \
        data/processed/libero_s1_shared [--flip vertical] [--wrong-margin 5]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conversion.action_vocab import MOVE  # noqa: E402
from src.conversion.shared_contract import (  # noqa: E402
    GRIPPER_CLOSED_THRESHOLD, IMG_SIZE, MIN_AXIS_RATIO, PRIMITIVE_IDS, S1_ACTION_IDS,
    candidate_score_level, candidate_score_name, candidate_score_question, displacement,
    flatten_raw_state, gold_for, next_action_question, NoulBalancer, robot_record,
    robot_state_fields, scene_split, should_question, should_question_name, state_from_robosuite)
from src.data.decision_v2 import dumps  # noqa: E402

# A move is "blocked" when it advanced less than this along its own direction.
BLOCKED_MIN_M = 0.005
# Simulator-only fields that must not reach the model as state (privileged).
PRIVILEGED_STATE_KEYS = ("object-state",)


def iter_samples(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def resolve_image(image_path, dataset_dir):
    """The generator stores the path relative to its working directory."""
    p = Path(image_path)
    for cand in (p, Path.cwd() / p, dataset_dir / p, dataset_dir / "images" / p.name):
        if cand.exists():
            return cand
    return None


def no_op(primitive, gripper_closed):
    """Gripper actions that would not change anything; never offered as options."""
    return (primitive == "open" and not gripper_closed) or (primitive == "close" and gripper_closed)


def is_blocked(primitive, delta):
    """True when a move candidate did not clearly move along its commanded direction."""
    if primitive not in MOVE:
        return False
    along = float(delta @ MOVE[primitive])
    others = np.abs(delta - along * MOVE[primitive])
    return along < BLOCKED_MIN_M or along < MIN_AXIS_RATIO * float(others.max())


def save_image(src, dst, flip):
    img = Image.open(src).convert("RGB")
    if flip == "vertical":
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    elif flip == "rotate180":
        img = img.rotate(180)
    img.thumbnail((IMG_SIZE, IMG_SIZE))
    img.save(dst, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", help="dataset.jsonl from generate_libero_dataset.py")
    ap.add_argument("out_dir")
    ap.add_argument("--image-prefix", default="libero")
    ap.add_argument("--flip", choices=("none", "vertical", "rotate180"), default="vertical",
                    help="physics_preview.save_image() stores raw OpenGL frames, which are "
                         "upside down; use 'none' once the generator flips them itself. 'vertical' "
                         "gives the true camera view; 'rotate180' (the openvla LIBERO RLDS "
                         "convention) gives a left-right mirrored one")
    ap.add_argument("--wrong-margin", type=float, default=5.0,
                    help="teacher-score gap (mm-based units) below the target that makes a candidate wrong")
    ap.add_argument("--score-scale-mm", type=float, default=None,
                    help="emit one Score question per candidate; a teacher score at or above this "
                         "value counts as 'much closer'")
    ap.add_argument("--allow-missing-images", action="store_true",
                    help="keep samples whose image file is missing (for format tests)")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset).resolve().parent
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pick_no = NoulBalancer(rng)
    stats, answers, targets_raw = collections.Counter(), collections.Counter(), collections.Counter()
    moved = collections.defaultdict(list)  # primitive -> displacement along its direction (m)
    preview_s = set()
    out = {}

    def write(split, rec):
        if split not in out:
            out[split] = open(out_dir / f"decisions_{split}.jsonl", "w", encoding="utf-8")
        out[split].write(dumps(rec) + "\n")
        stats[f"records_{split}"] += 1
        stats[f"questions_{split}"] += len(rec["questions"])

    for sample in iter_samples(args.dataset):
        stats["samples"] += 1
        label, inp, task = sample["label"], sample["input"], sample["task"]
        preview_s.add(sample.get("metadata", {}).get("preview_duration_seconds"))
        targets_raw[str(label.get("target_choice"))] += 1

        # Displacements of every move candidate, for calibrating the S2 window.
        before = inp["robot_state"]["robot0_eef_pos"]
        deltas = {}
        for o in sample.get("teacher_outcomes", []):
            prim = S1_ACTION_IDS.get(o["candidate_id"])
            if prim:
                deltas[prim] = displacement(o.get("eef_position_before", before), o["eef_position_after"])
                if prim in MOVE:
                    moved[prim].append(float(deltas[prim] @ MOVE[prim]))

        if not label.get("training_eligible") or label.get("target_choice") is None:
            stats["skipped_not_eligible"] += 1
            continue
        if label["target_choice"] not in S1_ACTION_IDS:
            stats["skipped_unknown_action_id"] += 1
            continue
        answer = S1_ACTION_IDS[label["target_choice"]]
        if answer is None:  # hold_position is not in the shared vocabulary
            stats["skipped_answer_not_in_vocab"] += 1
            continue

        state = state_from_robosuite(inp["robot_state"])
        closedness = state[-1]
        gripper_closed = closedness >= GRIPPER_CLOSED_THRESHOLD
        if no_op(answer, gripper_closed):
            stats["skipped_answer_is_no_op"] += 1
            continue
        if answer in deltas and is_blocked(answer, deltas[answer]):
            stats["skipped_target_blocked"] += 1
            continue

        scores = label.get("scores") or {}
        target_score = scores.get(label["target_choice"])
        offered = [S1_ACTION_IDS[c["action_id"]] for c in inp["candidate_actions"]
                   if S1_ACTION_IDS.get(c["action_id"])]
        id_of = {S1_ACTION_IDS[c["action_id"]]: c["action_id"] for c in inp["candidate_actions"]
                 if S1_ACTION_IDS.get(c["action_id"])}
        wrong = []
        for prim in offered:
            if prim == answer or no_op(prim, gripper_closed):
                continue
            sc = scores.get(id_of[prim])
            low = target_score is not None and sc is not None and sc <= target_score - args.wrong_margin
            if low or (prim in deltas and is_blocked(prim, deltas[prim])):
                wrong.append(prim)
        if not wrong:
            stats["skipped_no_verified_wrong"] += 1
            continue

        src_img = resolve_image(inp["image_path"], dataset_dir)
        img_name = f"{sample['sample_id']}.jpg"
        if src_img is not None:
            save_image(src_img, img_dir / img_name, args.flip)
        elif args.allow_missing_images:
            stats["images_missing_kept"] += 1
        else:
            stats["skipped_missing_image"] += 1
            continue

        scene = (f"{task['suite']}/task{int(task['task_id']):02d}"
                 f"/init{int(task.get('initial_state_id', 0)):03d}")
        split = scene_split(scene)
        raw_state = {k: v for k, v in inp["robot_state"].items() if k not in PRIVILEGED_STATE_KEYS}
        raw, raw_keys = flatten_raw_state(raw_state)
        step = sample.get("step", 0)
        history = sample.get("history")
        if history is not None:
            history = [S1_ACTION_IDS.get(h) for h in history]
        elif step == 0:
            history = []
        fields = robot_state_fields(task["instruction"], closedness, history)
        questions = {"next_action": next_action_question([answer] + wrong),
                     should_question_name(answer): should_question(answer)}
        golds = {"next_action": gold_for(PRIMITIVE_IDS[answer]),
                 should_question_name(answer): gold_for("yes")}
        other = pick_no(answer, wrong)
        questions[should_question_name(other)] = should_question(other)
        golds[should_question_name(other)] = gold_for("no")
        if args.score_scale_mm:
            for prim in offered:
                sc = scores.get(id_of[prim])
                if sc is None or no_op(prim, gripper_closed):
                    continue
                questions[candidate_score_name(prim)] = candidate_score_question(prim)
                golds[candidate_score_name(prim)] = gold_for(
                    candidate_score_level(sc, args.wrong_margin, args.score_scale_mm))
        meta = dict(episode=scene, step=step, state_raw=raw, state_keys=raw_keys,
                    label_method=label.get("method"), score_margin=label.get("score_margin"),
                    teacher_scores={PRIMITIVE_IDS[p]: scores.get(id_of[p]) for p in offered})
        write(split, robot_record(
            source=f"S1/{task['suite']}", split=split, rec_id=sample["sample_id"],
            image=f"{args.image_prefix}:img/{img_name}", state_vector=state,
            fields=fields, questions=questions, golds=golds, meta=meta))
        answers[answer] += 1

    for f in out.values():
        f.close()
    report = {
        "stats": dict(stats),
        "teacher_targets_raw": dict(targets_raw),
        "answers_kept": dict(answers),
        "preview_duration_seconds": sorted(p for p in preview_s if p is not None),
        "move_displacement_along_direction_m": {
            p: {"n": len(v), "median": round(float(np.median(v)), 4), "min": round(min(v), 4)}
            for p, v in moved.items()},
        "config": {"wrong_margin": args.wrong_margin, "blocked_min_m": BLOCKED_MIN_M,
                   "flip": args.flip, "score_scale_mm": args.score_scale_mm},
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
