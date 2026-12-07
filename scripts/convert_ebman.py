"""Convert EB-Manipulation trajectories (EmbodiedBench) into schema v2 decisions (S3).

Objects are numbered in the image ("object 1", ...) and their start positions
are given in the episode prompt. An action targets an object when its XY
position is within TOL of that object's position (unique match).

One record per NEW target in successful episodes (approach and descend on the
same object count once). The image is the scene BEFORE the action.

  state   instruction, objects (number + start coordinates), coordinates note,
          gripper (before the action), previous_actions (last 5 executed actions)
  next_target            choice over all objects of the scene (2..10)
  should_move_to_<obj>   noul: "yes" for the target, "no" for a random other object

Failed episodes are not used: `action_success` only says that the action was
executable, not that it was the right one. Never used: the model-written
`visual_description`, `reasoning_and_reflection` and `language_plan`.

Splits: by task (eval_set + episode_id), ~10 % test.

Usage:
    .venv/bin/python -I <repo>/scripts/convert_ebman.py data/eb_man_traj/eb-man_dataset_multi_step.json out/v2/s3/ebman
"""
import ast
import collections
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import dumps, gold, make_record, question  # noqa: E402

TOL = 3
MAX_OPTIONS = 10
HISTORY = 5
OBJECTS_RE = re.compile(r"Input: (\{.*?\})\s*\n")
# Only the first image of each plan (step_<k>_input.png) shows the object numbers and the
# coordinate frame; later images do not, so the note does not promise numbers in the image.
COORDINATES_NOTE = "x, y and z are discrete positions from 0 to 100 over the table workspace."
NEXT_TARGET_INSTRUCTIONS = ("A robot arm with a gripper is carrying out the instruction on the objects "
                            "shown in the image. Which object should the gripper move to next?")


def task_split(eval_set, episode_id):
    h = int(hashlib.md5(f"{eval_set}/{episode_id}".encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "train"


def target_object(action, objects):
    near = [k for k, (x, y, _) in objects.items() if abs(x - action[0]) <= TOL and abs(y - action[1]) <= TOL]
    return near[0] if len(near) == 1 else None


def key(obj):
    return obj.replace(" ", "_")


def action_text(action):
    grip = "open" if action[6] else "closed"
    return f"move the gripper to ({action[0]}, {action[1]}, {action[2]}) with the gripper {grip}"


def history_text(done):
    recent = done[-HISTORY:]
    return "\n".join(f"{i}. {a}" for i, a in enumerate(recent, 1)) if recent else "none"


def main(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(0)
    stats = collections.Counter()
    out = {s: open(os.path.join(out_dir, f"decisions_{s}.jsonl"), "w") for s in ("train", "test")}
    for ep in json.load(open(src)):
        stats["episodes"] += 1
        if float(ep["success"]) != 1.0:
            stats["episodes_failed_skipped"] += 1
            continue
        m = OBJECTS_RE.search(ep["input"])
        if not m:
            stats["episodes_no_objects"] += 1
            continue
        objects = ast.literal_eval(m.group(1))
        if not 2 <= len(objects) <= MAX_OPTIONS:
            stats["episodes_bad_object_count"] += 1
            continue
        objects_text = "; ".join(f"{k} at ({x}, {y}, {z})" for k, (x, y, z) in objects.items())
        model = ep["model_name"].split("_")[0]
        split = task_split(ep["eval_set"], ep["episode_id"])
        ep_key = f"{model}-{ep['eval_set']}-{ep['episode_id']}"
        gripper_open, last_target, n, done = True, None, 0, []
        for t in ep["trajectory"]:
            plan = t.get("executable_plan") or []
            plan = [plan] if isinstance(plan, dict) else plan
            image = t.get("input_image_path")
            for a in plan:
                try:
                    action = ast.literal_eval(a["action"]) if isinstance(a["action"], str) else a["action"]
                except (ValueError, SyntaxError):
                    stats["actions_unparsable"] += 1
                    continue
                target = target_object(action, objects)
                if target is not None and target != last_target and image:
                    state = {"instruction": ep["instruction"].strip(),
                             "objects": objects_text,
                             "coordinates": COORDINATES_NOTE,
                             "gripper": "open" if gripper_open else "closed",
                             "previous_actions": history_text(done)}
                    other = rng.choice([o for o in objects if o != target])
                    questions = {"next_target": question("choice", NEXT_TARGET_INSTRUCTIONS,
                                                         {key(o): o for o in objects})}
                    golds = {"next_target": gold(key(target))}
                    for obj, label in ((target, "yes"), (other, "no")):
                        name = f"should_move_to_{key(obj)}"
                        questions[name] = question(
                            "noul", f"Should the gripper move to {obj} next to carry out the instruction?")
                        golds[name] = gold(label)
                    rec = make_record(
                        "S3/eb-man", split, f"ebman-{ep_key}-a{n}", f"ebman:{image}", state, questions, golds,
                        meta={"eval_set": ep["eval_set"], "model": model, "episode": ep["episode_id"],
                              "step": a.get("step_id")})
                    out[split].write(dumps(rec) + "\n")
                    stats[f"records_{split}"] += 1
                    n += 1
                if target is not None:
                    last_target = target
                if len(action) > 6:
                    gripper_open = bool(action[6])
                    done.append(action_text(action))
                image = a.get("img_path") or image
    for f in out.values():
        f.close()
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(dict(stats), f, indent=1)
    print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
