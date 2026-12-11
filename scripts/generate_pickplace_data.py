"""Training questions for the pick-and-place servo protocol, labelled from the simulator state (S1/pickplace).

Scenes come from integrations/pickplace/arm_env.py with seeds far from the evaluation seeds 1..20
(default: train 1000-1999, test 2000-2099). Each scene is played with the servo protocol by a noisy oracle:
it answers from the true positions but flips each answer with probability --flip, so the gripper visits
varied places around the target instead of one clean bisection path. At every servo step one v2 record is
written with the images the protocol shows (top camera, plus the 2.5x zoom once the steps are small) and its
two questions, worded exactly as the protocol asks them:

    lr   choice {left, right}: is <what> to the left or to the right of <ref>, in the top camera view?
    ud   choice {above, below}: is <what> above or below <ref>?

Phase 1: <what> = the target cube, <ref> = the black dot under the gripper. Phase 2 (holding the cube at
carry height): <what> = the yellow tray, <ref> = the cube held by the gripper. A question whose true offset
along its axis is under --min-offset metres is left out (no defined answer). The labels are the true sides,
never the flipped answers that drove the gripper. The direct (8-action) protocol is not trained on, so it
stays a transfer test.

Output (<out>): decisions_train.jsonl, decisions_test.jsonl, img/ (PNG, as rendered), stats.json.
Usage:
    MUJOCO_GL=egl .venv-train/bin/python -I scripts/generate_pickplace_data.py --out out/v2/s1/pickplace
"""
import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integrations" / "pickplace"))
import arm_env  # noqa: E402
from src.data.decision_v2 import dumps, gold, make_record, question  # noqa: E402

SOURCE = "S1/pickplace"
EVAL_SEEDS = set(range(1, 21))


class Recorder:
    """`ask` for arm_env.servo: answers like a noisy oracle and records the protocol's images and questions."""

    def __init__(self, out_dir, split, seed, flip, min_offset, rng, stats):
        self.out_dir, self.split, self.seed = out_dir, split, seed
        self.flip, self.min_offset, self.rng, self.stats = flip, min_offset, rng, stats
        self.pending = None  # the lr question of the current step, written with its ud partner
        self.step = 0
        self.records = []

    def __call__(self, images, q, options, env=None):
        if "black dot" in q:
            what, ref, phase = env.cube_pos(env.target), env.g, 1
        else:
            what, ref, phase = np.array([*env.tray, 0.0]), env.cube_pos(env.held) if env.held else env.g, 2
        if options[0] == "left":
            offset = what[0] - ref[0]
            label = "left" if offset < 0 else "right"
        else:
            offset = what[1] - ref[1]
            label = "above" if offset > 0 else "below"
        truth_first = label == options[0]
        answer_first = truth_first if self.rng.random() >= self.flip else not truth_first
        entry = (q, options, label, abs(offset) >= self.min_offset)
        if phase == 2 and env.held is None:  # missed grasp: "the cube held by the gripper" does not exist
            entry = entry[:3] + (False,)
        if options[0] == "left":
            self.pending = (images, phase, entry)
        else:
            self._write(self.pending, entry)
            self.pending = None
        return ([1.0, 0.0] if answer_first else [0.0, 1.0]), 0.0

    def _write(self, pending, ud):
        images, phase, lr = pending
        qs, golds = {}, {}
        for name, (q, options, label, keep) in (("lr", lr), ("ud", ud)):
            if keep:
                qs[name] = question("choice", q, {o: o for o in options})
                golds[name] = gold(label)
                self.stats[f"label_{label}"] += 1
            else:
                self.stats["skipped_ambiguous"] += 1
        if not qs:
            return
        rec_id = f"pp{self.seed:05d}_{self.step:03d}"
        self.step += 1
        refs, text, positions = [], "", []
        for k, (title, im) in enumerate(images):
            rel = f"img/{rec_id}_{k}.png"
            im.save(self.out_dir / rel)
            refs.append(f"pickplace:{rel}")
            text += title + " "
            positions.append(len(text))
            text += "\n"
        for name in qs:  # the titles go before the question, with each image right after its title
            qs[name]["instructions"] = text + qs[name]["instructions"]
        rec = make_record(source=SOURCE, split=self.split, rec_id=rec_id, image=refs, state={}, questions=qs,
                          golds=golds, meta={"episode": self.seed, "step": self.step, "phase": phase,
                                             "zoom": len(images) > 1},
                          image_positions=positions)
        self.records.append(rec)
        self.stats[f"records_phase{phase}"] += 1
        self.stats["records_zoom" if len(images) > 1 else "records_top_only"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out/v2/s1/pickplace")
    ap.add_argument("--train-seeds", type=int, nargs=2, default=[1000, 2000], help="half-open range")
    ap.add_argument("--test-seeds", type=int, nargs=2, default=[2000, 2100], help="half-open range")
    ap.add_argument("--flip", type=float, default=0.2, help="probability that the driving oracle answers wrong")
    ap.add_argument("--min-offset", type=float, default=0.004, help="metres; smaller offsets are not asked")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    for split, (lo, hi) in (("train", args.train_seeds), ("test", args.test_seeds)):
        seeds = range(lo, hi)
        if EVAL_SEEDS & set(seeds):
            sys.exit(f"{split} seeds overlap the evaluation seeds 1..20")
        with open(out / f"decisions_{split}.jsonl", "w") as f:
            for seed in seeds:
                rec = Recorder(out, split, seed, args.flip, args.min_offset, random.Random(seed), stats)
                arm_env.episode_servo(seed, rec)
                for r in rec.records:
                    f.write(dumps(r) + "\n")
                stats[f"scenes_{split}"] += 1
                stats[f"records_{split}"] += len(rec.records)
                stats[f"questions_{split}"] += sum(len(r["questions"]) for r in rec.records)
                if seed % 100 == 0:
                    print(split, seed, dict(stats), flush=True)
    meta = {"source": SOURCE, "config": vars(args), "eval_seeds_excluded": [1, 20], "stats": dict(stats)}
    (out / "stats.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
