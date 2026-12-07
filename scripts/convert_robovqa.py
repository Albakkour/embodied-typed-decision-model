"""Convert RoboVQA TFRecords into schema v2 decisions (S3), one record per clip.

Image: the LAST of the 16 frames of each clip (the moment the question is
asked), saved as JPEG. No video is needed.

  state   goal: the clip's long-horizon goal ("Current goal is: ..."), when known
  next_step_<k>        choice, planning family ("immediate next step?"), 4 options
  task_completed_<k>   noul, success family ("has <task> been completed?")
  action_possible_<k>  noul, affordance:discriminative ("is <action> possible right now?")

Dropped families (no useful data for a one-frame decision model):
  past_description, future_prediction   no text context and one frame: "what just
                                        happened?" cannot be answered
  immediate_planning_with_context20     the answer repeats the listed history
                                        (58 % text-only accuracy)
  remaining5_planning_with_context20    long, truncated multi-step answers
  affordance:generative                 several answers are valid at once

Distractors for next_step, from the same split: never an answer of the same
clip, never a near-duplicate of the answer (word Jaccard >= 0.6), one from
another clip with the same goal when possible, the rest of similar length and
drawn in proportion to how often each text is an answer (no option-text prior).

Splits: official train shards -> train, official val shards -> test.

Usage:
    .venv/bin/python -I <repo>/scripts/convert_robovqa.py data/s3_robovqa out/v2/s3/robovqa \
        [--img-dir out/s3/robovqa/img]
"""
import argparse
import collections
import glob
import io
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import dumps, gold, make_record, question  # noqa: E402

N_OPTIONS = 4
IMG_SIZE = 384
MAX_JACCARD = 0.6
MAX_ANSWER_CHARS = 120
QA_RE = re.compile(r"<task:([^>]+)>\s*(.*?)<PRED>(.*?)</PRED>", re.S)
TAG_RE = re.compile(r"</?[A-Z][^>]*>")
GOAL_RE = re.compile(r"current goal is:\s*(.*?)(?:\.\s*last 20 steps:|\s*\.?\s*Q:|\s*\.?\s*Immediate)", re.S | re.I)
KEPT = {"planning", "success", "affordance:discriminative"}

AGENT = "The image is the current view of an agent (a robot or a person, seen from its own camera)."
NEXT_STEP_INSTRUCTIONS = f"{AGENT} It is working toward the goal. Which step should it take next?"


def parse_texts(text):
    out = []
    for task, q, a in QA_RE.findall(text):
        a = TAG_RE.sub("", a).strip()
        if a.startswith("A:"):
            a = a[2:].strip()
        out.append((task, " ".join(q.split()), a))
    return out


def family(task):
    parts = task.split(":")
    return ":".join(parts[:2]) if parts[0] == "affordance" else parts[0]


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def jaccard(a, b):
    wa, wb = set(normalize(a).split()), set(normalize(b).split())
    return len(wa & wb) / max(len(wa | wb), 1)


def clip_goal(qas):
    for _, q, _ in qas:
        m = GOAL_RE.search(q)
        if m and m.group(1).strip():
            return m.group(1).strip().rstrip(".")
    return None


def subject(q):
    """The task or action a success / affordance prompt is about (text before 'Q:')."""
    ctx, _, _ = q.rpartition("Q:")
    return ctx.strip().rstrip(".")


def read_clips(shards):
    for shard in shards:
        for raw in tf.data.TFRecordDataset(shard).as_numpy_iterator():
            ex = tf.train.SequenceExample()
            ex.ParseFromString(raw)
            fl = ex.feature_lists.feature_list
            uid = ex.context.feature["unique_id"].bytes_list.value[0].decode()
            text = fl["texts"].feature[0].bytes_list.value[0].decode("utf-8")
            yield uid, fl["images"].feature[-1].bytes_list.value[0], parse_texts(text)


class DistractorPool:
    def __init__(self, rng):
        self.rng = rng
        self.all = collections.Counter()  # answer -> times it is an answer
        self.by_goal = collections.defaultdict(set)

    def add(self, goal, answer):
        self.all[answer] += 1
        if goal:
            self.by_goal[normalize(goal)].add(answer)

    def ok(self, cand, answer, clip_answers, chosen):
        if not normalize(cand) or normalize(cand) in clip_answers:
            return False
        return all(jaccard(cand, x) < MAX_JACCARD for x in [answer] + chosen)

    def sample(self, goal, answer, clip_answers):
        chosen = []
        same_goal = sorted(self.by_goal.get(normalize(goal or ""), ()))
        self.rng.shuffle(same_goal)
        for c in same_goal:
            if self.ok(c, answer, clip_answers, chosen):
                chosen.append(c)
                break
        n_words = len(answer.split())
        # Frequent answers are drawn as distractors in proportion to how often they are
        # answers (weighted order, Efraimidis-Spirakis), so option text has no prior.
        pool = sorted(self.all, key=lambda c: -self.rng.random() ** (1.0 / self.all[c]))
        similar = [c for c in pool if 0.5 * n_words <= len(c.split()) <= 2 * n_words + 1]
        for c in similar + pool:
            if len(chosen) == N_OPTIONS - 1:
                break
            if self.ok(c, answer, clip_answers, chosen):
                chosen.append(c)
        return chosen if len(chosen) == N_OPTIONS - 1 else None


def convert_split(shards, split, out_path, img_dir, rng, stats):
    clips = list(read_clips(shards))
    pool = DistractorPool(rng)
    for _, _, qas in clips:
        goal = clip_goal(qas)
        for task, _, a in qas:
            if family(task) == "planning" and len(a) < MAX_ANSWER_CHARS:
                pool.add(goal, a)

    with open(out_path, "w") as out:
        for uid, frame, qas in clips:
            goal = clip_goal(qas)
            clip_answers = {normalize(a) for _, _, a in qas}
            questions, golds, seen = {}, {}, set()
            for k, (task, q, a) in enumerate(qas):
                fam = family(task)
                if fam not in KEPT:
                    stats[f"dropped:{fam}"] += 1
                    continue
                dup = (fam, normalize(q), normalize(a))
                if dup in seen:
                    stats["duplicate_in_clip"] += 1
                    continue
                seen.add(dup)
                if fam == "planning":
                    if len(a) >= MAX_ANSWER_CHARS or not goal:
                        stats["planning_skipped"] += 1
                        continue
                    negs = pool.sample(goal, a, clip_answers)
                    if negs is None:
                        stats["planning_few_distractors"] += 1
                        continue
                    opts = negs + [a]
                    rng.shuffle(opts)
                    keys = [f"step_{i + 1}" for i in range(len(opts))]
                    questions[f"next_step_{k}"] = question("choice", NEXT_STEP_INSTRUCTIONS, dict(zip(keys, opts)))
                    golds[f"next_step_{k}"] = gold(keys[opts.index(a)])
                    continue
                ans = a.strip().lower()
                if ans not in ("yes", "no"):
                    stats["noul_bad_answer"] += 1
                    continue
                what = subject(q)
                if fam == "success":
                    name = f"task_completed_{k}"
                    text = f"{AGENT} Has it successfully completed the task '{what}'?"
                else:
                    name = f"action_possible_{k}"
                    text = f"{AGENT} Is the action '{what}' possible for it right now?"
                questions[name] = question("noul", text)
                golds[name] = gold(ans)
                stats[f"{split}:noul_{ans}"] += 1
            if not questions:
                continue
            path = os.path.join(img_dir, f"{uid}.jpg")
            if not os.path.exists(path):
                img = Image.open(io.BytesIO(frame)).convert("RGB")
                img.thumbnail((IMG_SIZE, IMG_SIZE))
                img.save(path, quality=90)
            state = {"goal": goal} if goal else {}
            rec = make_record("S3/robovqa", split, f"robovqa-{uid}", f"robovqa:img/{uid}.jpg", state,
                              questions, golds, meta={"episode": uid,
                                                      "tasks": sorted({t for t, _, _ in qas})})
            out.write(dumps(rec) + "\n")
            stats[f"{split}:records"] += 1
            for q in questions.values():
                stats[f"{split}:{q['type']}"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--img-dir", default=None)
    args = ap.parse_args()
    img_dir = args.img_dir or os.path.join(args.out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(0)
    stats = collections.Counter()
    for split, pattern in (("train", "train.tfrecord-*"), ("test", "val.tfrecord-*")):
        shards = sorted(glob.glob(os.path.join(args.src_dir, pattern)))
        stats[f"{split}:shards"] = len(shards)
        convert_split(shards, split, os.path.join(args.out_dir, f"decisions_{split}.jsonl"), img_dir, rng, stats)
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
