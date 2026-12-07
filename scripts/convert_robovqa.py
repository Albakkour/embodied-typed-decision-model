"""Convert RoboVQA TFRecords into schema v2 decisions (S3), one record per clip.

Image: the LAST of the 16 frames of each clip (the moment the question is
asked), saved as JPEG. No video is needed.

  state   empty for every record. The clip's long-horizon goal ("Current goal is: ...") is
          only known for some clips, and those clips ask different noul questions (about the
          next step) than clips without a goal (about the clip's own task or a random action),
          so a goal field in the state gave the noul answer away (99 % / 94 % text-only on
          action_possible / task_completed). The goal is written into the next_step
          instructions instead, and kept in meta.goal.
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

Splits: official val shards -> test (meta.test_set = "official_val", decisions_test.jsonl).
The official val is small (9 shards), so --holdout-goals P moves the train clips of about P %
of the GOALS to a second test file (meta.test_set = "heldout_goals",
decisions_test_heldout.jsonl): no held-out goal appears in train, and each side draws its
distractors only from its own clips. Paraphrased goals (>= 80 % shared content words) are grouped
and held out together. Clips without a known goal stay in train. Scenes can still
repeat across goals (RoboVQA has no scene id), so this split is not scene-disjoint.
Held-out clips all have a goal, and goal clips ask noul questions about the goal's next step, so
their labels are skewed (action_possible 99 % yes, task_completed 12 % yes). The held-out noul
questions are therefore subsampled to 50/50 yes/no per family (balance_noul); records left
without questions are dropped.

Usage:
    .venv/bin/python -I <repo>/scripts/convert_robovqa.py data/s3_robovqa out/v2/s3/robovqa \
        [--img-dir out/s3/robovqa/img] [--holdout-goals 15]
"""
import argparse
import collections
import glob
import hashlib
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
NEXT_STEP_INSTRUCTIONS = AGENT + " It is working toward the goal '{goal}'. Which step should it take next?"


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


STOPWORDS = {"please", "the", "a", "an", "can", "you", "to", "of", "and", "then", "on", "in", "into", "from"}
GOAL_JACCARD = 0.8


def goal_words(goal):
    return frozenset(w for w in normalize(goal).split() if w not in STOPWORDS)


def goal_groups(goals):
    """normalized goal -> group id; goals sharing >= GOAL_JACCARD of their content words are one group
    (paraphrases such as "remove the cans from the rack" / "remove cans from the rack")."""
    goals = sorted({normalize(g) for g in goals})
    parent = {g: g for g in goals}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    words = {g: goal_words(g) for g in goals}
    for i, a in enumerate(goals):
        for b in goals[i + 1:]:
            wa, wb = words[a], words[b]
            if wa and wb and len(wa & wb) / len(wa | wb) >= GOAL_JACCARD:
                parent[find(a)] = find(b)
    return {g: find(g) for g in goals}


def group_bucket(group):
    return int(hashlib.md5(group.encode()).hexdigest(), 16) % 100


def convert_clips(clips, split, test_set, out_path, img_dir, rng, stats):
    tag = test_set or split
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
                    stats[f"{tag}:dropped:{fam}"] += 1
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
                    questions[f"next_step_{k}"] = question("choice", NEXT_STEP_INSTRUCTIONS.format(goal=goal),
                                                           dict(zip(keys, opts)))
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
                stats[f"{tag}:noul_{ans}"] += 1
            if not questions:
                continue
            path = os.path.join(img_dir, f"{uid}.jpg")
            if not os.path.exists(path):
                img = Image.open(io.BytesIO(frame)).convert("RGB")
                img.thumbnail((IMG_SIZE, IMG_SIZE))
                img.save(path, quality=90)
            state = {}  # see the module docstring: the goal lives in the next_step instructions
            meta = {"episode": uid, "goal": goal, "tasks": sorted({t for t, _, _ in qas})}
            if test_set:
                meta["test_set"] = test_set
            rec = make_record("S3/robovqa", split, f"robovqa-{uid}", f"robovqa:img/{uid}.jpg", state,
                              questions, golds, meta=meta)
            out.write(dumps(rec) + "\n")
            stats[f"{tag}:records"] += 1
            for q in questions.values():
                stats[f"{tag}:{q['type']}"] += 1


def balance_noul(path, rng, stats, tag):
    """Subsample the noul questions of a decisions file to 50/50 yes/no per family, in place."""
    recs = [json.loads(line) for line in open(path)]
    by = collections.defaultdict(lambda: {"yes": [], "no": []})
    for i, r in enumerate(recs):
        for name, q in r["questions"].items():
            if q["type"] == "noul":
                by[name.rsplit("_", 1)[0]][r["gold"][name]["label"]].append((i, name))
    drop = set()
    for fam, lab in sorted(by.items()):
        n = min(len(lab["yes"]), len(lab["no"]))
        for label in ("yes", "no"):
            extra = len(lab[label]) - n
            drop.update(rng.sample(lab[label], extra))
            stats[f"{tag}:balance_dropped:{fam}_{label}"] = extra
    kept = []
    for i, r in enumerate(recs):
        for name in [n for n in r["questions"] if (i, n) in drop]:
            del r["questions"][name], r["gold"][name]
        if r["questions"]:
            kept.append(r)
    with open(path, "w") as f:
        for r in kept:
            f.write(dumps(r) + "\n")
    for key in [k for k in stats if k.startswith(f"{tag}:noul") or k in (f"{tag}:records", f"{tag}:choice")]:
        del stats[key]
    stats[f"{tag}:records"] = len(kept)
    for r in kept:
        for name, q in r["questions"].items():
            stats[f"{tag}:{q['type']}"] += 1
            if q["type"] == "noul":
                stats[f"{tag}:noul_{r['gold'][name]['label']}"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--holdout-goals", type=float, default=0.0,
                    help="percent of train goals moved to decisions_test_heldout.jsonl")
    args = ap.parse_args()
    img_dir = args.img_dir or os.path.join(args.out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(0)
    stats = collections.Counter()
    train_shards = sorted(glob.glob(os.path.join(args.src_dir, "train.tfrecord-*")))
    val_shards = sorted(glob.glob(os.path.join(args.src_dir, "val.tfrecord-*")))
    stats["train:shards"], stats["official_val:shards"] = len(train_shards), len(val_shards)
    clips = list(read_clips(train_shards))
    group = goal_groups(g for c in clips for g in [clip_goal(c[2])] if g)
    train, held = [], []
    for clip in clips:
        goal = clip_goal(clip[2])
        is_held = goal and group_bucket(group[normalize(goal)]) < args.holdout_goals
        (held if is_held else train).append(clip)
    held_groups = {group[normalize(clip_goal(c[2]))] for c in held}
    assert not held_groups & {group[normalize(g)] for c in train for g in [clip_goal(c[2])] if g}
    stats["heldout_goals:goal_groups"] = len(held_groups)
    stats["heldout_goals:goals"] = len({normalize(clip_goal(c[2])) for c in held})
    out = lambda name: os.path.join(args.out_dir, name)  # noqa: E731
    convert_clips(train, "train", None, out("decisions_train.jsonl"), img_dir, rng, stats)
    convert_clips(list(read_clips(val_shards)), "test", "official_val", out("decisions_test.jsonl"),
                  img_dir, rng, stats)
    if held:
        convert_clips(held, "test", "heldout_goals", out("decisions_test_heldout.jsonl"), img_dir, rng, stats)
        balance_noul(out("decisions_test_heldout.jsonl"), random.Random(0), stats, "heldout_goals")
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
