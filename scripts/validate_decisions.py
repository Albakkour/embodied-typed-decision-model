"""Validate every schema v2 decision file and write a JSON report.

Checks (one report section each; status ok | warn | fail, counts, up to 20 examples):

  integrity     validate() on every record, unique ids, split field = file, no empty text,
                every image path exists, a sample of images opens, counts = stats.json
  split_leaks   episode / (eval_set, episode) in train and test; RoboVQA held-out goals
                (and paraphrases, word Jaccard >= 0.8) in train; S4 repeated questions;
                group keys and image paths shared between the loader's train / val / test;
                byte-identical image files in two files or two loader splits
  answer_leaks  correct option text in the visible state (after hide_state_fields) when no
                distractor is there; option ids or correct option text in the instructions
  labels        S1/S2: labelled primitive vs the displacement / gripper change to the next
                window of the same episode, legal options, should_* consistent;
                EB-Man: labelled object vs the original action coordinates;
                S4: labels vs the official files; RoboVQA: distractors vs the answer;
                yes/no balance per family (and per primitive in S1/S2)
  shortcuts     text-only baselines of scripts/check_text_shortcuts.py per (source, family),
                rule: best <= chance + 15 points for every family the config keeps
  loader        load_splits(config): no invalid records, no unavailable images outside
                excluded sources, expected counts, one rendered prompt per (source, type)

Usage (from embodied-typed-decision-model/, torch env):
    env -u PYTHONPATH .venv-train/bin/python scripts/validate_decisions.py \
        --config configs/train_qwen3.5-4b_v2.yaml --out ../out/audit/validation_report.json

Exit code 1 when any check fails.
"""
import argparse
import ast
import collections
import fnmatch
import gzip
import hashlib
import html
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from check_text_shortcuts import MARGIN, evaluate  # noqa: E402
from src.conversion.action_vocab import MOVE, classify_motion  # noqa: E402
from src.conversion.shared_contract import (  # noqa: E402
    ID_TO_PRIMITIVE, MIN_AXIS_RATIO, MIN_DISPLACEMENT_M, PRIMITIVE_IDS, legal_primitives)
from src.data.decision_v2 import flatten, question_family, validate  # noqa: E402
from src.training.config import load_config  # noqa: E402
from src.training.data import assign_split, group_key, load_splits  # noqa: E402
from src.training.prompting import prompt_text  # noqa: E402

MAX_EXAMPLES = 20
STATUS_ORDER = {"ok": 0, "warn": 1, "fail": 2}
EBMAN_TOL = 3  # scripts/convert_ebman.py
ROBOVQA_GOAL_JACCARD = 0.8  # scripts/convert_robovqa.py
ROBOVQA_STOPWORDS = {"please", "the", "a", "an", "can", "you", "to", "of", "and", "then", "on", "in",
                     "into", "from"}  # scripts/convert_robovqa.py (that module imports TensorFlow)
ROBOVQA_MAX_JACCARD = 0.6
NOUL_BALANCE_TOLERANCE = 0.10
ROUNDING_EPS = 2e-4  # two rounded coordinates (4 decimals) per displacement

# name -> (directory under out/v2, image prefix, files {file split tag: file name})
SOURCES = {
    "libero": ("s1/libero_demo", "libero", {}),
    "bridge": ("s2/bridge", "bridge", {}),
    "rt1": ("s2/rt1", "rt1", {}),
    "robovqa": ("s3/robovqa", "robovqa", {"test_heldout": "decisions_test_heldout.jsonl"}),
    "ebman": ("s3/ebman", "ebman", {}),
    "eb_alfred": ("s3/eb_alfred", "ebalfred", {}),
    "s4": ("s4", None, {}),
}
ROBOT_SOURCES = ("libero", "bridge", "rt1")
OPTIONAL_IMAGES = ("eb_alfred",)  # end-of-episode images were never extracted (docs/schema_v2.md)


# --------------------------------------------------------------------------- helpers

def norm(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split())


def words(text):
    return frozenset(norm(text).split())


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


class Check:
    """Collects counts and examples for one report section."""

    def __init__(self):
        self.status = "ok"
        self.counts = collections.Counter()
        self.examples = collections.defaultdict(list)
        self.info = {}

    def flag(self, level, kind, example=None):
        self.counts[kind] += 1
        if STATUS_ORDER[level] > STATUS_ORDER[self.status]:
            self.status = level
        if example is not None and len(self.examples[kind]) < MAX_EXAMPLES:
            self.examples[kind].append(example)

    def to_json(self):
        return {"status": self.status, "counts": dict(sorted(self.counts.items())),
                "examples": dict(self.examples), **self.info}


def load_records(root):
    """{source: {split tag: [record, ...]}} for every file of SOURCES."""
    data = {}
    for name, (rel, _, extra) in SOURCES.items():
        files = {"train": "decisions_train.jsonl", "test": "decisions_test.jsonl", **extra}
        data[name] = {}
        for tag, fname in files.items():
            path = root / "out/v2" / rel / fname
            with open(path) as f:
                data[name][tag] = [json.loads(line) for line in f if line.strip()]
    return data


def hidden_fields(cfg, source):
    hide = cfg["data"].get("hide_state_fields") or {}
    return {f for pat, fields in hide.items() if fnmatch.fnmatch(source, pat) for f in fields}


def is_excluded(cfg, source, family):
    return any(fnmatch.fnmatch(f"{source}/{family}", p) for p in cfg["data"].get("exclude_questions") or [])


# --------------------------------------------------------------------------- 1. integrity

def stats_expectations(name, stats):
    """[(tag, kind, expected)] with kind records | questions | <qtype>, from one stats.json."""
    if name in ROBOT_SOURCES:
        s = stats["stats"]
        return [(t, k, s[f"{k}_{t}"]) for t in ("train", "test") for k in ("records", "questions")]
    if name == "robovqa":
        out = []
        for tag, key in (("train", "train"), ("test", "official_val"), ("test_heldout", "heldout_goals")):
            out += [(tag, "records", stats[f"{key}:records"]), (tag, "choice", stats[f"{key}:choice"]),
                    (tag, "noul", stats[f"{key}:noul"])]
        return out
    if name == "ebman":
        return [(t, "records", stats[f"records_{t}"]) for t in ("train", "test")]
    if name == "eb_alfred":
        return [(t, "records", stats[f"{t}:records"]) for t in ("train", "test")]
    return [(t, "records", sum(stats[t].values())) for t in ("train", "test")]


def check_integrity(data, root, cfg, image_sample, rng):
    c = Check()
    roots = {k: root / v for k, v in cfg["data"]["image_roots"].items()}
    seen_ids = {}
    missing_images = collections.Counter()
    opened = collections.Counter()
    for name, files in data.items():
        prefix = SOURCES[name][1]
        images = []
        for tag, recs in files.items():
            file_split = "test" if tag.startswith("test") else "train"
            for rec in recs:
                rid = rec.get("id")
                c.counts[f"{name}:records"] += 1
                try:
                    validate(rec)
                except ValueError as e:
                    c.flag("fail", "invalid_record", {"id": rid, "cause": str(e)[:200]})
                    continue
                if rid in seen_ids:
                    c.flag("fail", "duplicate_id", {"id": rid, "files": [seen_ids[rid], f"{name}/{tag}"]})
                seen_ids[rid] = f"{name}/{tag}"
                if rec["split"] != file_split:
                    c.flag("fail", "split_field_mismatch", {"id": rid, "split": rec["split"], "file": tag})
                if any(not v.strip() for v in rec["state"].values()):
                    c.flag("fail", "empty_state_field",
                           {"id": rid, "fields": [k for k, v in rec["state"].items() if not v.strip()]})
                if not rec["state"]:
                    c.counts[f"{name}:records_without_state_fields"] += 1
                for qn, q in rec["questions"].items():
                    crit = q["criteria"]
                    texts = list(crit.values()) if isinstance(crit, dict) else (crit or [])
                    if any(not str(t).strip() for t in texts):
                        c.flag("fail", "empty_option_text", {"id": rid, "question": qn})
                    c.counts[f"{name}:questions"] += 1
                img = rec.get("image")
                if prefix is None:
                    if img is not None:
                        c.flag("fail", "unexpected_image", {"id": rid, "image": img})
                    continue
                if not img or not img.startswith(prefix + ":"):
                    c.flag("fail", "bad_image_ref", {"id": rid, "image": img})
                    continue
                path = roots[prefix] / img.split(":", 1)[1]
                if not path.exists():
                    missing_images[name] += 1
                    level = "warn" if name in OPTIONAL_IMAGES else "fail"
                    c.flag(level, f"missing_image:{name}", {"id": rid, "path": str(path)})
                else:
                    images.append((rid, path))
        for rid, path in rng.sample(images, min(image_sample, len(images))):
            try:
                with Image.open(path) as im:
                    im.load()
                    if im.width == 0 or im.height == 0:
                        raise ValueError("zero size")
                opened[name] += 1
            except Exception as e:  # noqa: BLE001 - any decoding error is a finding
                c.flag("fail", "image_does_not_open", {"id": rid, "path": str(path), "cause": str(e)[:120]})

        # counts against stats.json
        stats = json.load(open(root / "out/v2" / SOURCES[name][0] / "stats.json"))
        for tag, kind, expected in stats_expectations(name, stats):
            recs = files[tag]
            if kind == "records":
                got = len(recs)
            elif kind == "questions":
                got = sum(len(r["questions"]) for r in recs)
            else:
                got = sum(q["type"] == kind for r in recs for q in r["questions"].values())
            c.counts[f"{name}:stats_checked"] += 1
            if got != expected:
                c.flag("fail", "count_differs_from_stats",
                       {"source": name, "file": tag, "kind": kind, "stats": expected, "found": got})
    c.info["missing_images"] = dict(missing_images)
    c.info["images_opened"] = dict(opened)
    return c


# --------------------------------------------------------------------------- 2. split leaks

def s4_key(r):
    """Normalized S4 question: state text + instructions + sorted option texts."""
    q = next(iter(r["questions"].values()))
    crit = q["criteria"] if isinstance(q["criteria"], dict) else {}
    return norm(" ".join(r["state"].values()) + " || " + q["instructions"] + " || "
                + " | ".join(sorted(crit.values())))


def check_split_leaks(data, cfg):
    c = Check()
    for name, files in data.items():
        keys = {}
        for tag, recs in files.items():
            keys[tag] = {}
            for r in recs:
                m = r.get("meta") or {}
                if m.get("episode") is not None:
                    keys[tag][(m.get("eval_set"), str(m["episode"]))] = r["id"]
        tags = sorted(keys)
        for i, a in enumerate(tags):
            for b in tags[i + 1:]:
                both = set(keys[a]) & set(keys[b])
                c.counts[f"{name}:{a}|{b}:shared_episodes"] = len(both)
                for k in sorted(both, key=str)[:MAX_EXAMPLES]:
                    c.flag("fail", "episode_in_two_splits",
                           {"source": name, "files": [a, b], "eval_set": k[0], "episode": k[1],
                            "ids": [keys[a][k], keys[b][k]]})
                if len(both) > MAX_EXAMPLES:
                    c.counts["episode_in_two_splits"] += len(both) - MAX_EXAMPLES

    # RoboVQA: held-out goals (and paraphrases) never in train
    def goal_words(goal):
        return frozenset(w for w in norm(goal).split() if w not in ROBOVQA_STOPWORDS)

    def goal(r):  # meta.goal since the goal left the state; state.goal in older files
        return (r.get("meta") or {}).get("goal") or r["state"].get("goal")

    rv = data["robovqa"]
    train_goals = {norm(goal(r)): r["id"] for r in rv["train"] if goal(r)}
    held_goals = {norm(goal(r)): r["id"] for r in rv["test_heldout"] if goal(r)}
    for g in set(train_goals) & set(held_goals):
        c.flag("fail", "robovqa_heldout_goal_in_train", {"goal": g, "ids": [held_goals[g], train_goals[g]]})
    train_words = [(g, goal_words(g)) for g in train_goals]
    closest = []
    for g in held_goals:
        wg = goal_words(g)
        if not wg:
            continue
        best = max(((jaccard(wg, wt), t) for t, wt in train_words if wt), default=(0.0, None))
        closest.append((best[0], g, best[1]))
        if best[0] >= ROBOVQA_GOAL_JACCARD:
            c.flag("fail", "robovqa_heldout_paraphrase_in_train",
                   {"heldout_goal": g, "train_goal": best[1], "jaccard": round(best[0], 3)})
    closest.sort(reverse=True)
    c.info["robovqa_heldout_closest_train_goals"] = [
        {"jaccard": round(j, 3), "heldout": g, "train": t} for j, g, t in closest[:5]]
    # official val goals also seen in train are expected (same tasks); only counted
    test_goals = {norm(goal(r)) for r in rv["test"] if goal(r)}
    c.info["robovqa_official_test_goals_seen_in_train"] = (
        f"{len(test_goals & set(train_goals))} / {len(test_goals)}")

    # S4: the same question (state text + options) in train and test, or in two S4 sources
    s4 = {tag: collections.defaultdict(list) for tag in data["s4"]}
    for tag, recs in data["s4"].items():
        for r in recs:
            s4[tag][s4_key(r)].append((r["id"], r["source"]))
    for k in set(s4["train"]) & set(s4["test"]):
        c.flag("warn", "s4_question_in_train_and_test",
               {"train": s4["train"][k][:3], "test": s4["test"][k][:3]})
    for tag in s4:
        for k, ids in s4[tag].items():
            if len(ids) > 1:
                kind = "s4_duplicate_across_sources" if len({s for _, s in ids}) > 1 else "s4_duplicate_within_split"
                c.flag("warn", kind, {"file": tag, "ids": ids[:5]})
    return c


def check_loader_split_leaks(data, cfg, c):
    """Group keys / image paths that the loader would put into two of train / val / test."""
    vf, tf_ = cfg["data"].get("val_fraction", 0.05), cfg["data"].get("test_fraction", 0.1)
    where = collections.defaultdict(set)
    images = collections.defaultdict(set)
    s4_text = collections.defaultdict(set)
    for name, files in data.items():
        for recs in files.values():
            for r in recs:
                flat = flatten(r)[0]
                split = assign_split(flat, vf, tf_)
                where[group_key(flat)].add(split)
                if r.get("image"):
                    images[r["image"]].add(split)
                if name == "s4":
                    s4_text[s4_key(r)].add(split)
    for k, splits in where.items():
        if len(splits) > 1:
            c.flag("fail", "loader_group_in_two_splits", {"group_key": k, "splits": sorted(splits)})
    for k, splits in images.items():
        if len(splits) > 1:
            c.flag("fail", "loader_image_in_two_splits", {"image": k, "splits": sorted(splits)})
    n = sum(len(s) > 1 for s in s4_text.values())
    c.counts["s4_question_in_two_loader_splits"] = n
    for k in [k for k, s in s4_text.items() if len(s) > 1][:MAX_EXAMPLES]:
        c.flag("warn", "s4_question_in_two_loader_splits_examples", {"question": k[:200], "splits": sorted(s4_text[k])})


def check_identical_images(data, root, cfg, c):
    """Byte-identical image files under two file splits or two loader splits (scripts/dedupe_frames.py)."""
    roots = {k: root / v for k, v in cfg["data"]["image_roots"].items()}
    vf, tf_ = cfg["data"].get("val_fraction", 0.05), cfg["data"].get("test_fraction", 0.1)
    cache = {}
    files, loader = collections.defaultdict(set), collections.defaultdict(set)
    for name, tags in data.items():
        prefix = SOURCES[name][1]
        if prefix is None or name in OPTIONAL_IMAGES:
            continue
        for tag, recs in tags.items():
            for r in recs:
                path = roots[prefix] / r["image"].split(":", 1)[1]
                if path not in cache:
                    cache[path] = hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else None
                h = cache[path]
                if h is None:
                    continue
                files[h].add((name, tag))
                loader[h].add(assign_split(flatten(r)[0], vf, tf_))
    c.counts["identical_image_hashes_checked"] = len(files)
    for h, where in files.items():
        if len({tag for _, tag in where}) > 1:
            c.flag("fail", "identical_image_in_two_files", {"md5": h, "files": sorted(map("/".join, where))})
    for h, splits in loader.items():
        if len(splits) > 1:
            c.flag("fail", "loader_identical_image_in_two_splits", {"md5": h, "splits": sorted(splits)})


# --------------------------------------------------------------------------- 3. answer leaks

def check_answer_leaks(data, cfg):
    c = Check()
    rates = {}
    for name, files in data.items():
        per = collections.defaultdict(collections.Counter)
        for recs in files.values():
            for r in recs:
                hidden = hidden_fields(cfg, r["source"])
                visible = norm(" ".join(v for k, v in r["state"].items() if k not in hidden))
                padded = f" {visible} "
                for qn, q in r["questions"].items():
                    fam = question_family(qn)
                    key = f"{r['source']}/{fam}"
                    label = r["gold"][qn]["label"]
                    instr = q["instructions"]
                    if q["type"] == "choice":
                        if label in instr:
                            c.flag("fail", "option_id_in_instructions", {"id": r["id"], "question": qn})
                        texts = {k: norm(v) for k, v in q["criteria"].items()}
                        correct = texts[label]
                        others = [t for k, t in texts.items() if k != label]
                        if correct and norm(instr).find(correct) >= 0 and not any(
                                t and norm(instr).find(t) >= 0 for t in others):
                            c.flag("warn", "correct_option_in_instructions", {"id": r["id"], "question": qn})
                        in_state = bool(correct) and f" {correct} " in padded
                        any_other = any(t and f" {t} " in padded for t in others)
                        per[key]["n"] += 1
                        per[key]["correct_in_state"] += in_state
                        per[key]["distractor_in_state"] += any_other
                        if in_state and not any_other:
                            per[key]["only_correct_in_state"] += 1
                            c.flag("warn", f"only_correct_option_in_state:{key}",
                                   {"id": r["id"], "question": qn, "option": correct[:120]})
                    elif q["type"] == "noul" and re.search(r"\b(yes|no)\b\s*[.!]?\s*$", instr.lower()):
                        c.flag("warn", "noul_instructions_end_with_yes_no", {"id": r["id"], "question": qn})
        for key, cnt in per.items():
            n = max(cnt["n"], 1)
            rates[key] = {"n": cnt["n"], "correct_in_state": round(cnt["correct_in_state"] / n, 4),
                          "any_distractor_in_state": round(cnt["distractor_in_state"] / n, 4),
                          "only_correct_in_state": round(cnt["only_correct_in_state"] / n, 4)}
            # a leak worth fixing: the correct text is visible clearly more often than a distractor
            if rates[key]["only_correct_in_state"] > 0.02:
                c.flag("warn", "family_with_answer_text_in_state", {"family": key, **rates[key]})
    c.info["rates"] = rates
    return c


# --------------------------------------------------------------------------- 4. labels

def borderline(delta, prim, eps=ROUNDING_EPS):
    """True when `prim` is what classify_motion gives for some displacement within +-eps per axis
    of `delta` (state_vector is rounded to 4 decimals, so delta is known to about 1e-4)."""
    if prim not in MOVE:
        return False
    mags = np.sort(np.abs(delta))[::-1]
    big_enough = mags[0] + eps >= MIN_DISPLACEMENT_M
    ratio_ok = mags[1] <= eps or (mags[0] + eps) / max(mags[1] - eps, 1e-9) >= MIN_AXIS_RATIO
    return bool(big_enough and ratio_ok and float(delta @ MOVE[prim]) == max(float(delta @ v) for v in MOVE.values()))


def check_robot_labels(data, c, summary):
    for name in ROBOT_SOURCES:
        recs = [r for recs in data[name].values() for r in recs]
        by_ep = collections.defaultdict(dict)
        for r in recs:
            by_ep[r["meta"]["episode"]][r["meta"]["step"]] = r
        agree = collections.Counter()
        total = collections.Counter()
        no_next = collections.Counter()
        borderline_n = collections.Counter()
        noul = collections.defaultdict(collections.Counter)
        for ep, steps in by_ep.items():
            for step, r in steps.items():
                rid = r["id"]
                label = r["gold"]["next_action"]["label"]
                prim = ID_TO_PRIMITIVE.get(label)
                closed = r["state"].get("gripper") == "closed"
                # internal consistency
                legal = [PRIMITIVE_IDS[p] for p in legal_primitives(closed)]
                if list(r["questions"]["next_action"]["criteria"]) != legal:
                    c.flag("fail", f"{name}:next_action_options_not_legal_set",
                           {"id": rid, "gripper": r["state"].get("gripper"),
                            "options": list(r["questions"]["next_action"]["criteria"])})
                shoulds = {qn: g["label"] for qn, g in r["gold"].items() if qn.startswith("should_")}
                yes = [qn for qn, v in shoulds.items() if v == "yes"]
                if yes != [f"should_{label}"] or len(shoulds) > 2:
                    c.flag("fail", f"{name}:should_inconsistent", {"id": rid, "label": label, "should": shoulds})
                for qn, v in shoulds.items():
                    p = qn[len("should_"):]
                    if p not in legal:
                        c.flag("fail", f"{name}:should_about_illegal_primitive", {"id": rid, "question": qn})
                    noul[p][v] += 1
                # displacement / gripper change to the next window
                nxt = steps.get(step + r["meta"]["window_steps"])
                if nxt is None:
                    no_next[prim] += 1
                    continue
                total[prim] += 1
                grip_now, grip_next = r["state"]["gripper"], nxt["state"]["gripper"]
                if grip_now != grip_next:
                    expected = "close" if grip_next == "closed" else "open"
                    cause = f"gripper {grip_now} -> {grip_next}"
                else:
                    delta = np.array(nxt["state_vector"][:3]) - np.array(r["state_vector"][:3])
                    expected, _ = classify_motion(delta, MIN_DISPLACEMENT_M, MIN_AXIS_RATIO)
                    cause = f"delta xyz = {np.round(delta, 4).tolist()}"
                if expected == prim:
                    agree[prim] += 1
                elif grip_now == grip_next and borderline(delta, prim):
                    agree[prim] += 1
                    borderline_n[prim] += 1
                    c.flag("ok", f"{name}:label_at_threshold_within_rounding",
                           {"id": rid, "label": label, "cause": cause})
                else:
                    c.flag("fail", f"{name}:label_disagrees_with_next_state",
                           {"id": rid, "label": label, "expected": expected, "cause": cause})
        n_tot = sum(total.values())
        summary[name] = {
            "checked": n_tot, "agree": sum(agree.values()),
            "agreement": round(sum(agree.values()) / max(n_tot, 1), 4),
            "agree_only_within_rounding": sum(borderline_n.values()),
            "coverage": round(n_tot / max(len(recs), 1), 4),
            "per_primitive": {p: {"checked": total[p], "agree": agree[p], "no_next_window": no_next[p]}
                              for p in sorted(set(total) | set(no_next), key=str)},
            "noul_per_primitive": {p: {"yes": v["yes"], "no": v["no"],
                                       "yes_rate": round(v["yes"] / max(v["yes"] + v["no"], 1), 3)}
                                   for p, v in sorted(noul.items())},
        }
        for p, v in noul.items():
            rate = v["yes"] / max(v["yes"] + v["no"], 1)
            if abs(rate - 0.5) > NOUL_BALANCE_TOLERANCE and v["yes"] + v["no"] >= 50:
                c.flag("warn", f"{name}:noul_unbalanced_primitive",
                       {"primitive": p, "yes": v["yes"], "no": v["no"]})


def check_ebman_labels(data, root, c, summary):
    raw = json.load(open(root / "data/eb_man_traj/eb-man_dataset_multi_step.json"))
    objects_re = re.compile(r"Input: (\{.*?\})\s*\n")
    actions = collections.defaultdict(list)  # (model, eval_set, episode, step) -> [action]
    objects = {}
    for ep in raw:
        key = (ep["model_name"].split("_")[0], ep["eval_set"], ep["episode_id"])
        m = objects_re.search(ep["input"])
        if m:
            objects[key] = ast.literal_eval(m.group(1))
        for t in ep["trajectory"]:
            plan = t.get("executable_plan") or []
            for a in [plan] if isinstance(plan, dict) else plan:
                try:
                    act = ast.literal_eval(a["action"]) if isinstance(a["action"], str) else a["action"]
                except (ValueError, SyntaxError):
                    continue
                actions[key + (a.get("step_id"),)].append(act)
    ok = checked = 0
    for recs in data["ebman"].values():
        for r in recs:
            m = r["meta"]
            key = (m["model"], m["eval_set"], m["episode"])
            label = r["gold"]["next_target"]["label"]
            objs = objects.get(key)
            acts = actions.get(key + (m.get("step"),), [])
            if objs is None or not acts:
                c.flag("fail", "ebman:no_raw_action", {"id": r["id"], "key": [*key, m.get("step")]})
                continue
            checked += 1
            target = label.replace("_", " ")
            hits = []
            for a in acts:
                near = [k for k, (x, y, _) in objs.items()
                        if abs(x - a[0]) <= EBMAN_TOL and abs(y - a[1]) <= EBMAN_TOL]
                if len(near) == 1:
                    hits.append(near[0])
            if target in hits:
                ok += 1
            else:
                c.flag("fail", "ebman:label_not_next_action_target",
                       {"id": r["id"], "label": label, "actions": [a[:3] for a in acts][:3],
                        "label_xyz": objs.get(target)})
            # objects text in the state = the objects of the prompt
            want = "; ".join(f"{k} at ({x}, {y}, {z})" for k, (x, y, z) in objs.items())
            if r["state"].get("objects") != want:
                c.flag("fail", "ebman:objects_text_differs", {"id": r["id"]})
            shoulds = {qn: g["label"] for qn, g in r["gold"].items() if qn.startswith("should_")}
            if shoulds.get(f"should_move_to_{label}") != "yes" or list(shoulds.values()).count("yes") != 1:
                c.flag("fail", "ebman:should_inconsistent", {"id": r["id"], "should": shoulds})
    summary["ebman"] = {"checked": checked, "agree": ok, "agreement": round(ok / max(checked, 1), 4)}


def read_parquet_rows(paths, python):
    """Rows of parquet files as dicts. Uses pyarrow here or, if missing, another interpreter."""
    try:
        import pyarrow.parquet as pq
        return {str(p): pq.read_table(p).to_pylist() for p in paths}
    except ImportError:
        code = ("import json,sys,pyarrow.parquet as pq\n"
                "print(json.dumps({p: pq.read_table(p).to_pylist() for p in sys.argv[1:]}, default=str))")
        out = subprocess.run([python, "-I", "-c", code, *map(str, paths)], check=True,
                             capture_output=True, text=True).stdout
        return json.loads(out)


def s4_clean(text):
    """scripts/convert_s4.py:clean (that module imports pyarrow): entities, mojibake, whitespace."""
    text = html.unescape(text)
    if "â€" in text or "Ã" in text:
        try:
            text = text.encode("cp1252").decode("utf-8")
        except UnicodeError:
            pass
    return " ".join(text.split())


def check_s4_labels(data, root, c, summary, parquet_python):
    src = root / "data/s4"
    official = {}  # record id -> (label, options or None, dist or None)
    for split_in in ("train", "valid"):
        goals = [json.loads(x) for x in open(src / f"piqa/{split_in}.jsonl")]
        labels = [int(x) for x in open(src / f"piqa/{split_in}-labels.lst")]
        for i, (g, y) in enumerate(zip(goals, labels)):
            official[f"piqa-{split_in}-{i}"] = (f"solution_{y + 1}", [s4_clean(g["sol1"]), s4_clean(g["sol2"])], None)
    for split_in in ("train", "test"):
        for i, line in enumerate(gzip.open(src / f"stsb/{split_in}.jsonl.gz", "rt")):
            official[f"stsb-{split_in}-{i}"] = (None, None, json.loads(line)["score"])
    parquet = {f"boolq-{s}": src / f"boolq/{s}.parquet" for s in ("train", "validation")}
    parquet.update({f"arc{c_[0].lower()}-{s}": src / f"arc/{c_}-{s}.parquet"
                    for c_ in ("Easy", "Challenge") for s in ("train", "test")})
    parquet.update({f"csqa-{s}": src / f"csqa/{s}.parquet" for s in ("train", "validation")})
    tables = read_parquet_rows(list(parquet.values()), parquet_python)
    for tag, path in parquet.items():
        rows = tables[str(path)]
        if tag.startswith("boolq"):
            for i, r in enumerate(rows):
                official[f"{tag}-{i}"] = ("yes" if r["answer"] else "no", None, None)
        else:
            prefix = tag.split("-")[0]
            for r in rows:
                official[f"{prefix}-{r['id']}"] = (
                    f"answer_{r['answerKey']}", [s4_clean(t) for t in r["choices"]["text"]], None)
    ok = checked = 0
    for recs in data["s4"].values():
        for r in recs:
            ref = official.get(r["id"])
            if ref is None:
                c.flag("fail", "s4:id_not_in_official_files", {"id": r["id"]})
                continue
            (qn, q), = r["questions"].items()
            g = r["gold"][qn]
            checked += 1
            label, opts, score = ref
            good = True
            if score is not None:
                if abs(r["meta"].get("score_raw", -1) - score) > 1e-6:
                    good = False
                dist = g["dist"] or {}
                expected_level = sum(float(k) * p for k, p in dist.items())
                if abs(expected_level - min(max(score, 0.0), 5.0)) > 1e-3:
                    good = False
            else:
                good = g["label"] == label and (opts is None or list(q["criteria"].values()) == opts)
            if good:
                ok += 1
            else:
                c.flag("fail", "s4:label_differs_from_official",
                       {"id": r["id"], "label": g["label"], "official": label if score is None else score})
    summary["s4"] = {"checked": checked, "agree": ok, "agreement": round(ok / max(checked, 1), 4)}


def check_robovqa_distractors(data, c, summary):
    n = bad = 0
    for recs in data["robovqa"].values():
        for r in recs:
            for qn, q in r["questions"].items():
                if q["type"] != "choice":
                    continue
                n += 1
                label = r["gold"][qn]["label"]
                ans = words(q["criteria"][label])
                for k, t in q["criteria"].items():
                    if k != label and jaccard(ans, words(t)) >= ROBOVQA_MAX_JACCARD:
                        bad += 1
                        c.flag("warn", "robovqa:distractor_close_to_answer",
                               {"id": r["id"], "question": qn, "answer": q["criteria"][label],
                                "distractor": t})
                        break
    summary["robovqa"] = {"next_step_checked": n, "distractor_too_close": bad}


def check_balance(data, c, summary):
    noul = collections.defaultdict(collections.Counter)
    choice_pos = collections.defaultdict(collections.Counter)
    for name, files in data.items():
        for tag, recs in files.items():
            for r in recs:
                for qn, q in r["questions"].items():
                    key = f"{r['source']}/{question_family(qn)}/{tag}"
                    label = r["gold"][qn]["label"]
                    if q["type"] == "noul":
                        noul[key][label] += 1
                    elif q["type"] == "choice":
                        choice_pos[key][list(q["criteria"]).index(label)] += 1
    out = {}
    for key, cnt in sorted(noul.items()):
        rate = cnt["yes"] / max(sum(cnt.values()), 1)
        out[key] = {"yes": cnt["yes"], "no": cnt["no"], "yes_rate": round(rate, 3)}
        if abs(rate - 0.5) > NOUL_BALANCE_TOLERANCE:
            c.flag("warn", "noul_family_unbalanced", {"family": key, **out[key]})
    summary["noul_balance"] = out
    # the loader shuffles choice options per example, so a position bias in the files is harmless;
    # reported for the record only
    summary["choice_gold_position"] = {k: dict(sorted(v.items())) for k, v in sorted(choice_pos.items())}


def check_labels(data, root, parquet_python):
    c = Check()
    summary = {}
    check_robot_labels(data, c, summary)
    check_ebman_labels(data, root, c, summary)
    check_s4_labels(data, root, c, summary, parquet_python)
    check_robovqa_distractors(data, c, summary)
    check_balance(data, c, summary)
    c.info["summary"] = summary
    return c


# --------------------------------------------------------------------------- 5. shortcuts

def check_shortcuts(data, cfg):
    c = Check()
    results = {}
    for name, files in data.items():
        flat = {tag: [q for r in recs for q in flatten(r)] for tag, recs in files.items()}
        for tag in flat:
            for q in flat[tag]:
                hidden = hidden_fields(cfg, q["source"])
                q["state_fields"] = {k: v for k, v in q["state_fields"].items() if k not in hidden}
        for test_tag in [t for t in flat if t.startswith("test")]:
            groups = sorted({(q["source"], q["family"]) for q in flat[test_tag]})
            for src, fam in groups:
                tr = [q for q in flat["train"] if q["source"] == src and q["family"] == fam]
                te = [q for q in flat[test_tag] if q["source"] == src and q["family"] == fam]
                res = evaluate(tr, te)
                excluded = is_excluded(cfg, src, fam)
                key = f"{src}/{fam}" + ("" if test_tag == "test" else f" [{test_tag}]")
                results[key] = {"n_train": len(tr), **res, "excluded_by_config": excluded}
                best = max(res[k] for k in ("prior", "context", "fields", "overlap") if k in res)
                if best > res["chance"] + MARGIN and not excluded:
                    c.flag("fail", "kept_family_with_text_shortcut", {"family": key, **res})
    c.info["results"] = results
    return c


# --------------------------------------------------------------------------- 6. loader

def check_loader(cfg, expected, prompts_path, c_leaks):
    c = Check()
    t0 = time.time()
    splits, stats = load_splits(cfg["data"])
    c.info["seconds"] = round(time.time() - t0, 1)
    c.info["stats"] = stats
    excluded_streams = set()
    for pat in cfg["data"].get("exclude_questions") or []:
        if pat.endswith("/*"):
            excluded_streams.add(pat[:-2])
    for k, v in stats.items():
        if k.endswith(":invalid"):
            c.flag("fail", "invalid_records", {"key": k, "n": v, "example": stats.get(k + "_example")})
        if k.endswith(":image_unavailable"):
            c.flag("warn", "image_unavailable", {"key": k, "n": v})
        if k.startswith("missing_file:"):
            c.flag("fail", "missing_file", {"key": k})
    # unavailable images must only come from excluded sources
    by_source = collections.Counter(r["source"] for recs in splits.values() for r in recs
                                    if r.get("image") and not r.get("_image_path"))
    for src, n in by_source.items():
        c.flag("fail", "kept_example_without_image", {"source": src, "n": n})
    counts = {s: len(v) for s, v in splits.items()}
    c.info["counts"] = counts
    per = collections.Counter((r["source"], s, r["qtype"]) for s, recs in splits.items() for r in recs)
    c.info["per_source"] = {f"{src}/{s}/{qt}": n for (src, s, qt), n in sorted(per.items())}
    for key, want in expected.items():
        if "/" in key:  # "<source>/<split>/<qtype>"; the source itself contains a slash
            src, split, qt = key.rsplit("/", 2)
            got = per.get((src, split, qt), 0)
        else:
            got = counts.get(key)
        if got != want:
            c.flag("fail", "count_differs_from_expected", {"key": key, "expected": want, "found": got})
    # every kept example ends up in exactly one split; also no group key in two splits
    where = collections.defaultdict(set)
    for s, recs in splits.items():
        for r in recs:
            where[group_key(r)].add(s)
    shared = [k for k, v in where.items() if len(v) > 1]
    for k in shared[:MAX_EXAMPLES]:
        c_leaks.flag("fail", "loaded_group_in_two_splits", {"group_key": k, "splits": sorted(where[k])})
    # one rendered prompt per (source, qtype)
    rng = random.Random(0)
    seen = set()
    blocks = []
    pool = [r for s in ("train", "val", "test") for r in splits[s]]
    rng.shuffle(pool)
    for r in pool:
        key = (r["source"], r["qtype"])
        if key in seen:
            continue
        seen.add(key)
        text = prompt_text(r, cfg["data"].get("include_state", True))
        blocks.append(f"===== {r['source']} / {r['qtype']} / {r['id']} (answer: {r['answer']}, "
                      f"image: {r.get('_image_path')})\n{text}\n")
    blocks.sort()
    with open(prompts_path, "w") as f:
        f.write("\n".join(blocks))
    c.info["prompts_file"] = str(prompts_path)
    return c


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(REPO / "configs/train_qwen3.5-4b_v2.yaml"))
    ap.add_argument("--root", default=None, help="data workspace with out/ and data/ (default: the config's data.root)")
    ap.add_argument("--out", default=None, help="report path (default <root>/out/audit/validation_report.json)")
    ap.add_argument("--image-sample", type=int, default=500, help="images opened per source")
    ap.add_argument("--skip-loader", action="store_true")
    ap.add_argument("--skip-shortcuts", action="store_true")
    ap.add_argument("--parquet-python", default=None,
                    help="interpreter with pyarrow for the S4 parquet files (default <root>/.venv/bin/python)")
    ap.add_argument("--expect", nargs="*", default=["test=36421", "val=13279",
                                                    "S3/robovqa/test/choice=2765", "S3/robovqa/test/noul=1251"],
                    help="expected loader counts: <split>=n or <source>/<split>/<qtype>=n")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root) if args.root else (REPO / cfg["data"]["root"]).resolve()
    cfg["data"]["root"] = str(root)  # absolute, so load_splits does not depend on the repo layout
    out = Path(args.out) if args.out else root / "out/audit/validation_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    parquet_python = args.parquet_python or str(root / ".venv/bin/python")
    expected = {k: int(v) for k, v in (e.split("=", 1) for e in args.expect)}

    rng = random.Random(0)
    t0 = time.time()
    data = load_records(root)
    print(f"loaded {sum(len(v) for f in data.values() for v in f.values())} records "
          f"in {time.time() - t0:.0f} s", flush=True)
    report = {"config": args.config, "root": str(root), "checks": {}}
    steps = [("integrity", lambda: check_integrity(data, root, cfg, args.image_sample, rng)),
             ("split_leaks", lambda: check_split_leaks(data, cfg)),
             ("answer_leaks", lambda: check_answer_leaks(data, cfg)),
             ("labels", lambda: check_labels(data, root, parquet_python))]
    if not args.skip_shortcuts:
        steps.append(("shortcuts", lambda: check_shortcuts(data, cfg)))
    results = {}
    for name, fn in steps:
        t = time.time()
        results[name] = fn()
        print(f"{name:13s} {results[name].status:5s} {time.time() - t:6.1f} s", flush=True)
    t = time.time()
    check_loader_split_leaks(data, cfg, results["split_leaks"])
    check_identical_images(data, root, cfg, results["split_leaks"])
    print(f"{'loader_splits':13s} {results['split_leaks'].status:5s} {time.time() - t:6.1f} s", flush=True)
    if not args.skip_loader:
        del data  # load_splits reads everything again
        t = time.time()
        results["loader"] = check_loader(cfg, expected, out.with_name("validation_prompts.txt"),
                                         results["split_leaks"])
        print(f"{'loader':13s} {results['loader'].status:5s} {time.time() - t:6.1f} s", flush=True)
    report["checks"] = {k: v.to_json() for k, v in results.items()}
    report["status"] = max((v.status for v in results.values()), key=STATUS_ORDER.get)
    with open(out, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"report: {out}  overall: {report['status']}")
    for name, v in results.items():
        flagged = {k: n for k, n in v.counts.items() if k in v.examples}
        if flagged:
            print(f"  {name}: {json.dumps(flagged)}")
    sys.exit(1 if report["status"] == "fail" else 0)


if __name__ == "__main__":
    main()
