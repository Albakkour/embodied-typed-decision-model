"""Text-only shortcut check for schema v2 decision files (every question type).

Blind baselines are fitted on train and scored on test, never looking at the
image. Questions are grouped by (source, family); the family is the question
name without a trailing index (next_step_3 -> next_step) and with every
should_<x> folded into "should".

  prior     how often each option text was the gold answer in train
            (for noul/score the "options" are the labels; question text is part of the key,
            e.g. "should the robot move up?" has its own yes/no prior)
  context   the same prior, conditioned on the most recent context the state gives:
            the gripper field and the LAST line of the action history
            (previous_actions / executed_skills_with_feedback). Falls back to `prior`.
  fields    the same prior, conditioned on WHICH state fields are present (e.g. a RoboVQA
            record with or without a goal). Falls back to `prior`.
  overlap   choice only: share of the option's words already in the state or question text

Rule (docs/schema_v2.md): a family stays in training only if the best blind
baseline is at most chance + 15 points on test.

Usage:
    python scripts/check_text_shortcuts.py <train decisions.jsonl> <test decisions.jsonl> [--json out.json]
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import flatten  # noqa: E402

MARGIN = 0.15
HISTORY_FIELDS = ("previous_actions", "executed_skills_with_feedback")


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split())


def load(path):
    out = []
    with open(path) as f:
        for line in f:
            out += flatten(json.loads(line))
    return out


def option_texts(q):
    if q["qtype"] == "choice":
        return list(q["options"]), q["options"][q["option_keys"].index(q["answer"])]
    return list(q["option_keys"]), q["answer"]


def prior_key(q, opt):
    # noul/score options are labels: the question text tells them apart.
    return norm(opt) if q["qtype"] == "choice" else (norm(q["question"]), opt)


def context_key(q):
    fields = q["state_fields"]
    last = ""
    for name in HISTORY_FIELDS:
        if fields.get(name):
            last = fields[name].strip().splitlines()[-1]
            last = re.sub(r"^\(?\d+[.)]\s*", "", last)
    return (fields.get("gripper", ""), norm(last))


def fields_key(q):
    return tuple(sorted(k for k, v in q["state_fields"].items() if v and v.strip()))


def evaluate(train, test):
    seen, hits = collections.Counter(), collections.Counter()
    cseen, chits = collections.Counter(), collections.Counter()
    fseen, fhits = collections.Counter(), collections.Counter()
    for q in train:
        opts, ans = option_texts(q)
        ck, fk = context_key(q), fields_key(q)
        for o in opts:
            k = prior_key(q, o)
            seen[k] += 1
            hits[k] += o == ans
            cseen[(ck, k)] += 1
            chits[(ck, k)] += o == ans
            # noul/score: the label alone (not the question text) per set of present fields
            gk = norm(o) if q["qtype"] == "choice" else o
            fseen[(fk, gk)] += 1
            fhits[(fk, gk)] += o == ans

    def prior(q, o):
        k = prior_key(q, o)
        return (hits[k] + 1) / (seen[k] + 2)

    def context(q, o):
        k = (context_key(q), prior_key(q, o))
        if cseen[k] < 3:
            return prior(q, o) - 1.0  # below every conditioned score
        return chits[k] / cseen[k] + 1e-3 * prior(q, o)

    def fields(q, o):
        k = (fields_key(q), norm(o) if q["qtype"] == "choice" else o)
        if fseen[k] < 3:
            return prior(q, o) - 1.0
        return fhits[k] / fseen[k] + 1e-3 * prior(q, o)

    def overlap(q, o):
        # the question text counts too: some instructions carry context (RoboVQA goal)
        state = norm(" ".join(q["state_fields"].values()) + " " + q["question"])
        ow = set(norm(o).split())
        return len(ow & set(state.split())) / max(len(ow), 1)

    rng = random.Random(0)
    scorers = {"prior": prior, "context": context, "fields": fields}
    if test and test[0]["qtype"] == "choice":
        scorers["overlap"] = overlap
    res = {"n_test": len(test),
           "chance": round(sum(1 / len(option_texts(q)[0]) for q in test) / max(len(test), 1), 3)}
    for name, f in scorers.items():
        correct = 0
        for q in test:
            opts, ans = option_texts(q)
            scores = [f(q, o) + rng.random() * 1e-9 for o in opts]
            correct += opts[max(range(len(opts)), key=scores.__getitem__)] == ans
        res[name] = round(correct / max(len(test), 1), 3)
    best = max(v for k, v in res.items() if k in scorers)
    res["verdict"] = "ok" if best <= res["chance"] + MARGIN else "SHORTCUT"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
    ap.add_argument("--json", default=None)
    ap.add_argument("--hide", nargs="*", default=[], help="state fields to remove (as the loader's hide_state_fields)")
    args = ap.parse_args()
    train, test = load(args.train), load(args.test)
    for q in train + test:
        q["state_fields"] = {k: v for k, v in q["state_fields"].items() if k not in args.hide}
    groups = sorted({(q["source"], q["family"]) for q in test})
    results = {}
    for src, fam in groups:
        tr = [q for q in train if q["source"] == src and q["family"] == fam]
        te = [q for q in test if q["source"] == src and q["family"] == fam]
        results[f"{src}/{fam}"] = r = evaluate(tr, te)
        print(json.dumps({"group": f"{src}/{fam}", "n_train": len(tr), **r}))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
