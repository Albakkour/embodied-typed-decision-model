"""S4: convert text benchmarks into schema v2 decisions (no image).

  PIQA           state: goal;               better_solution  choice, 2 options
  BoolQ          state: passage;            answer           noul
  ARC (E + C)    state: question;           correct_answer   choice, 3-5 options
  CommonsenseQA  state: question;           correct_answer   choice, 5 options
  STS-B          state: sentence_1/2;       similarity       score, 6 levels (0-5);
                                            the annotator mean goes into `dist`
                                            over the two nearest levels

Splits: each source's train -> train. Test: PIQA, BoolQ and CommonsenseQA use
their official validation (no public test labels); ARC and STS-B their
labelled test. BoolQ train is subsampled to 50/50 yes/no; the test is left as is.
Option order is kept; the training loader shuffles choice options. All text goes through
clean() (HTML entities, mojibake, whitespace), so options that differ only in spacing are
detected as identical and skipped.
A question is identified by its normalized state text, instructions and options (e.g. the same
ARC exam question under two ids, repeated STS-B pairs). Within each split only the first copy of a
repeated question is kept, and all copies are dropped when their labels disagree. Train questions
that also appear in test are dropped from train.

Usage:
    .venv/bin/python -I <repo>/scripts/convert_s4.py data/s4 out/v2/s4
"""
import collections
import gzip
import html
import json
import os
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import dumps, gold, level_dist, make_record, question  # noqa: E402

STSB_LEVELS = ["Completely different in meaning",
               "Not equivalent, but on the same topic",
               "Not equivalent, but share some details",
               "Roughly equivalent, but some important information differs or is missing",
               "Mostly equivalent, only unimportant details differ",
               "Completely equivalent, same meaning"]


def clean(text):
    """Strip, unescape HTML entities ('&amp;'), repair UTF-8 read as cp1252 ('â€™') and collapse whitespace."""
    text = html.unescape(text)
    if "â€" in text or "Ã" in text:
        try:
            text = text.encode("cp1252").decode("utf-8")
        except UnicodeError:
            pass
    return " ".join(text.split())


def rec(source, split, rid, state, name, q, g, **meta):
    return make_record(source, split, rid, None, state, {name: q}, {name: g}, meta=meta)


def piqa(src, split_in, split_out):
    goals = [json.loads(line) for line in open(f"{src}/piqa/{split_in}.jsonl")]
    labels = [int(line) for line in open(f"{src}/piqa/{split_in}-labels.lst")]
    rows = []
    for i, (g, y) in enumerate(zip(goals, labels)):
        opts = [clean(g["sol1"]), clean(g["sol2"])]
        if not all(opts) or opts[0] == opts[1]:
            continue
        rows.append(rec("S4/piqa", split_out, f"piqa-{split_in}-{i}", {"goal": clean(g["goal"])},
                        "better_solution",
                        question("choice", "Which solution achieves the goal in a physically sensible way?",
                                 {"solution_1": opts[0], "solution_2": opts[1]}),
                        gold(f"solution_{y + 1}")))
    return rows


def boolq(src, split_in, split_out, balance, rng):
    rows = []
    for i, r in enumerate(pq.read_table(f"{src}/boolq/{split_in}.parquet").to_pylist()):
        q = clean(r["question"])
        q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")
        rows.append(rec("S4/boolq", split_out, f"boolq-{split_in}-{i}", {"passage": clean(r["passage"])},
                        "answer", question("noul", f"According to the passage: {q}"),
                        gold("yes" if r["answer"] else "no")))
    if balance:
        yes = [r for r in rows if r["gold"]["answer"]["label"] == "yes"]
        no = [r for r in rows if r["gold"]["answer"]["label"] == "no"]
        rows = rng.sample(yes, len(no)) + no
    return rows


def mcq(path, source, id_prefix, split_out):
    rows = []
    for r in pq.read_table(path).to_pylist():
        labels, opts = r["choices"]["label"], [clean(t) for t in r["choices"]["text"]]
        if r["answerKey"] not in labels or not all(opts) or len(set(opts)) != len(opts):
            continue
        keys = [f"answer_{lab}" for lab in labels]
        rows.append(rec(source, split_out, f"{id_prefix}-{r['id']}", {"question": clean(r["question"])},
                        "correct_answer", question("choice", "Which answer to the question is correct?",
                                                   dict(zip(keys, opts))),
                        gold(f"answer_{r['answerKey']}")))
    return rows


def arc(src, split_in, split_out):
    return [r for c in ("Easy", "Challenge")
            for r in mcq(f"{src}/arc/{c}-{split_in}.parquet", f"S4/arc-{c.lower()}", f"arc{c[0].lower()}", split_out)]


def stsb(src, split_in, split_out):
    rows = []
    for i, line in enumerate(gzip.open(f"{src}/stsb/{split_in}.jsonl.gz", "rt")):
        r = json.loads(line)
        s1, s2 = clean(r["sentence1"]), clean(r["sentence2"])
        if not s1 or not s2:
            continue
        dist = level_dist(r["score"], len(STSB_LEVELS))
        rows.append(rec("S4/stsb", split_out, f"stsb-{split_in}-{i}", {"sentence_1": s1, "sentence_2": s2},
                        "similarity", question("score", "How similar are the two sentences in meaning?",
                                               list(STSB_LEVELS)),
                        gold(max(dist, key=dist.get), dist), score_raw=r["score"]))
    return rows


def question_key(rec):
    """Normalized question: state text + instructions + sorted option texts."""
    q = next(iter(rec["questions"].values()))
    crit = q["criteria"] if isinstance(q["criteria"], dict) else {}
    text = (" ".join(rec["state"].values()) + " || " + q["instructions"] + " || "
            + " | ".join(sorted(crit.values())))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def dedupe(rows):
    """Keep the first record of each repeated question; drop every copy when their labels disagree.

    Returns (kept rows, records dropped as repeats, records dropped for conflicting labels).
    """
    groups = collections.defaultdict(list)
    for r in rows:
        groups[question_key(r)].append(r)
    keep, n_conflict = set(), 0
    for recs in groups.values():
        labels = {g["label"] for r in recs for g in r["gold"].values()}
        if len(labels) > 1:
            n_conflict += len(recs)
        else:
            keep.add(id(recs[0]))
    kept = [r for r in rows if id(r) in keep]
    return kept, len(rows) - len(kept) - n_conflict, n_conflict


def main(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(0)
    sets = {
        "train": piqa(src, "train", "train") + boolq(src, "train", "train", True, rng)
        + arc(src, "train", "train") + mcq(f"{src}/csqa/train.parquet", "S4/csqa", "csqa", "train")
        + stsb(src, "train", "train"),
        "test": piqa(src, "valid", "test") + boolq(src, "validation", "test", False, rng)
        + arc(src, "test", "test") + mcq(f"{src}/csqa/validation.parquet", "S4/csqa", "csqa", "test")
        + stsb(src, "test", "test"),
    }
    stats = {}
    for name in ("test", "train"):
        sets[name], stats[f"{name}_dropped_duplicates"], stats[f"{name}_dropped_conflicting"] = \
            dedupe(sets[name])
    test_keys = {question_key(r) for r in sets["test"]}
    n_train = len(sets["train"])
    sets["train"] = [r for r in sets["train"] if question_key(r) not in test_keys]
    stats["train_dropped_in_test"] = n_train - len(sets["train"])
    for name, rows in sets.items():
        rng.shuffle(rows)
        with open(f"{out_dir}/decisions_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(dumps(r) + "\n")
        stats[name] = dict(collections.Counter(r["source"] for r in rows))
    with open(f"{out_dir}/stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
