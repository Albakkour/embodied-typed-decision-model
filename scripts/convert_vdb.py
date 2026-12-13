"""Convert VisualDecisionBench-Image (Valen-Team, 2026) into schema v2 (evaluation only).

VisualDecisionBench (https://huggingface.co/datasets/Valen-Team/VisualDecisionBench) groups typed questions
under shared visual states. The image subset has 1,402 states and 2,000 questions: 1,200 choice, 400 noul and
400 score. Its official accuracy uses hard labels only (1,700 questions). The 300 AVA aesthetics score
questions have soft human-rating targets and are not part of that denominator.

Mapping, one v2 record per VisualDecisionBench state (questions of a state stay together):
  image         "vdb:<asset path>", resolved against the dataset root (prefix vdb -> --dataset-root)
  state         {"instruction": <the state's text>} ("Answer each question using only the visible image.")
  questions     the native question ids (q0, q1, ...); instructions verbatim (a noul rubric, if any, is
                appended to them, as Valen's harness does); choice criteria keep their ids and order;
                score levels keep their order
  gold          label = argmax of the target distribution (noul true/false -> yes/no); dist = the full
                distribution for soft targets only
  source        "VDB-Image/<upstream source>" for hard-label questions and "VDB-Image-soft/<source>" for
                soft-label ones, so per-source reports never mix them into the accuracy
  meta          benchmark_record_id, upstream source, hard_label per question

The EDAN70 decision token reads letters A..J and digits 0..9, so at most 10 options or levels fit. Questions
with more (16 choice questions with 12 options and 3 TallyQA score questions with 11 levels) are left out and
listed in <out>/excluded.jsonl; scripts/score_vdb.py counts them as wrong in its strict accuracy.

Usage (any Python 3 environment; the dataset is downloaded and unpacked first):
    hf download Valen-Team/VisualDecisionBench --repo-type dataset --local-dir data/VisualDecisionBench
    python data/VisualDecisionBench/unpack_assets.py
    .venv/bin/python -I scripts/convert_vdb.py data/VisualDecisionBench out/v2/eval/vdb_image
Writes <out>/decisions_test.jsonl, <out>/excluded.jsonl and <out>/stats.json.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import MAX_OPTIONS, dumps, gold, make_record, question  # noqa: E402

SUBSET = "visualdecisionbench_image"
NOUL_MAP = {"true": "yes", "false": "no"}


def state_parts(state):
    """(text, [image urls]) of a native state: one user message with text and image_url items."""
    if isinstance(state, str):
        return state, []
    texts, urls = [], []
    for message in state["messages"]:
        content = message["content"]
        if isinstance(content, str):
            texts.append(content)
            continue
        for item in content:
            if item["type"] == "text":
                texts.append(item["text"])
            elif item["type"] == "image_url":
                urls.append(item["image_url"]["url"])
            else:
                raise ValueError(f"unsupported state item {item['type']!r}")
    return "\n".join(t.strip() for t in texts if t.strip()), urls


def convert_question(q, target):
    """(v2 question, v2 gold, hard_label) or raise ValueError when it does not fit the decision token."""
    kind, probs = q["type"], target["probabilities"]
    instructions = q["instructions"]
    if kind == "noul":
        crit = q.get("criteria")
        if crit:  # Valen folds a noul rubric into the text (valen/data/schema.py, fold_noul_criteria)
            instructions += f"\nTrue criterion: {crit['true']}\nFalse criterion: {crit['false']}"
        keys, criteria = ["true", "false"], None
    elif kind == "choice":
        keys, criteria = list(q["criteria"]), dict(q["criteria"])
    elif kind == "score":
        criteria = list(q["criteria"])
        keys = [str(i) for i in range(len(criteria))]
    else:
        raise ValueError(f"unsupported question type {kind!r}")
    if len(keys) > MAX_OPTIONS:
        raise ValueError(f"{len(keys)} {'levels' if kind == 'score' else 'options'} (max {MAX_OPTIONS})")
    if set(probs) != set(keys):
        raise ValueError(f"target keys {sorted(probs)} differ from {keys}")
    best = max(keys, key=lambda k: probs[k])  # first maximum, in option order
    hard = max(probs.values()) == 1.0
    if kind == "noul":
        label = NOUL_MAP[best]
        dist = None if hard else {NOUL_MAP[k]: float(v) for k, v in probs.items()}
    else:
        label = best
        dist = None if hard else {k: float(probs[k]) for k in keys}
    return question(kind, instructions, criteria), gold(label, dist), hard


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_root", help="VisualDecisionBench folder (holds visualdecisionbench_image.jsonl)")
    parser.add_argument("out_dir")
    parser.add_argument("--no-check-images", action="store_true", help="do not require the unpacked assets")
    args = parser.parse_args()
    root, out_dir = Path(args.dataset_root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = collections.Counter()
    excluded = []
    with open(root / f"{SUBSET}.jsonl", encoding="utf-8") as src, \
            open(out_dir / "decisions_test.jsonl", "w", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            native = json.loads(line)
            meta = native.get("meta", {})
            rec_id = meta["benchmark_record_id"]
            upstream = meta.get("source", "unknown")
            text, urls = state_parts(native["request"]["state"])
            if len(urls) != 1:
                raise ValueError(f"{rec_id}: expected one image, got {len(urls)}")
            if not args.no_check_images and not (root / urls[0]).is_file():
                raise FileNotFoundError(f"{rec_id}: {root / urls[0]} (run unpack_assets.py first)")
            stats["states"] += 1
            questions, golds, hard_labels = {}, {}, {}
            for qid, q in native["request"]["questions"].items():
                stats[f"questions_{q['type']}"] += 1
                try:
                    v2q, v2g, hard = convert_question(q, native["targets"][qid])
                except ValueError as exc:
                    probs = native["targets"][qid]["probabilities"]
                    excluded.append({"record_id": rec_id, "qid": qid, "type": q["type"], "source": upstream,
                                     "hard_label": max(probs.values()) == 1.0, "reason": str(exc)})
                    stats[f"excluded_{q['type']}"] += 1
                    continue
                questions[qid], golds[qid], hard_labels[qid] = v2q, v2g, hard
                stats[f"hard_{q['type']}" if hard else f"soft_{q['type']}"] += 1
            if not questions:
                stats["states_without_questions"] += 1
                continue
            meta_out = {"benchmark_record_id": rec_id, "upstream_source": upstream, "hard_label": hard_labels,
                        "domain": meta.get("domain")}
            state = {"instruction": text} if text else {}
            # Hard and soft questions of one state go to separate records, so each carries one source.
            for hard in (True, False):
                names = [n for n in questions if hard_labels[n] == hard]
                if not names:
                    continue
                prefix = "VDB-Image" if hard else "VDB-Image-soft"
                rec = make_record(
                    source=f"{prefix}/{upstream}", split="test",
                    rec_id=f"vdb-image-{rec_id}" + ("" if hard else "-soft"), image=f"vdb:{urls[0]}",
                    state=state, questions={n: questions[n] for n in names},
                    golds={n: golds[n] for n in names}, meta=meta_out)
                out.write(dumps(rec) + "\n")
                stats["records"] += 1
    with open(out_dir / "excluded.jsonl", "w", encoding="utf-8") as f:
        for row in excluded:
            f.write(json.dumps(row) + "\n")
    stats = dict(sorted(stats.items()))
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
