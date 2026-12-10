"""Convert ERQA (Embodied Reasoning QA, Gemini Robotics, arXiv 2503.20020) into schema v2 (evaluation only).

ERQA has 400 multiple-choice questions with one or more images, answers A-D. Each becomes one v2 record
with one choice question; the record is test-only and never trained on.

  instructions  the question text up to "Choices:" (verbatim, including any inline option list)
  criteria      {letter: option text}, parsed from the "Choices:" part (2-4 options; empty options, which
                occur in two questions, become "(empty option X)")
  gold          the ERQA answer letter
  image         one reference, or a list when the question has several images
  image_positions  ERQA's visual_indices (character offsets into the question) when an image is placed
                inside the text; images are stored sorted by offset, as ERQA's own harness places them
  source        "ERQA/<question type>", so reports break the accuracy down by type
  meta          question_type, n_images, index (position in the tfrecord)

Every "Please answer directly with only the letter..." (a few questions repeat it inside the text) is dropped: the EDAN70 prompt adds its own
instruction and reads the answer from the logits of the option letters.

Usage (TensorFlow environment):
    .venv/bin/python -I <repo>/scripts/convert_erqa.py data/erqa/erqa.tfrecord out/v2/eval/erqa
Writes <out>/decisions_test.jsonl and <out>/img/erqa_<index>_<k>.jpg; image prefix "erqa" -> <out>.
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.decision_v2 import dumps, gold, make_record, question  # noqa: E402

TRAILER_RE = re.compile(r"\s*Please answer directly with only the letter of the correct option and nothing else\.?")
OPTION_RE = re.compile(r"(?:^|(?<=\s))([A-H])[.):](?=\s|$)")
FALLBACK_RE = re.compile(r"(?:^|(?<=\s))A[):](?=\s)")  # "A: [638 481] B: ..." without "Choices:"


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "other"


def split_question(q):
    """(stem, {letter: option text}) of one ERQA question."""
    q = TRAILER_RE.sub("", q)
    idx = q.rfind("Choices:")
    if idx >= 0:
        stem, body = q[:idx], q[idx + len("Choices:"):]
    else:
        starts = list(FALLBACK_RE.finditer(q))
        if not starts:
            raise ValueError("no options found")
        stem, body = q[:starts[-1].start()], q[starts[-1].start():]
    # Accept only the letters A, B, C, ... in order, so "Arrow 1." or "frame 2." never start an option.
    marks, expected = [], "A"
    for m in OPTION_RE.finditer(body):
        if m.group(1) == expected:
            marks.append(m)
            expected = chr(ord(expected) + 1)
    options = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        text = re.sub(r"\s+", " ", body[m.end():end]).strip().rstrip(".").strip()
        options[m.group(1)] = text or f"(empty option {m.group(1)})"
    return stem.rstrip(), options


def main(tfrecord, out_dir):
    import tensorflow as tf

    out_dir = Path(out_dir)
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    features = {"answer": tf.io.FixedLenFeature([], tf.string),
                "image/encoded": tf.io.VarLenFeature(tf.string),
                "question_type": tf.io.VarLenFeature(tf.string),
                "visual_indices": tf.io.VarLenFeature(tf.int64),
                "question": tf.io.FixedLenFeature([], tf.string)}
    stats = collections.Counter()
    with open(out_dir / "decisions_test.jsonl", "w") as out:
        for index, raw in enumerate(tf.data.TFRecordDataset(tfrecord)):
            ex = tf.io.parse_single_example(raw, features)
            q = ex["question"].numpy().decode("utf-8")
            answer = ex["answer"].numpy().decode("utf-8").strip()
            images = list(tf.sparse.to_dense(ex["image/encoded"]).numpy())
            positions = [int(x) for x in tf.sparse.to_dense(ex["visual_indices"]).numpy()]
            qtypes = [x.decode("utf-8") for x in tf.sparse.to_dense(ex["question_type"]).numpy()]
            qtype = qtypes[0] if qtypes else "Other"

            first_trailer = TRAILER_RE.search(q)
            if first_trailer and positions and first_trailer.start() < max(positions):
                raise ValueError(f"question {index}: removed text before an image offset would shift it")
            stem, options = split_question(q)
            if len(options) < 2 or answer not in options:
                raise ValueError(f"question {index}: options {list(options)}, answer {answer!r}")
            if len(set(options.values())) != len(options):
                options = {k: f"{v} ({k})" for k, v in options.items()}
                stats["duplicate_option_text"] += 1
            lead = len(stem) - len(stem.lstrip())  # make_record strips the instructions
            if not positions:
                positions = [0] * len(images)
            if len(positions) != len(images):
                raise ValueError(f"question {index}: {len(images)} images, {len(positions)} visual_indices")
            order = sorted(range(len(images)), key=lambda i: positions[i])  # stable, as ERQA's harness
            refs = []
            for k, i in enumerate(order):
                data = bytes(images[i])
                ext = ".png" if data[:4] == b"\x89PNG" else ".jpg"
                rel = f"img/erqa_{index:03d}_{k}{ext}"
                (out_dir / rel).write_bytes(data)
                refs.append(f"erqa:{rel}")
            offsets = [max(0, positions[i] - lead) for i in order]
            inline = any(offsets)
            image = refs if (inline or len(refs) > 1) else refs[0]

            rec = make_record(
                source=f"ERQA/{slug(qtype)}", split="test", rec_id=f"erqa-{index:03d}", image=image,
                state={}, questions={"answer": question("choice", stem, options)},
                golds={"answer": gold(answer)},
                meta={"question_type": qtype, "n_images": len(refs), "index": index},
                image_positions=offsets if inline else None)
            out.write(dumps(rec) + "\n")
            stats["questions"] += 1
            stats[f"options_{len(options)}"] += 1
            stats[f"images_{'1' if len(refs) == 1 else '2+'}"] += 1
            stats["inline_images"] += inline
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
