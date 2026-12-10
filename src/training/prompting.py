"""Prompt layout and answer labels for typed decisions.

Every question is answered at ONE decision token: the first token the
assistant would generate. Only the logits of the candidate label tokens are
read there and renormalized, so the model returns a probability distribution
over the typed answers instead of free text.

    choice  options are lettered A, B, C, ...; candidates = the letters.
    noul    candidates = "yes", "no".
    score   the value in [0, 1] is discretized into SCORE_BINS digit labels
            "0".."9"; the prediction is the expected value over the bins.
            Provisional: the group has not yet fixed how Score is read out.

Schema v2 records (src/data/decision_v2.py) are flattened into one example
per question before they get here. A flat v2 example carries `option_keys`
and `state_fields`:

    choice  options are the criteria descriptions, lettered A, B, ...
    noul    as above.
    score   options are the ordered level descriptions; candidates are the
            level digits "0" .. str(n-1), listed in the prompt.
    state   every field is rendered as "Field name: text" before the question.
    target  the gold `dist` when present, otherwise one-hot on the label.

This module is pure Python (no torch) so it can be unit-tested cheaply.
"""
import math

CHOICE_LABELS = "ABCDEFGHIJ"
NOUL_LABELS = ("yes", "no")
SCORE_BINS = 10
SCORE_LABELS = tuple(str(i) for i in range(SCORE_BINS))

CHOICE_INSTRUCTION = "Answer with the letter of the correct option."
NOUL_INSTRUCTION = "Answer yes or no."
SCORE_INSTRUCTION = (f"Answer with one digit from 0 (lowest) to {SCORE_BINS - 1} (highest).")
SCORE_LEVEL_INSTRUCTION = "Answer with the number of the level."


def is_flat_v2(record):
    return "option_keys" in record


def candidate_labels(record):
    """Label strings the decision token is restricted to, in option order."""
    qtype = record["qtype"]
    if qtype == "score" and is_flat_v2(record):
        n = len(record["option_keys"])
        if n > SCORE_BINS:
            raise ValueError(f"{record.get('id')}: {n} score levels, at most {SCORE_BINS} supported")
        return [str(i) for i in range(n)]
    if qtype == "choice":
        n = len(record["options"])
        if n > len(CHOICE_LABELS):
            raise ValueError(f"{record.get('id')}: {n} options, at most {len(CHOICE_LABELS)} supported")
        return list(CHOICE_LABELS[:n])
    if qtype == "noul":
        return list(NOUL_LABELS)
    if qtype == "score":
        return list(SCORE_LABELS)
    raise ValueError(f"unknown qtype {qtype!r}")


def score_bin_centers():
    return [i / (SCORE_BINS - 1) for i in range(SCORE_BINS)]


def score_target(value):
    """Soft target over the bins: linear split between the two nearest centers."""
    v = min(max(float(value), 0.0), 1.0) * (SCORE_BINS - 1)
    lo = int(math.floor(v))
    hi = min(lo + 1, SCORE_BINS - 1)
    target = [0.0] * SCORE_BINS
    target[lo] += 1.0 - (v - lo)
    target[hi] += v - lo
    return target


def _v2_target(record):
    keys = record["option_keys"]
    dist = record.get("dist")
    if dist:
        unknown = set(dist) - set(keys)
        if unknown:
            raise ValueError(f"{record.get('id')}: dist keys {sorted(unknown)} not in options")
        target = [float(dist.get(k, 0.0)) for k in keys]
        total = sum(target)
        return [t / total for t in target]
    if record["answer"] not in keys:
        raise ValueError(f"{record.get('id')}: label {record['answer']!r} not in {keys}")
    return [1.0 if k == record["answer"] else 0.0 for k in keys]


def target_distribution(record):
    """Training target over candidate_labels(record), as a list of probabilities."""
    if is_flat_v2(record):
        return _v2_target(record)
    qtype = record["qtype"]
    if qtype == "choice":
        target = [0.0] * len(record["options"])
        target[record["options"].index(record["answer"])] = 1.0
        return target
    if qtype == "noul":
        answer = str(record["answer"]).strip().lower()
        if answer not in NOUL_LABELS:
            raise ValueError(f"{record.get('id')}: noul answer {record['answer']!r}")
        return [1.0 if lab == answer else 0.0 for lab in NOUL_LABELS]
    if qtype == "score":
        return score_target(record["answer"])
    raise ValueError(f"unknown qtype {qtype!r}")


def score_value(record):
    """Gold Score value in [0, 1] (for MAE), from a v1 answer or a v2 level/dist."""
    if not is_flat_v2(record):
        return float(record["answer"])
    n = len(record["option_keys"])
    target = _v2_target(record)
    return sum(i * p for i, p in enumerate(target)) / (n - 1)


def field_title(name):
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def format_state_fields(fields):
    return "\n".join(f"{field_title(k)}: {v.strip()}" for k, v in fields.items() if v and v.strip())


def format_state(state, digits=3):
    if state is None:
        return None
    # The state layout still differs per source (e.g. RT-1 stores a quaternion),
    # so it is given as plain numbers until the shared layout is applied in S2.
    return "Robot state: [" + ", ".join(f"{float(x):.{digits}f}" for x in state) + "]"


def prompt_parts(record, include_state=True):
    """(head, question, tail): the lines before the question, the question text, the lines after."""
    head = []
    v2 = is_flat_v2(record)
    if v2 and record.get("state_fields"):
        head.append(format_state_fields(record["state_fields"]))
    if include_state:
        state = format_state(record.get("state_vector") if v2 else record.get("state"))
        if state:
            head.append(state)
    tail = []
    qtype = record["qtype"]
    if qtype == "score" and v2:
        tail.append("Levels:\n" + "\n".join(f"{i}. {lvl}" for i, lvl in enumerate(record["options"])))
        tail.append(SCORE_LEVEL_INSTRUCTION)
    elif qtype == "choice":
        tail.append("Options:\n" + "\n".join(
            f"{lab}. {opt}" for lab, opt in zip(CHOICE_LABELS, record["options"])))
        tail.append(CHOICE_INSTRUCTION)
    elif qtype == "noul":
        tail.append(NOUL_INSTRUCTION)
    elif qtype == "score":
        tail.append(SCORE_INSTRUCTION)
    else:
        raise ValueError(f"unknown qtype {qtype!r}")
    return head, record["question"].strip(), tail


def prompt_text(record, include_state=True):
    """User-turn text (without the image placeholders) for one record."""
    head, question, tail = prompt_parts(record, include_state)
    return "\n".join(head + [question] + tail)


def chat_messages(record, n_images, include_state=True):
    """Messages in the Hugging Face multimodal chat format.

    n_images (an int, or a bool for zero / one image) placeholders go before the text, unless the
    record has `image_positions` (character offsets into the question, as in ERQA's
    visual_indices): then each image is placed at its offset and the question is cut there.
    """
    n = int(n_images)
    positions = record.get("image_positions")
    if n == 0 or not positions or not any(positions):
        content = [{"type": "image"}] * n
        content.append({"type": "text", "text": prompt_text(record, include_state)})
        return [{"role": "user", "content": content}]
    if len(positions) != n:
        raise ValueError(f"{record.get('id')}: {n} images but {len(positions)} image_positions")
    head, question, tail = prompt_parts(record, include_state)
    content, text, last = [], "\n".join(head + [""]) if head else "", 0
    for pos in sorted(positions):
        pos = min(pos, len(question))
        text += question[last:pos]
        if text:
            content.append({"type": "text", "text": text})
        content.append({"type": "image"})
        text, last = "", pos
    content.append({"type": "text", "text": "\n".join([text + question[last:]] + tail)})
    return [{"role": "user", "content": content}]


def shuffle_options(record, rng):
    """Copy of a choice record with its options in a new random order."""
    if record["qtype"] != "choice":
        return record
    if is_flat_v2(record):
        pairs = list(zip(record["option_keys"], record["options"]))
        rng.shuffle(pairs)
        return dict(record, option_keys=[k for k, _ in pairs], options=[o for _, o in pairs])
    options = list(record["options"])
    rng.shuffle(options)
    return dict(record, options=options)
