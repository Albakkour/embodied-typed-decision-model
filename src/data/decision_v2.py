"""Decision record schema v2, aligned with System1-Arena (arXiv 2610.21244).

One JSON object per line. One record is one decision point (one image, one
state) that may hold several questions sharing that state:

    {"schema_version": "2.0", "source": "S2/bridge", "split": "train", "id": "...",
     "image": "<prefix>:<path>" | ["<prefix>:<path>", ...] | null,
     "image_positions": [int, ...],                           # optional, with an image list: character
                                                              # offsets into the instructions (0 = before)
     "state": {"task": "...", "gripper": "open", ...},       # named text fields shown to the model
     "state_vector": [..] | null,                             # numeric state, not rendered as text
     "questions": {name: {"type": "choice" | "noul" | "score",
                          "instructions": "...",
                          "criteria": {option_id: description} | [level, ...] | null}},
     "gold": {name: {"label": "...", "dist": {key: p} | null}},
     "meta": {...}}                                           # never shown to the model

Labels: choice -> an option id; noul -> "yes" / "no"; score -> a level index as
a string ("0" .. "n-1"). `dist` is an optional soft target over the same keys.

`flatten()` turns a record into one flat example per question, which is what
the training loader and the prompt builder consume. This module is pure
Python so that converters (TensorFlow env) and training (torch env) share it.
"""
import json
import re

SCHEMA_VERSION = "2.0"
QTYPES = ("choice", "noul", "score")
NOUL_LABELS = ("yes", "no")
MAX_OPTIONS = 10  # the decision token uses letters A..J (choice) and digits 0..9 (score)
GROUP_META_KEYS = ("episode", "eval_set", "step", "group")  # copied to the flat example (splits, reports)


def question(qtype, instructions, criteria=None):
    return {"type": qtype, "instructions": instructions.strip(), "criteria": criteria}


def gold(label, dist=None):
    return {"label": str(label), "dist": dist}


def make_record(source, split, rec_id, image, state, questions, golds, state_vector=None, meta=None,
                image_positions=None):
    """Build and validate one v2 record."""
    rec = {"schema_version": SCHEMA_VERSION, "source": source, "split": split, "id": rec_id,
           "image": image, "state": state, "state_vector": state_vector,
           "questions": questions, "gold": golds, "meta": meta or {}}
    if image_positions is not None:
        rec["image_positions"] = image_positions
    validate(rec)
    return rec


def _label_keys(q):
    if q["type"] == "choice":
        return list(q["criteria"])
    if q["type"] == "noul":
        return list(NOUL_LABELS)
    return [str(i) for i in range(len(q["criteria"]))]


def validate(rec):
    """Raise ValueError when the record breaks the schema."""
    rid = rec.get("id")
    for key in ("schema_version", "source", "split", "id", "image", "state", "questions", "gold"):
        if key not in rec:
            raise ValueError(f"{rid}: missing field {key!r}")
    if rec["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{rid}: schema_version {rec['schema_version']!r}")
    image = rec["image"]
    if not (image is None or isinstance(image, str)
            or (isinstance(image, list) and image and all(isinstance(i, str) for i in image))):
        raise ValueError(f"{rid}: image must be a reference, a non-empty list of them, or null")
    pos = rec.get("image_positions")
    if pos is not None and (not isinstance(image, list) or len(pos) != len(image)
                            or not all(isinstance(x, int) and x >= 0 for x in pos)):
        raise ValueError(f"{rid}: image_positions needs one offset >= 0 per image of an image list")
    if not isinstance(rec["state"], dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in rec["state"].items()):
        raise ValueError(f"{rid}: state must map field names to text")
    if not rec["questions"]:
        raise ValueError(f"{rid}: no questions")
    if set(rec["questions"]) != set(rec["gold"]):
        raise ValueError(f"{rid}: questions and gold have different names")
    for name, q in rec["questions"].items():
        qt = q.get("type")
        if qt not in QTYPES:
            raise ValueError(f"{rid}/{name}: unknown type {qt!r}")
        if not q.get("instructions"):
            raise ValueError(f"{rid}/{name}: empty instructions")
        crit = q.get("criteria")
        if qt == "choice":
            if not isinstance(crit, dict) or not 2 <= len(crit) <= MAX_OPTIONS:
                raise ValueError(f"{rid}/{name}: choice needs 2..{MAX_OPTIONS} criteria")
            if len(set(crit.values())) != len(crit):
                raise ValueError(f"{rid}/{name}: duplicate option descriptions")
        elif qt == "score":
            if not isinstance(crit, list) or not 2 <= len(crit) <= MAX_OPTIONS:
                raise ValueError(f"{rid}/{name}: score needs 2..{MAX_OPTIONS} levels")
        elif crit is not None:
            raise ValueError(f"{rid}/{name}: noul criteria must be null")
        keys = _label_keys(q)
        g = rec["gold"][name]
        if g.get("label") not in keys:
            raise ValueError(f"{rid}/{name}: label {g.get('label')!r} not in {keys}")
        dist = g.get("dist")
        if dist is not None:
            if set(dist) - set(keys) or abs(sum(dist.values()) - 1.0) > 1e-6:
                raise ValueError(f"{rid}/{name}: dist must be a distribution over {keys}")


def question_family(name):
    """Question name -> family: trailing index dropped, every should_<x> folded into 'should'."""
    if name.startswith("should_"):
        return "should"
    return re.sub(r"_\d+$", "", name)


def is_v2(rec):
    return str(rec.get("schema_version", "")).startswith("2")


def flatten(rec):
    """One flat example per question.

    Flat fields: id ("<record id>/<question name>"), record_id, question_name,
    source, split, image, state_fields, state_vector, qtype, question
    (= instructions), option_keys and options (choice: ids and descriptions;
    score: level indices and descriptions), answer (the gold label), dist,
    plus episode / eval_set / step / group from meta when present.
    """
    out = []
    meta = rec.get("meta") or {}
    for name, q in rec["questions"].items():
        g = rec["gold"][name]
        flat = {"id": f"{rec['id']}/{name}", "record_id": rec["id"], "question_name": name,
                "source": rec["source"], "split": rec.get("split"), "image": rec.get("image"),
                "state_fields": rec["state"], "state_vector": rec.get("state_vector"),
                "qtype": q["type"], "question": q["instructions"], "answer": g["label"],
                "dist": g.get("dist"), "family": question_family(name)}
        if rec.get("image_positions") is not None:
            flat["image_positions"] = rec["image_positions"]
        if q["type"] == "choice":
            flat["option_keys"] = list(q["criteria"])
            flat["options"] = list(q["criteria"].values())
        elif q["type"] == "score":
            flat["option_keys"] = [str(i) for i in range(len(q["criteria"]))]
            flat["options"] = list(q["criteria"])
        else:
            flat["option_keys"] = list(NOUL_LABELS)
            flat["options"] = list(NOUL_LABELS)
        for key in GROUP_META_KEYS:
            if meta.get(key) is not None:
                flat[key] = meta[key]
        out.append(flat)
    return out


def dumps(rec):
    return json.dumps(rec, ensure_ascii=False)


def level_dist(value, n_levels):
    """Two-hot distribution over levels 0..n-1 for a continuous value in [0, n-1]."""
    v = min(max(float(value), 0.0), n_levels - 1)
    lo = int(v)
    hi = min(lo + 1, n_levels - 1)
    dist = {str(lo): round(1.0 - (v - lo), 4)}
    if hi != lo and v - lo > 0:
        dist[str(hi)] = round(v - lo, 4)
        dist[str(lo)] = round(1.0 - dist[str(hi)], 4)
    return dist
