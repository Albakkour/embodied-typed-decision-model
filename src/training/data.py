"""Load typed-decision JSONL files from all streams and turn them into batches.

Records follow the shared schema (see CLAUDE.md of the data repo), v1 (one
question per line) or v2 (src/data/decision_v2.py, several questions per
line, flattened here into one example per question). Images are
written as "<prefix>:<relative path>" and resolved through `image_roots` in
the config. Records whose image is not available locally (e.g. EB-ALFRED
images still inside the remote zip, RoboVQA videos) are skipped or kept as
text-only, depending on `missing_image`.

Splits: records marked "test" stay in test. Train records are split into
train/val by a hash of their group key (source + eval_set + episode), so the
windows of one episode never end up on both sides. Records without a split
field are hashed into train/val/test the same way.
"""
import collections
import fnmatch
import hashlib
import json
import os
import random

from PIL import Image

from ..data.decision_v2 import flatten, is_v2
from .prompting import candidate_labels, chat_messages, score_value, shuffle_options, target_distribution

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


def group_key(record):
    """Unit that stays in one split. `group` (scripts/dedupe_frames.py) joins episodes that share
    identical frames and replaces eval_set and episode when present."""
    parts = [record.get("source", "")]
    for key in (("group",) if record.get("group") is not None else ("eval_set", "episode")):
        if record.get(key) is not None:
            parts.append(str(record[key]))
    if len(parts) == 1:
        parts.append(str(record.get("id") or record["question"]))
    return "/".join(parts)


def hash_bucket(key, n=1000):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % n


def assign_split(record, val_fraction, test_fraction):
    split = record.get("split")
    if split == "test":
        return "test"
    bucket = hash_bucket(group_key(record)) / 1000.0
    if split is None and bucket < test_fraction:
        return "test"
    if bucket >= 1.0 - val_fraction:
        return "val"
    return "train"


class ImageResolver:
    def __init__(self, root, image_roots):
        self.root = root
        self.image_roots = {k: os.path.join(root, v) for k, v in (image_roots or {}).items()}

    def paths(self, ref):
        """Absolute paths of an image reference or a list of them; None if any cannot be used."""
        refs = ref if isinstance(ref, list) else [ref]
        out = [self.path(r) for r in refs]
        return None if any(p is None for p in out) else out

    def path(self, ref):
        """Absolute path of an image reference, or None if it cannot be used."""
        if not isinstance(ref, str) or ":" not in ref:
            return None
        prefix, rel = ref.split(":", 1)
        base = self.image_roots.get(prefix)
        if base is None or not rel.lower().endswith(IMAGE_SUFFIXES):
            return None
        path = os.path.join(base, rel)
        return path if os.path.exists(path) else None


def drop_by_answer(raw, recs, rules):
    """True if a downsample_next_action rule drops this record (deterministic per record id)."""
    gold = next((r.get("answer") for r in recs if r.get("question_name") == "next_action"), None)
    for rule in rules:
        if gold == rule["answer"] and fnmatch.fnmatch(raw.get("source", ""), rule["source"]):
            return hash_bucket(f"downsample/{raw.get('id')}") >= rule["keep"] * 1000
    return False


def load_splits(cfg):
    """Return ({split: [record, ...]}, stats). Each record gets `_stream`, `_image_paths` (list) and `_image_path` (the first)."""
    # Relative roots are taken from the repository root; $VARS are expanded.
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    root = os.path.join(repo_root, os.path.expanduser(os.path.expandvars(cfg["root"])))
    resolver = ImageResolver(root, cfg.get("image_roots"))
    missing = cfg.get("missing_image", "skip")
    limit = cfg.get("max_records_per_file")
    # v2 only: "<source>/<family>" glob patterns of questions left out of every split,
    # e.g. families that fail the text-only shortcut rule (docs/schema_v2.md).
    exclude = cfg.get("exclude_questions") or []
    # v2 only: {"<source glob>": [state field, ...]} removed from the prompt, e.g. the
    # action history where it gives the answer away (docs/schema_v2.md, section 7).
    hide = cfg.get("hide_state_fields") or {}
    # v2 only: [{"source": glob, "answer": next_action gold, "keep": fraction}]: keeps that fraction of the
    # non-test records (all their questions) whose next_action gold matches, chosen by a hash of the record id,
    # e.g. fewer "move_up" labels from the DAgger rounds. Test records are never dropped.
    downsample = cfg.get("downsample_next_action") or []
    splits = {"train": [], "val": [], "test": []}
    stats = collections.Counter()
    for stream, spec in cfg["streams"].items():
        for rel in spec["files"]:
            path = os.path.join(root, rel)
            if not os.path.exists(path):
                stats[f"missing_file:{rel}"] += 1
                continue
            with open(path) as f:
                for n, line in enumerate(f):
                    if limit and n >= limit:
                        break
                    raw = json.loads(line)
                    image_paths = resolver.paths(raw["image"]) if raw.get("image") else []
                    if raw.get("image") and image_paths is None:
                        stats[f"{stream}:image_unavailable"] += 1
                        if missing == "skip":
                            continue
                    recs = flatten(raw) if is_v2(raw) else [raw]
                    if downsample and raw.get("split") != "test" and drop_by_answer(raw, recs, downsample):
                        stats[f"{stream}:downsampled"] += 1
                        continue
                    for rec in recs:
                        if rec.get("family") and any(
                                fnmatch.fnmatch(f"{rec['source']}/{rec['family']}", p) for p in exclude):
                            stats[f"{stream}:excluded:{rec['source']}/{rec['family']}"] += 1
                            continue
                        hidden = {f for pat, fields in hide.items()
                                  if fnmatch.fnmatch(rec["source"], pat) for f in fields}
                        if hidden and rec.get("state_fields"):
                            rec["state_fields"] = {k: v for k, v in rec["state_fields"].items()
                                                   if k not in hidden}
                        rec["_stream"] = stream
                        rec["_image_paths"] = image_paths or []
                        rec["_image_path"] = image_paths[0] if image_paths else None  # first image (reports)
                        try:
                            candidate_labels(rec)
                            target_distribution(rec)
                        except (ValueError, KeyError) as e:
                            stats[f"{stream}:invalid"] += 1
                            stats.setdefault(f"{stream}:invalid_example", str(e)[:200])
                            continue
                        split = assign_split(rec, cfg.get("val_fraction", 0.05),
                                             cfg.get("test_fraction", 0.1))
                        splits[split].append(rec)
                        stats[f"{stream}:{split}:{rec['qtype']}"] += 1
    return splits, dict(stats)


def stream_weights(records, weights):
    """Per-record sampling weight so that each stream gets its configured share."""
    counts = collections.Counter(r["_stream"] for r in records)
    total = sum(weights.get(s, 0.0) for s in counts)
    if total <= 0:
        raise ValueError("all stream weights are zero")
    return [weights.get(r["_stream"], 0.0) / total / counts[r["_stream"]] for r in records]


class DecisionDataset:
    def __init__(self, records, shuffle_choice_options=False, seed=0):
        self.records = records
        self.shuffle = shuffle_choice_options
        self.seed = seed
        self.rng = None

    def __len__(self):
        return len(self.records)

    def _rng(self):
        # One generator per DataLoader worker: a generator created in __init__ would be
        # copied into every worker, which would then draw the same option orders.
        if self.rng is None:
            import torch

            info = torch.utils.data.get_worker_info()
            self.rng = random.Random(self.seed if info is None else f"{self.seed}:{info.seed}")
        return self.rng

    def __getitem__(self, i):
        rec = self.records[i]
        if self.shuffle:
            rec = shuffle_options(rec, self._rng())
        paths = rec.get("_image_paths")
        if paths is None:  # records built outside load_splits
            paths = [rec["_image_path"]] if rec.get("_image_path") else []
        return rec, [Image.open(p).convert("RGB") for p in paths]


class DecisionCollator:
    """Builds model inputs plus the candidate token ids and soft targets."""

    def __init__(self, processor, label_token_ids, include_state=True, max_length=None):
        self.processor = processor
        self.label_token_ids = label_token_ids  # label string -> token id
        self.include_state = include_state
        self.max_length = max_length

    def __call__(self, items):
        import torch

        texts, images, cand, targets, metas = [], [], [], [], []
        for rec, imgs in items:
            messages = chat_messages(rec, len(imgs), self.include_state)
            texts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            images.extend(imgs)  # flat list, in placeholder order across the batch
            cand.append([self.label_token_ids[lab] for lab in candidate_labels(rec)])
            targets.append(target_distribution(rec))
            meta = {k: rec.get(k) for k in ("id", "source", "qtype", "answer", "question_name", "_stream")}
            if rec["qtype"] == "score":
                meta["score_value"] = score_value(rec)
            metas.append(meta)
        # No truncation: the tokenizer cuts on the right, which would drop the decision token
        # (and with an image, break the image-token count). Over-long rows fail loudly instead.
        enc = self.processor(text=texts, images=images or None, padding=True, return_tensors="pt")
        if self.max_length and enc["input_ids"].shape[1] > self.max_length:
            lengths = enc["attention_mask"].sum(1).tolist()
            too_long = [(m["id"], n) for m, n in zip(metas, lengths) if n > self.max_length]
            raise ValueError(f"prompt longer than data.max_length={self.max_length}: {too_long}")
        k = max(len(c) for c in cand)
        cand_ids = torch.zeros(len(items), k, dtype=torch.long)
        cand_mask = torch.zeros(len(items), k, dtype=torch.bool)
        target = torch.zeros(len(items), k, dtype=torch.float32)
        for i, (c, t) in enumerate(zip(cand, targets)):
            cand_ids[i, :len(c)] = torch.tensor(c)
            cand_mask[i, :len(c)] = True
            target[i, :len(t)] = torch.tensor(t)
        enc["cand_ids"], enc["cand_mask"], enc["target"] = cand_ids, cand_mask, target
        return enc, metas
