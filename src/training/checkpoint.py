"""Checkpoint bookkeeping for long runs: resume after a crash or a job time limit.

A checkpoint is a folder `checkpoint-<step>/` with the LoRA adapter (PEFT format)
plus `trainer_state.pt` (optimizer, scheduler, grad scaler, step, best metric,
RNG states). A folder without `trainer_state.pt` is incomplete (the job died
while writing it) and is never resumed from. `best/` holds a copy of the
adapter with the lowest validation score.
"""
import json
import re
import shutil
from pathlib import Path

CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
STATE_FILE = "trainer_state.pt"


def list_checkpoints(out_dir):
    """Complete checkpoints in `out_dir`, sorted by step: [(step, path), ...]."""
    out = []
    for p in Path(out_dir).glob("checkpoint-*"):
        m = CKPT_RE.match(p.name)
        if m and p.is_dir() and (p / STATE_FILE).exists():
            out.append((int(m.group(1)), p))
    return sorted(out)


def resolve_resume(out_dir, resume):
    """`resume` is 'auto' (latest complete checkpoint, if any), 'none' or a checkpoint path."""
    if resume in (None, "", "none"):
        return None
    if resume == "auto":
        ckpts = list_checkpoints(out_dir)
        return ckpts[-1][1] if ckpts else None
    path = Path(resume)
    if not (path / STATE_FILE).exists():
        raise FileNotFoundError(f"{path} has no {STATE_FILE}; not a complete checkpoint")
    return path


def prune_checkpoints(out_dir, keep_last):
    """Delete all but the `keep_last` most recent complete checkpoints (0 or None keeps all)."""
    if not keep_last:
        return []
    removed = []
    for _, path in list_checkpoints(out_dir)[:-keep_last]:
        shutil.rmtree(path)
        removed.append(path.name)
    return removed


def validation_score(metrics):
    """One number to pick the best checkpoint: mean NLL over the question types (lower is better).

    `metrics` is evaluation.report() output; only the '<qtype>/ALL' entries are used, so a
    question type with many records does not dominate the other ones.
    """
    nlls = [m["nll"] for name, m in metrics.items() if name.endswith("/ALL")]
    return float(sum(nlls) / len(nlls)) if nlls else float("inf")


def save_best(adapter_dir, out_dir, step, score, metrics):
    best = Path(out_dir) / "best"
    tmp = Path(out_dir) / "best.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(adapter_dir, tmp, ignore=shutil.ignore_patterns(STATE_FILE))
    with open(tmp / "best.json", "w") as f:
        json.dump({"step": step, "val_score": score, "val": metrics}, f, indent=1)
    if best.exists():
        shutil.rmtree(best)
    tmp.rename(best)
