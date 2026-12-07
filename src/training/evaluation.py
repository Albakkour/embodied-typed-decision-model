"""Collect decision logits over a split and report metrics, before and after calibration."""
import collections

import numpy as np
import torch

from .calibration import fit_temperature, softmax
from .metrics import score_errors, summarize
from .model import decision_logits


def to_device(batch, device):
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


@torch.no_grad()
def collect_logits(model, loader, device, autocast_dtype=None, max_batches=None):
    """Return one dict per question: metadata, candidate logits and target index."""
    model.eval()
    rows = []
    for b, (batch, metas) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            logits = decision_logits(model, batch)
        for i, meta in enumerate(metas):
            k = int(batch["cand_mask"][i].sum())
            target = batch["target"][i, :k].cpu().numpy()
            rows.append(dict(meta, logits=logits[i, :k].cpu().tolist(),
                             target_index=int(np.argmax(target))))
    return rows


def fit_temperatures(rows):
    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r["qtype"]].append(r)
    return {q: fit_temperature([r["logits"] for r in rs], [r["target_index"] for r in rs])
            for q, rs in by_type.items()}


def report(rows, temperatures=None):
    """Metrics per (stream, source, qtype) and per qtype; temperatures map qtype -> T."""
    temperatures = temperatures or {}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[f"{r['qtype']}/{r['source']}"].append(r)
        groups[f"{r['qtype']}/ALL"].append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        t = temperatures.get(rs[0]["qtype"], 1.0)
        probs = [softmax(r["logits"], t) for r in rs]
        stats = summarize(probs, [r["target_index"] for r in rs])
        if rs[0]["qtype"] == "score":
            # Accuracy here means hitting the nearest bin; MAE is the real metric.
            # v1 uses 10 bins, v2 a per-question number of levels: centers follow len(probs).
            stats.update(score_errors(probs, [r["score_value"] for r in rs]))
        out[name] = stats
    return out
