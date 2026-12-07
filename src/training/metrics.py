"""Metrics over predicted distributions: accuracy, NLL, Brier and ECE.

Inputs are per-question probability vectors over the candidate labels and
the index of the correct label. Questions may have different numbers of
candidates (e.g. 2 for noul, 4 or 5 for choice), so everything works on lists.
"""
import numpy as np


def summarize(probs, targets, n_bins=15):
    """probs: list of 1-D arrays; targets: list of int (index of the correct label)."""
    if not probs:
        return {"n": 0}
    conf = np.array([float(np.max(p)) for p in probs])
    pred = np.array([int(np.argmax(p)) for p in probs])
    targets = np.asarray(targets)
    correct = (pred == targets).astype(float)
    p_true = np.array([float(p[t]) for p, t in zip(probs, targets)])
    brier = np.array([float(np.sum((p - np.eye(len(p))[t]) ** 2)) for p, t in zip(probs, targets)])
    return {
        "n": int(len(probs)),
        "accuracy": float(correct.mean()),
        "nll": float(-np.log(np.clip(p_true, 1e-12, 1.0)).mean()),
        "brier": float(brier.mean()),
        "ece": expected_calibration_error(conf, correct, n_bins),
        "mean_confidence": float(conf.mean()),
    }


def expected_calibration_error(confidence, correct, n_bins=15):
    """Top-label ECE with equal-width bins (Guo et al., 2017)."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def score_errors(probs, values, centers=None):
    """Mean absolute error of the expected value for Score questions.

    Bin/level centers are spread evenly over [0, 1]; when `centers` is None
    they are derived from each probability vector's length, so questions
    with different numbers of levels can be mixed.
    """
    pred = np.array([float(np.dot(p, np.asarray(centers) if centers is not None
                                  else np.linspace(0.0, 1.0, len(p)))) for p in probs])
    return {"n": int(len(pred)), "mae": float(np.abs(pred - np.asarray(values, dtype=float)).mean())}
