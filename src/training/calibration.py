"""Temperature scaling (Guo et al., 2017) on the restricted decision logits.

One temperature per question type is fitted on the validation split by
minimizing NLL, then applied to the test logits before reporting metrics.
"""
import numpy as np


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def nll(logits_list, targets, temperature):
    total = 0.0
    for logits, t in zip(logits_list, targets):
        z = np.asarray(logits, dtype=np.float64) / temperature
        m = z.max()
        total += -(z[t] - m - np.log(np.exp(z - m).sum()))
    return total / max(len(targets), 1)


def fit_temperature(logits_list, targets, lo=0.05, hi=20.0, iters=80):
    """Golden-section search on log T; NLL is unimodal in T for fixed logits."""
    if not targets:
        return 1.0
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(logits_list, targets, np.exp(c)), nll(logits_list, targets, np.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(logits_list, targets, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(logits_list, targets, np.exp(d))
    return float(np.exp((a + b) / 2))
