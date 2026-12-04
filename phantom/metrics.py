"""Our own metrics. The organisers' evaluate.py was not available."""
import numpy as np
from .rank import morning, top


def evaluate(score, truth, first, last, budget=20):
    per_day, hits, listed, total = [], 0, 0, 0
    for t in range(first, last):
        idx, ok = top(score[:, :, t], budget)
        h = (np.take_along_axis(truth[:, :, t], idx, 1) & ok).sum(1)
        per_day.extend(h / budget)  # empty slots count as misses
        hits += h.sum()
        listed += ok.sum()
        total += truth[:, :, t].sum()
    return {"precision_at_20": float(np.mean(per_day)), "precision_listed": float(hits / max(listed, 1)),
            "recall": float(hits / max(total, 1)), "avg_listed": listed / ((last - first) * score.shape[0])}


def baselines(panel, res, seed=0):
    days = morning(res["days"])
    noise = np.random.default_rng(seed).random(days.shape, dtype=np.float32)
    # trailing 56-day mean rate x streak length: a simple rate-aware rule without our demand model
    y = np.nan_to_num(panel.units)
    c = np.concatenate([np.zeros(y.shape[:2] + (1,)), np.cumsum(y, 2, dtype=np.float64)], 2)
    T = y.shape[2]
    end = np.maximum(np.arange(T)[None, None, :] - days.astype(int), 0)  # window ends before the streak
    start = np.maximum(end - 56, 0)
    rate = (np.take_along_axis(c, end, 2) - np.take_along_axis(c, start, 2)) / np.maximum(end - start, 1)
    return {"B1 fixed N=7, unordered": np.where(days >= 7, 1 + noise, 0),
            "B2 longest zero streak": np.where(days > 0, days + noise * 0.5, 0),
            "B3 trailing rate x streak": (rate * days).astype(np.float32)}


def calibration(odds, truth, first, last):
    p = odds[:, :, first:last] / (1 + odds[:, :, first:last])
    t = truth[:, :, first:last]
    out = []
    for lo, hi in ((0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
        sel = (p >= lo) & (p < hi)
        out.append((f"{lo:.1f}-{min(hi, 1):.1f}", int(sel.sum()), float(t[sel].mean()) if sel.any() else None))
    return out
