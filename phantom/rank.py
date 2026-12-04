"""Top-N per store. The list for day t uses information up to day t-1."""
import numpy as np
import pandas as pd
from .score import implied_n


def morning(state):
    """Shift a state array by one day so column t holds what was known at the start of day t."""
    out = np.zeros_like(state)
    out[:, :, 1:] = state[:, :, :-1]
    return out


def priority(res, cfg):
    """Ranking key for each morning. Chain-wide drops (likely range changes) go behind everything else."""
    s = morning(res["odds"])
    if not cfg.get("demote_chain_drop"):
        return s
    # chain_drop[:, t] already uses only days before t, so it is not shifted
    return np.where(res["chain_drop"][None, :, :], s / (1 + s) * 1e-4, s).astype(np.float32)


def top(score, budget):
    """score (S,K): returns indices (S,budget) and a mask of entries with score > 0."""
    budget = min(budget, score.shape[1])
    idx = np.argsort(-score, axis=1, kind="stable")[:, :budget]
    return idx, np.take_along_axis(score, idx, 1) > 0


def table(panel, res, days, budget=20, cfg=None):
    odds, n, missed = (morning(res[x]) for x in ("odds", "days", "missed"))
    stock = morning(panel.stock)
    key = priority(res, cfg or {})
    rows = []
    h = (cfg or {}).get("hazard", 0.0005)
    for t in days:
        idx, ok = top(key[:, :, t], budget)
        for s in range(len(panel.stores)):
            for rank, (k, keep) in enumerate(zip(idx[s], ok[s]), 1):
                if not keep:
                    continue
                o = float(odds[s, k, t])
                reason = (f"No sales for {int(n[s, k, t])} recorded days; about {missed[s, k, t]:.1f} units expected; "
                          f"system shows {int(np.nan_to_num(stock[s, k, t]))}")
                if res["chain_drop"][k, t]:
                    reason += "; sales also down across the chain (check range status)"
                rows.append((panel.dates[t].date().isoformat(), panel.stores[s], panel.skus[k], rank,
                             round(o / (1 + o), 4), reason,
                             int(implied_n(res["lam"][s, k, t], res["disp"][s, k, t], h))))
    return pd.DataFrame(rows, columns=["date", "store_id", "sku_id", "rank", "score", "reason", "implied_n"])
