"""Two-state filter: odds that a record is phantom, updated once per day."""
import numpy as np
from .demand import closed_days


def log_p0(lam, k):
    return np.where(np.isinf(k), -lam, -k * np.log1p(lam / np.where(np.isinf(k), 1, k)))


def step(odds, lp0, units, stock, closed, h):
    """One day. Sale or no stock resets; missing or closed days carry only the hazard."""
    missing = np.isnan(units) | np.isnan(stock) | closed | np.isnan(lp0)
    like = np.where(missing, 0.0, lp0)
    new = np.minimum((odds + h) / (1 - h) * np.exp(np.minimum(-like, 50)), 1e30)
    reset = ~np.isnan(units) & ~closed & ((units > 0) | (stock <= 0))
    return np.where(reset, 0.0, new)


def implied_n(lam, k, h):
    """Zero-sales days at this expected demand needed to reach score 0.5 (odds 1)."""
    a = np.exp(np.minimum(-log_p0(lam, k), 50)) / (1 - h)
    return np.ceil(np.log1p((a - 1) / (h * a)) / np.log(a))


def run(panel, lam, disp, cfg):
    """State AFTER each day. Also zero-day count and expected units missed in the streak."""
    S, K, T = panel.units.shape
    closed = closed_days(panel.units)
    odds = np.zeros((S, K))
    n = np.zeros((S, K))
    missed = np.zeros((S, K))
    last_stock = np.zeros((S, K))
    out = {name: np.zeros((S, K, T), np.float32) for name in ("odds", "days", "missed")}
    for t in range(T):
        u, s = panel.units[:, :, t], panel.stock[:, :, t]
        c = np.broadcast_to(closed[:, t][:, None], u.shape)
        lp = log_p0(lam[:, :, t], disp[:, :, t])
        if cfg["reset_on_delivery"]:
            delivered = s > last_stock
            odds[delivered], n[delivered], missed[delivered] = 0, 0, 0
        odds = step(odds, lp, u, s, c, cfg["hazard"])
        odds = np.where(np.isnan(lam[:, :, t]), 0.0, odds)  # warm-up
        observed = ~np.isnan(u) & ~np.isnan(s) & ~c
        reset = ~np.isnan(u) & ~c & ((u > 0) | (s <= 0))
        zero = observed & ~reset
        n = np.where(reset, 0, n + zero)
        missed = np.where(reset, 0, missed + np.where(zero, np.nan_to_num(lam[:, :, t]), 0))
        last_stock = np.where(np.isnan(s), last_stock, s)
        out["odds"][:, :, t], out["days"][:, :, t], out["missed"][:, :, t] = odds, n, missed
    return out
