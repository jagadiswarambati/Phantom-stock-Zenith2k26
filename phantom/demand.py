"""Expected daily demand. Every value for day t uses only data from days before t."""
import numpy as np


def closed_days(units):
    """Store-days with no sales at all (or no records) carry no evidence."""
    return np.nansum(units, axis=1) == 0


def _suspect(zero, exp, limit):
    """Mark whole zero runs whose accumulated expected units reach `limit`."""
    acc = np.zeros(zero.shape[:2], np.float32)
    total = np.zeros_like(exp)
    for t in range(zero.shape[2]):
        acc = np.where(zero[:, :, t], acc + exp[:, :, t], 0)
        total[:, :, t] = acc
    for t in range(zero.shape[2] - 2, -1, -1):
        cont = zero[:, :, t] & zero[:, :, t + 1]
        total[:, :, t] = np.where(cont, total[:, :, t + 1], total[:, :, t])
    return zero & (total >= limit)


def fit(panel, cfg):
    """Return expected units lam (S,K,T), NB dispersion k (S,K,T) and a chain-drop flag (K,T)."""
    units, stock, promo = panel.units, panel.stock, panel.promo
    S, K, T = units.shape
    closed = closed_days(units)
    # stock<=0 days are excluded: a true stock-out says nothing about demand
    valid = ~np.isnan(units) & ~closed[:, None, :] & ((stock > 0) | (units > 0))
    y = np.where(valid, np.nan_to_num(units), 0).astype(np.float32)
    dow = panel.dates.dayofweek.to_numpy()
    lam = np.full((S, K, T), np.nan, np.float32)
    disp = np.full((S, K, T), np.inf, np.float32)
    m = cfg["prior_days"]
    for start in range(cfg["warmup_days"], T, cfg["refit_days"]):
        end = min(start + cfg["refit_days"], T)
        h0 = max(0, start - cfg["history_days"])
        v, yh, pr = valid[:, :, h0:start], y[:, :, h0:start], promo[:, :, h0:start]
        wd = np.ones((S, 7), np.float32)
        lift = np.ones(K, np.float32)
        if cfg["use_calendar"]:
            for f in np.unique(panel.fmt):
                rows = panel.fmt == f
                overall = yh[rows].sum() / max(v[rows].sum(), 1)
                for d in range(7):
                    days = dow[h0:start] == d
                    n = v[rows][:, :, days].sum()
                    if n and overall:
                        wd[rows, d] = yh[rows][:, :, days].sum() / n / overall
        for _ in range(2):  # second pass applies the promotion lift to exposure
            exposure = np.broadcast_to(wd[:, dow[h0:start]][:, None, :], v.shape) * np.where(pr, lift[None, :, None], 1)
            if not cfg["use_calendar"]:
                break
            plain = (yh * ~pr).sum((0, 2)) / np.maximum((exposure * (v & ~pr)).sum((0, 2)), 1e-9)
            e_pr = (wd[:, dow[h0:start]][:, None, :] * (v & pr)).sum((0, 2)) * plain
            a_pr = (yh * pr).sum((0, 2))
            g = a_pr.sum() / max(e_pr.sum(), 1e-9) if e_pr.sum() else 1.0
            lift = np.clip((a_pr + 20 * g) / (e_pr + 20), 0.8, 4).astype(np.float32)
        use = v.copy()
        for _ in range(2 if cfg["clean_history"] else 1):
            sales = (yh * use).sum(2)
            expo = (exposure * use).sum(2)
            sku_rate = sales.sum(0) / np.maximum(expo.sum(0), 1e-9)
            vol = sales.sum(1) / np.maximum((expo * sku_rate[None, :]).sum(1), 1e-9)
            prior = np.maximum(vol[:, None] * sku_rate[None, :], 0.01)
            base = (sales + m * prior) / (expo + m)
            fitted = (base[:, :, None] * exposure).astype(np.float32)
            if cfg["clean_history"]:
                use = v & ~_suspect(v & (yh == 0), fitted, cfg["suspect_expected_units"])
        # method-of-moments dispersion, pooled by sales-rate band
        k = np.full((S, K), np.inf, np.float32)
        if cfg["distribution"] == "nb":
            edges = np.quantile(base, [0, .2, .4, .6, .8, 1])
            band = np.clip(np.searchsorted(edges, base, side="right") - 1, 0, 4)
            mu2 = (fitted ** 2 * use).sum(2)
            excess = (((yh - fitted) ** 2 - fitted) * use).sum(2)
            for b in range(5):
                sel = band == b
                den = excess[sel].sum()
                if den > 0:
                    k[sel] = np.clip(mu2[sel].sum() / den, 0.3, 1000)
        future = np.broadcast_to(wd[:, dow[start:end]][:, None, :], (S, K, end - start))
        lam[:, :, start:end] = base[:, :, None] * future * np.where(promo[:, :, start:end], lift[None, :, None], 1)
        disp[:, :, start:end] = k[:, :, None]
    return _peer(panel, cfg, lam, y, valid) + (disp,)


def _peer(panel, cfg, lam, y, valid):
    """Scale by recent actual/expected in similar OTHER stores; flag chain-wide collapses."""
    S, K, T = lam.shape
    exp = np.where(valid & ~np.isnan(lam), np.nan_to_num(lam), 0)
    act = np.where(~np.isnan(lam), y, 0)

    def trailing(a, w):
        c = np.concatenate([np.zeros(a.shape[:-1] + (1,)), np.cumsum(a, axis=-1, dtype=np.float64)], axis=-1)
        t = np.arange(a.shape[-1])
        return (c[..., t] - c[..., np.maximum(t - w, 0)]).astype(np.float32)  # days t-w .. t-1

    chain_a, chain_e = trailing(act.sum(0), 14), trailing(exp.sum(0), 14)
    chain_drop = (chain_e >= 10) & (chain_a < 0.3 * chain_e)
    if not cfg["use_peer"]:
        return lam, chain_drop
    a, e = trailing(act, cfg["peer_days"]), trailing(exp, cfg["peer_days"])
    c = cfg["peer_pseudo_units"]
    out = lam.copy()
    for g in np.unique(panel.group):
        rows = np.where(panel.group == g)[0]
        if len(rows) < 2:
            continue
        ga, ge = a[rows].sum(0), e[rows].sum(0)
        for s in rows:
            f = np.clip((ga - a[s] + c) / (ge - e[s] + c), 0.5, 2.0)
            # a chain-wide collapse must not silently lower expectations
            out[s] = lam[s] * np.where(chain_drop, np.maximum(f, 1.0), f)
    return out, chain_drop
