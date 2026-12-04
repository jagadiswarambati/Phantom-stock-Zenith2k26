"""Synthetic retail data with planted phantom stock. NOT the organisers' data."""
import numpy as np
import pandas as pd
from .data import Panel


def make(seed=0, stores=25, skus=800, days=548, onset=0.0012, mean_len=26, stress=False):
    r = np.random.default_rng(seed)
    S, K, T = stores, skus, days
    dates = pd.date_range("2025-01-01", periods=T)
    fmt = r.integers(0, 3, S)
    tier = r.integers(1, 3, S)
    group = pd.factorize(pd.Series(fmt * 10 + tier))[0]
    size = np.array([0.6, 1.0, 1.6])[fmt] * r.lognormal(0, 0.15, S)
    rate = size[:, None] * r.lognormal(-0.3, 1.2, K)[None, :] * r.lognormal(0, 0.3, (S, K))
    wd = np.array([[.9, .85, .9, .95, 1.05, 1.25, 1.1], [.85, .85, .9, .95, 1.1, 1.3, 1.05], [.8, .8, .85, .9, 1.15, 1.4, 1.1]])
    promo_k = np.zeros((K, T), bool)
    for k in range(K):
        for start in r.integers(0, T - 7, r.poisson(5)):
            promo_k[k, start:start + 7] = True
    lift = r.uniform(1.3, 2.5, K)
    mood = np.ones((S, T))  # autocorrelated store-level demand noise
    z = np.zeros(S)
    for t in range(T):
        z = 0.7 * z + r.normal(0, 0.12, S)
        mood[:, t] = np.exp(z)
    drop = np.ones((K, T))
    if stress:  # chain-wide demand collapse that is NOT a phantom
        for k in r.choice(K, max(1, K // 50), replace=False):
            a = r.integers(T // 3, T - 40)
            drop[k, a:] = 0.02
    reorder = np.ceil(rate * 6 + 2)
    target = np.ceil(rate * 18 + 5)
    system = target.copy()
    due = np.full((S, K), -1)
    phantom = np.zeros((S, K), bool)
    partial = np.zeros((S, K), bool)
    units = np.zeros((S, K, T), np.float32)
    stock = np.zeros((S, K, T), np.float32)
    truth = np.zeros((S, K, T), bool)
    for t in range(T):
        arrive = due == t
        system[arrive] = target[arrive]
        due[arrive] = -1
        phantom &= ~arrive
        phantom &= r.random((S, K)) > 1 / mean_len  # found and corrected
        new = (~phantom) & (system > 0) & (r.random((S, K)) < onset)
        phantom |= new
        if stress:
            partial[new] = r.random(new.sum()) < 0.25
        mu = rate * wd[fmt, dates[t].dayofweek][:, None] * np.where(promo_k[:, t], lift, 1)[None, :]
        mu = mu * mood[:, t][:, None] * drop[:, t][None, :]
        demand = r.poisson(mu * r.gamma(3.0, 1 / 3.0, (S, K)))
        sold = np.minimum(demand, system)
        leak = np.where(partial, r.binomial(sold.astype(int), 0.15), 0)
        sold = np.where(phantom, leak, sold)
        system = system - sold
        units[:, :, t] = sold
        stock[:, :, t] = system
        truth[:, :, t] = phantom & (system > 0)
        order = (system <= reorder) & (due < 0)
        due[order] = t + r.integers(2, 6, order.sum())
    promo = np.broadcast_to(promo_k[None], (S, K, T)).copy()
    if stress:
        closed = r.random((S, T)) < 0.004
        units[np.broadcast_to(closed[:, None, :], units.shape)] = 0
        lost = r.random((S, K, T)) < 0.005
        units[lost] = np.nan
        stock[lost] = np.nan
    panel = Panel(np.array([f"S{i:02d}" for i in range(S)]), np.array([f"SKU{i:04d}" for i in range(K)]),
                  dates, units, stock, promo, group, fmt)
    meta = pd.DataFrame({"store_id": panel.stores, "format": fmt, "city_tier": tier})
    return panel, truth, meta


def write_csv(folder, panel, truth, meta):
    import os
    os.makedirs(folder, exist_ok=True)
    idx = pd.MultiIndex.from_product([panel.stores, panel.skus, panel.dates], names=["store_id", "sku_id", "date"])
    base = idx.to_frame(index=False)
    for name, col, arr in (("sales", "units", panel.units), ("inventory", "on_hand", panel.stock)):
        df = base.assign(**{col: arr.ravel()}).dropna()
        df.astype({col: int}).to_csv(f"{folder}/{name}.csv", index=False)
    p = base[panel.promo.ravel()][["date", "sku_id"]].drop_duplicates()
    p.to_csv(f"{folder}/promotions.csv", index=False)
    meta.to_csv(f"{folder}/stores.csv", index=False)
    base[truth.ravel()].to_csv(f"{folder}/truth.csv", index=False)
