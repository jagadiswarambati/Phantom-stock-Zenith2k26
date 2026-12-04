"""Load CSVs into (store, sku, day) arrays. Column names are assumptions set in config.json."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Panel:
    stores: np.ndarray
    skus: np.ndarray
    dates: pd.DatetimeIndex
    units: np.ndarray   # NaN = no record
    stock: np.ndarray   # NaN = no record
    promo: np.ndarray   # bool
    group: np.ndarray   # peer group id per store
    fmt: np.ndarray     # format id per store


def _read(path, cols):
    df = pd.read_csv(path)
    missing = [v for v in cols.values() if v not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; edit config.json")
    return df.rename(columns={v: k for k, v in cols.items()})


def load(folder, columns):
    s = _read(f"{folder}/sales.csv", columns["sales"])
    i = _read(f"{folder}/inventory.csv", columns["inventory"])
    p = _read(f"{folder}/promotions.csv", columns["promotions"])
    m = _read(f"{folder}/stores.csv", columns["stores"])
    key = ["date", "store_id", "sku_id"]
    for name, df in (("sales", s), ("inventory", i)):
        df["date"] = pd.to_datetime(df["date"])
        if df.duplicated(key).any():
            raise ValueError(f"{name}.csv has duplicate date/store/sku rows")
    p["date"] = pd.to_datetime(p["date"])
    stores = np.sort(m["store_id"].unique())
    skus = np.sort(pd.concat([s["sku_id"], i["sku_id"]]).unique())
    dates = pd.date_range(min(s.date.min(), i.date.min()), max(s.date.max(), i.date.max()))
    shape = (len(stores), len(skus), len(dates))

    def grid(df, value):
        a = np.full(shape, np.nan, dtype=np.float32)
        si = pd.Index(stores).get_indexer(df.store_id)
        if (si < 0).any():
            raise ValueError("store_id not found in stores.csv")
        a[si, pd.Index(skus).get_indexer(df.sku_id), dates.get_indexer(df.date)] = df[value].to_numpy()
        return a

    units, stock = grid(s, "units"), grid(i, "on_hand")
    units[units < 0] = np.nan  # returns or errors: treated as no evidence
    # promotions.csv: one row per promoted date+sku (chain wide), optionally per store_id
    promo = np.zeros(shape, dtype=bool)
    ki = pd.Index(skus).get_indexer(p.sku_id)
    di = dates.get_indexer(p.date)
    ok = (ki >= 0) & (di >= 0)
    if "store_id" in p.columns:
        si = pd.Index(stores).get_indexer(p.store_id)
        ok &= si >= 0
        promo[si[ok], ki[ok], di[ok]] = True
    else:
        promo[:, ki[ok], di[ok]] = True
    m = m.set_index("store_id").loc[stores]
    group = pd.factorize(m["format"].astype(str) + "|" + m["city_tier"].astype(str))[0]
    return Panel(stores, skus, dates, units, stock, promo, group, pd.factorize(m["format"])[0])
