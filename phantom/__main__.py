"""python -m phantom {generate,run,evaluate,impact}"""
import argparse, json, os
import pandas as pd
from . import dashboard, data, impact, metrics, rank, synth
from .pipeline import detect


def main():
    p = argparse.ArgumentParser(prog="phantom")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write synthetic CSVs")
    g.add_argument("folder"); g.add_argument("--stores", type=int, default=5)
    g.add_argument("--skus", type=int, default=100); g.add_argument("--seed", type=int, default=1)
    for name in ("run", "evaluate"):
        c = sub.add_parser(name)
        c.add_argument("folder"); c.add_argument("--config", default="config.json"); c.add_argument("--out", default="output")
        c.add_argument("--days", type=int, default=14 if name == "run" else 183, help="score the last N days")
    i = sub.add_parser("impact", help="scenario arithmetic; every input is required")
    names = ["episodes", "months", "precision", "units_per_day", "price", "margin_rate", "days_saved",
             "substitution", "checks_per_year", "minutes_per_check", "wage_per_hour"]
    for n in names:
        i.add_argument("--" + n.replace("_", "-"), type=float, required=True)
    a = p.parse_args()

    if a.cmd == "generate":
        synth.write_csv(a.folder, *synth.make(seed=a.seed, stores=a.stores, skus=a.skus))
        return print("synthetic data written to", a.folder)
    if a.cmd == "impact":
        return print(json.dumps(impact.annual(**{n: getattr(a, n) for n in names}), indent=2))

    cfg = json.load(open(a.config))
    panel = data.load(a.folder, cfg["columns"])
    res = detect(panel, cfg["model"])
    T = len(panel.dates)
    first = max(T - a.days, cfg["model"]["warmup_days"] + 1)
    if a.cmd == "run":
        os.makedirs(a.out, exist_ok=True)
        alerts = rank.table(panel, res, range(first, T), cfg["budget"], cfg["model"])
        alerts.to_csv(f"{a.out}/alerts.csv", index=False)
        dashboard.write(f"{a.out}/dashboard.html", panel, alerts)
        print(f"{len(alerts)} alerts written to {a.out}/")
    else:
        t = pd.read_csv(f"{a.folder}/truth.csv", parse_dates=["date"])
        truth = res["odds"].astype(bool) & False
        truth[pd.Index(panel.stores).get_indexer(t.store_id), pd.Index(panel.skus).get_indexer(t.sku_id),
              panel.dates.get_indexer(t.date)] = True
        print(json.dumps(metrics.evaluate(rank.priority(res, cfg["model"]), truth, first, T, cfg["budget"]), indent=2))


if __name__ == "__main__":
    main()
