"""Tune on one synthetic seed (days 180-364), report on unseen seeds (days 365-547)."""
import argparse, json, sys, time, resource
import numpy as np
sys.path.insert(0, ".")
from phantom import metrics, rank, synth
from phantom.pipeline import detect

a = argparse.ArgumentParser()
a.add_argument("mode", choices=["tune", "test"])
a.add_argument("--stores", type=int, default=25)
a.add_argument("--skus", type=int, default=800)
a = a.parse_args()
cfg = json.load(open("config.json"))["model"]


def ev(res_or_score, truth, lo, hi):
    return metrics.evaluate(res_or_score, truth, lo, hi)


if a.mode == "tune":
    panel, truth, _ = synth.make(seed=100, stores=a.stores, skus=a.skus)
    for h in (0.0005, 0.002, 0.01):
        for dist in ("nb", "poisson"):
            r = detect(panel, {**cfg, "hazard": h, "distribution": dist})
            m = ev(rank.priority(r, {**cfg, "hazard": h}), truth, 180, 365)
            print(f"h={h} {dist}: P@20={m['precision_at_20']:.4f} recall={m['recall']:.4f}", flush=True)
else:
    variants = {"Full method": {}, "+ peer adjustment": {"use_peer": True}, "- no chain-drop demotion": {"demote_chain_drop": False}, "- no weekday/promo": {"use_calendar": False},
                "- no history cleaning": {"clean_history": False}, "- Poisson": {"distribution": "poisson"},
                "- reset on delivery": {"reset_on_delivery": True}}
    out = {}
    for stress in (False, True):
        scores, cal, rate, runtime = {}, None, [], []
        for seed in (11, 12, 13):
            panel, truth, _ = synth.make(seed=seed, stores=a.stores, skus=a.skus, stress=stress)
            rate.append(float(truth.mean()))
            for name, change in variants.items():
                t0 = time.time()
                r = detect(panel, {**cfg, **change})
                if name == "Full method":
                    runtime.append(time.time() - t0)
                    full = r
                s = rank.priority(r, {**cfg, **change})
                scores.setdefault(name, []).append(ev(s, truth, 365, 548))
                if name == "Full method" and seed == 11:
                    cal = metrics.calibration(rank.morning(r["odds"]), truth, 365, 548)
            for name, s in metrics.baselines(panel, full).items():
                scores.setdefault(name, []).append(ev(s, truth, 365, 548))
            ceiling = np.minimum(truth[:, :, 365:].sum(1), 20)
            scores.setdefault("Perfect ranking (ceiling)", []).append(
                {"precision_at_20": float(ceiling.mean() / 20), "recall": float(ceiling.sum() / truth[:, :, 365:].sum())})
            print("stress" if stress else "base", "seed", seed, "done", flush=True)
        key = "stress" if stress else "base"
        out[key] = {"label_rate": float(np.mean(rate)), "calibration_seed11": cal, "seconds": runtime, "rows": {
            n: {m: [float(np.mean([x[m] for x in v])), float(np.min([x[m] for x in v])), float(np.max([x[m] for x in v]))]
                for m in ("precision_at_20", "recall")} for n, v in scores.items()}}
    out["peak_memory_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["size"] = [a.stores, a.skus, 548]
    json.dump(out, open("results.json", "w"), indent=1)
    for k in ("base", "stress"):
        print(f"\n== {k} (label rate {out[k]['label_rate']:.3f})")
        for n, v in out[k]["rows"].items():
            print(f"{n:28s} P@20 {v['precision_at_20'][0]:.3f} [{v['precision_at_20'][1]:.3f}-{v['precision_at_20'][2]:.3f}]  recall {v['recall'][0]:.3f}")
        print("calibration", out[k]["calibration_seed11"])
        print("seconds", out[k]["seconds"])
    print("peak GB", out["peak_memory_gb"])
