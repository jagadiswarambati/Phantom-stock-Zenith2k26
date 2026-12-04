import json, math
import numpy as np
import pytest
from phantom import data, impact, rank, score, synth
from phantom.pipeline import detect

CFG = json.load(open("config.json"))
M = CFG["model"]


@pytest.fixture(scope="module")
def small():
    panel, truth, meta = synth.make(seed=3, stores=6, skus=60, days=200)
    return panel, truth, meta, detect(panel, M)


def one(odds, lam, units, stock, closed=False, h=0.002):
    return float(score.step(np.array(odds), np.array(-lam), np.array(units), np.array(stock), np.array(closed), h))


def test_recursion_matches_direct_sum():
    p0, h, o = [0.2, 0.7, 0.05, 0.9], 0.01, 0.0
    for p in p0:
        o = one(o, -math.log(p), 0.0, 5.0, h=h)
    healthy = (1 - h) ** 4 * math.prod(p0)
    phantom = sum(h * (1 - h) ** j * math.prod(p0[:j]) for j in range(4))
    assert o / (1 + o) == pytest.approx(phantom / (phantom + healthy))


def test_sale_or_empty_stock_resets():
    assert one(9, 1.0, 2.0, 5.0) == 0
    assert one(9, 1.0, 0.0, 0.0) == 0


def test_missing_and_closed_days_give_no_sales_evidence():
    hazard_only = (1 + 0.002) / 0.998
    assert one(1, 3.0, np.nan, 5.0) == pytest.approx(hazard_only)
    assert one(1, 3.0, 0.0, 5.0, closed=True) == pytest.approx(hazard_only)


def test_longer_silence_is_more_suspicious():
    assert one(one(0, 1.0, 0.0, 5.0), 1.0, 0.0, 5.0) > one(0, 1.0, 0.0, 5.0)


def test_no_future_leakage(small):
    panel, truth, meta, res = small
    cut = 140
    changed, _, _ = synth.make(seed=3, stores=6, skus=60, days=200)
    changed.units[:, :, cut:] = 99
    changed.stock[:, :, cut:] = 1
    res2 = detect(changed, M)
    a, b = rank.morning(res["odds"]), rank.morning(res2["odds"])
    assert np.array_equal(a[:, :, :cut + 1], b[:, :, :cut + 1])


def test_budget_eligibility_and_determinism(small):
    panel, _, _, res = small
    out = rank.table(panel, res, range(150, 160), 20, M)
    assert out.groupby(["date", "store_id"]).size().max() <= 20
    assert (out.score > 0).all()
    assert out.equals(rank.table(panel, detect(panel, M), range(150, 160), 20, M))
    assert (res["odds"][panel.stock <= 0] == 0).all()


def test_loader_round_trip_and_validation(tmp_path):
    panel, truth, meta = synth.make(seed=1, stores=3, skus=8, days=90)
    synth.write_csv(tmp_path, panel, truth, meta)
    got = data.load(tmp_path, CFG["columns"])
    assert np.allclose(got.units, panel.units, equal_nan=True)
    assert np.array_equal(got.promo, panel.promo)
    text = (tmp_path / "sales.csv").read_text().splitlines()
    (tmp_path / "sales.csv").write_text("\n".join(text + [text[1]]))
    with pytest.raises(ValueError, match="duplicate"):
        data.load(tmp_path, CFG["columns"])
    (tmp_path / "sales.csv").write_text("a,b\n1,2")
    with pytest.raises(ValueError, match="missing columns"):
        data.load(tmp_path, CFG["columns"])


def test_impact_only_counts_true_detections():
    args = dict(episodes=100, months=12, units_per_day=1, price=100, margin_rate=0.2, days_saved=10,
                substitution=0.3, checks_per_year=0, minutes_per_check=3, wage_per_hour=100)
    assert impact.annual(precision=0.5, **args)["revenue_recovered"] == pytest.approx(35000)
    assert impact.annual(precision=0.0, **args)["revenue_recovered"] == 0


def test_chain_drop_items_rank_last():
    res = {"odds": np.full((1, 2, 3), 5.0, np.float32), "chain_drop": np.array([[False] * 3, [True] * 3])}
    key = rank.priority(res, {"demote_chain_drop": True})
    assert 0 < key[0, 1, 2] < key[0, 0, 2]


def test_implied_n_matches_recursion():
    for lam in (0.1, 0.5, 2.0):
        n = int(score.implied_n(np.float64(lam), np.float64(np.inf), 0.0005))
        o = 0.0
        for day in range(1, n + 1):
            before = o
            o = one(o, lam, 0.0, 5.0, h=0.0005)
        assert before < 1 <= o
