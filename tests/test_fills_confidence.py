"""Fill model and edge-confidence checks."""
import numpy as np
import pandas as pd
import pytest

from src.backtest.confidence import bootstrap_roi, period_table, strategy_confidence
from src.data.tape import aggregate
from src.trading.fills import FILL_MODELS, fillable_contracts

TAPE = pd.DataFrame({
    "hour_offset": [0, 0, 1, 0],
    "taker_side":  ["no", "no", "no", "yes"],
    "price":       [0.40, 0.45, 0.40, 0.60],
    "contracts":   [100, 300, 200, 999],
})


def test_ideal_fills_everything():
    assert fillable_contracts(None, "no", 0.43, FILL_MODELS["ideal"]) == float("inf")


def test_realistic_counts_only_same_side_at_or_better_price():
    # NO buyers at <= 43c within 2h: 100 (h0) + 200 (h1) = 300; 25% participation -> 75
    assert fillable_contracts(TAPE, "no", 0.43, FILL_MODELS["realistic"]) == pytest.approx(75)
    # strict: 1h, 10% -> 100 * 0.10
    assert fillable_contracts(TAPE, "no", 0.43, FILL_MODELS["strict"]) == pytest.approx(10)


def test_no_tape_means_no_fill():
    assert fillable_contracts(None, "yes", 0.5, FILL_MODELS["realistic"]) == 0
    assert fillable_contracts(TAPE.iloc[:0], "yes", 0.5, FILL_MODELS["realistic"]) == 0


def test_aggregate_buckets_by_hour_side_price():
    d = 1_800_000_000
    iso = lambda t: pd.Timestamp(t, unit="s", tz="UTC").isoformat().replace("+00:00", "Z")
    trades = [
        {"created_time": iso(d + 60), "taker_side": "no", "yes_price_dollars": "0.60", "no_price_dollars": "0.40", "count_fp": "5"},
        {"created_time": iso(d + 120), "taker_side": "no", "yes_price_dollars": "0.60", "no_price_dollars": "0.40", "count_fp": "7"},
        {"created_time": iso(d + 3700), "taker_side": "yes", "yes_price_dollars": "0.61", "no_price_dollars": "0.39", "count_fp": "2"},
        {"created_time": iso(d - 10), "taker_side": "yes", "yes_price_dollars": "0.61", "no_price_dollars": "0.39", "count_fp": "9"},
    ]
    rows = {(r["hour_offset"], r["taker_side"], r["price"]): r["contracts"] for r in aggregate("T", d, trades)}
    assert rows == {(0, "no", 0.40): 12.0, (1, "yes", 0.61): 2.0}  # trade before decision ignored


def _trades(pnls, days):
    return pd.DataFrame({"opened_at": [pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=d) for d in days],
                         "pnl": pnls, "cost": [100.0] * len(pnls), "contracts": [10] * len(pnls)})


def test_bootstrap_detects_consistent_edge_and_luck():
    rng = np.random.default_rng(0)
    good = _trades(rng.normal(5, 10, 400), np.arange(400) % 200)      # +5% per trade, steady
    s = bootstrap_roi(good)
    assert s["roi_ci_low"] > 0 and s["p_loss"] < 0.01
    lucky = _trades(np.r_[np.full(399, -1.0), 2000.0], np.arange(400) % 200)  # one jackpot
    assert bootstrap_roi(lucky)["roi_ci_low"] < 0


def test_unfilled_orders_are_excluded_and_periods_split():
    t = _trades([5.0] * 150 + [0.0], list(range(150)) + [10])
    t.loc[150, "contracts"] = 0
    assert bootstrap_roi(t)["trades"] == 150
    assert len(period_table(t)) == 2   # Q1 and Q2 2026
    conf, _ = strategy_confidence(t)
    assert conf["verdict_code"] == 2
