"""Threshold-market math and point-in-time rules."""
import numpy as np
import pandas as pd
import pytest

from src.models.threshold import (approval_forecast, econ_forecast, event_month, strike_prob,
                                  weather_forecast)


def test_strike_prob_rounding():
    # "above 41°" settles YES only if the reported (integer) high is >= 42, i.e. true value >= 41.5
    assert strike_prob("greater", 41, None, mu=41.5, sigma=2, unit=1) == pytest.approx(0.5)
    # between 33 and 34 inclusive -> [32.5, 34.5)
    p = strike_prob("between", 33, 34, mu=33.5, sigma=1, unit=1)
    assert 0.6 < p < 0.7
    # brackets of one event sum to ~1
    mu, sd = 35.2, 2.0
    parts = [strike_prob("less", None, 31, mu, sd, 1)] + \
            [strike_prob("between", a, a + 1, mu, sd, 1) for a in (31, 33, 35, 37)] + \
            [strike_prob("greater", 38, None, mu, sd, 1)]
    assert sum(parts) == pytest.approx(1.0, abs=0.01)


def test_event_month():
    assert event_month("KXCPI-26NOV") == pd.Timestamp("2026-11-01")


def test_econ_forecast_ignores_unpublished_months():
    idx = pd.date_range("2010-01-01", "2026-11-01", freq="MS")
    levels = pd.Series(100 * np.cumprod(np.full(len(idx), 1.002)), index=idx)
    spiked = levels.copy()
    spiked["2026-11-01"] *= 1.10   # November value not yet published at decision time
    d = pd.Timestamp("2026-12-09")
    a = econ_forecast(levels, "mom", pd.Timestamp("2026-11-01"), d, lag_days=46)
    b = econ_forecast(spiked, "mom", pd.Timestamp("2026-11-01"), d, lag_days=46)
    assert a["mu"] == pytest.approx(b["mu"]) and a["last_month"] == "2026-10-01"


def test_weather_bias_correction():
    errs = pd.Series(np.full(30, 2.0))
    f = weather_forecast(50.0, errs)
    assert f["mu"] == pytest.approx(52.0) and f["sigma"] >= 1.0


def test_approval_random_walk_sigma_grows_with_horizon():
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    h = pd.Series(42 + np.sin(np.arange(60)) * 0.2, index=idx)
    near = approval_forecast(h, idx[-1] + pd.Timedelta(days=1))
    far = approval_forecast(h, idx[-1] + pd.Timedelta(days=9))
    assert far["sigma"] == pytest.approx(near["sigma"] * 3, rel=0.01)


def test_parse_settlement_value():
    from src.models.threshold import parse_settlement_value
    assert parse_settlement_value("38.3") == pytest.approx(38.3)
    assert parse_settlement_value("38.0 to 38.2") == pytest.approx(38.1)
    assert parse_settlement_value("Above 39.0") == pytest.approx(39.1)
    assert parse_settlement_value("") is None


def test_blend_never_bets_against_its_model():
    from src.models.sports import MarketBlend
    rng = np.random.default_rng(0)
    m = rng.uniform(0.1, 0.9, 2000)
    y = (rng.uniform(size=2000) < m).astype(int)
    noise = rng.uniform(0.05, 0.95, 2000)          # an uninformative "model"
    b = MarketBlend().fit(m, noise, y)
    assert b.weights["model"] >= 0
