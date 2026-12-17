"""Unit tests for the pieces where a silent bug would invalidate the backtest."""
import numpy as np
import pandas as pd
import pytest

from src.backtest import metrics as M
from src.features.market import market_state
from src.features.matching import parse_event_date, team_matches
from src.features.sports import build_game_features
from src.trading.sizing import decide_trade, kalshi_fee, kelly_fraction, settle


# ---------- fees & sizing
def test_kalshi_fee_rounds_up_to_cent():
    assert kalshi_fee(100, 0.50) == pytest.approx(1.75)
    assert kalshi_fee(1, 0.50) == pytest.approx(0.02)   # 1.75c rounds up to 2c
    assert kalshi_fee(10, 0.90) == pytest.approx(0.07)  # 0.063 -> 0.07
    assert kalshi_fee(0, 0.5) == 0


def test_kelly():
    assert kelly_fraction(0.6, 0.5) == pytest.approx(0.2)
    assert kelly_fraction(0.4, 0.5) == 0.0


def test_decide_trade_buys_no_when_model_lower():
    d = decide_trade(model_prob=0.30, market_prob=0.45, yes_bid=0.44, yes_ask=0.46, bankroll=10_000)
    assert d is not None and d.side == "no" and d.price == pytest.approx(0.56)
    assert d.cost <= 0.02 * 10_000 + 1  # per-trade cap


def test_no_trade_inside_threshold_or_wide_spread():
    assert decide_trade(0.52, 0.50, 0.49, 0.51, 10_000) is None
    assert decide_trade(0.70, 0.50, 0.40, 0.60, 10_000) is None  # 20c spread


def test_category_cap_blocks_trade():
    assert decide_trade(0.70, 0.50, 0.49, 0.51, 10_000, category_open_cost=2_000) is None


def test_settle():
    assert settle("yes", 10, 5.2, True) == (10.0, pytest.approx(4.8))
    assert settle("no", 10, 5.2, True) == (0.0, pytest.approx(-5.2))


# ---------- no look-ahead
def _games():
    rows, t = [], pd.Timestamp("2024-01-01", tz="UTC")
    teams = ["A", "B", "C", "D"]
    for i in range(40):
        h, a = teams[i % 4], teams[(i + 1) % 4]
        rows.append({"game_id": f"g{i}", "league": "nba", "season": 2024, "season_type": 2,
                     "start_time": (t + pd.Timedelta(days=i)).isoformat(), "home": h, "away": a,
                     "home_score": 100 + (i * 7) % 13, "away_score": 100 + (i * 5) % 11,
                     "completed": 1, "neutral_site": 0})
    return pd.DataFrame(rows)


def test_features_do_not_use_current_or_future_results():
    g = _games()
    base = build_game_features(g, "nba").set_index("game_id")
    g2 = g.copy()
    g2.loc[g2.index >= 20, ["home_score", "away_score"]] = [[150, 50]] * 20  # rewrite game 20 onward
    changed = build_game_features(g2, "nba").set_index("game_id")
    cols = [c for c in base.columns if c.endswith("diff") or c in ("elo_prob", "h2h_rate")]
    # Games 0..20 must be identical: game 20's own features can't see game 20's score.
    pd.testing.assert_frame_equal(base.loc[[f"g{i}" for i in range(21)], cols],
                                  changed.loc[[f"g{i}" for i in range(21)], cols])
    assert not base.loc["g25", cols].equals(changed.loc["g25", cols])


def test_market_state_ignores_future_candles():
    c = pd.DataFrame({"end_ts": [100, 200, 300], "price_close": [0.4, 0.5, 0.9],
                      "yes_bid_close": [0.39, 0.49, 0.89], "yes_ask_close": [0.41, 0.51, 0.91],
                      "volume": [1, 1, 50]})
    st = market_state(c, decision_ts=250)
    assert st["market_prob"] == pytest.approx(0.5)


# ---------- matching & metrics
def test_parse_event_date():
    assert parse_event_date("KXNBAGAME-26DEC16LALMIN").date().isoformat() == "2026-12-16"


def test_team_matching_aliases_and_names():
    assert team_matches("GSW", "Golden State", "GS", "Golden State Warriors", "nba")
    assert team_matches("XXX", "Los Angeles L", "LAL", "Los Angeles Lakers", "nba")
    assert not team_matches("BOS", "Boston", "NY", "New York Knicks", "nba")


def test_metrics():
    assert M.brier([1, 0], [1, 0]) == 0
    assert M.brier([0.5, 0.5], [1, 0]) == 0.25
    assert M.max_drawdown(pd.Series([100, 120, 90, 130])) == pytest.approx(-0.25)
    s, so = M.sharpe_sortino(pd.Series(np.r_[np.full(50, 0.01), np.full(10, -0.01)]))
    assert s > 0 and so > 0


def test_unix_seconds_independent_of_pandas_resolution():
    from src.data.db import unix_seconds
    s = pd.to_datetime(pd.Series(["2026-12-12T23:00:00Z"]), utc=True)
    assert unix_seconds(s).iloc[0] == 1797116400
    assert unix_seconds(s.astype("datetime64[ns, UTC]")).iloc[0] == 1797116400
