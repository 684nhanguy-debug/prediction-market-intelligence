"""Assemble one row per Kalshi game: pre-game features + market state at decision time + outcome."""
from __future__ import annotations

import pandas as pd

from src.config import DECISION_LEAD_MINUTES, SPORTS_SERIES
from src.data.db import read_sql, unix_seconds
from src.features.market import market_state
from src.features.sports import build_game_features


def game_features(conn, league: str) -> pd.DataFrame:
    games = read_sql(conn, "SELECT * FROM games WHERE league=? AND season_type IN (2,3,5)", (league,))
    return build_game_features(games, league).set_index("game_id")


def home_markets(conn, series: str) -> pd.DataFrame:
    """The YES=home-team market for each game, with its game's start time."""
    df = read_sql(conn, """
        SELECT m.ticker, m.series_ticker, m.category, m.result, m.close_time, m.open_time, m.status,
               m.yes_bid, m.yes_ask, m.last_price, mg.game_id, mg.yes_team, g.start_time, g.home, g.away
        FROM markets m JOIN market_game_map mg ON m.ticker = mg.ticker
        JOIN games g ON g.game_id = mg.game_id
        WHERE m.series_ticker = ? AND mg.yes_is_home = 1""", (series,))
    df["start"] = pd.to_datetime(df["start_time"], utc=True, format="ISO8601")
    df["decision_ts"] = unix_seconds((df["start"] - pd.Timedelta(minutes=DECISION_LEAD_MINUTES)))
    return df


def build_backtest_rows(conn, league: str, series: str) -> pd.DataFrame:
    mk = home_markets(conn, series)
    mk = mk[mk["result"].isin(["yes", "no"])]
    if mk.empty:
        return pd.DataFrame()
    candles = read_sql(conn, f"""SELECT * FROM candles WHERE ticker IN
        (SELECT ticker FROM market_game_map WHERE yes_is_home=1)""")
    by_ticker = {t: c for t, c in candles.groupby("ticker")}
    rows = []
    for r in mk.itertuples(index=False):
        c = by_ticker.get(r.ticker)
        if c is None:
            continue
        st = market_state(c, int(r.decision_ts))
        if st is None:
            continue
        rows.append({"ticker": r.ticker, "game_id": r.game_id, "league": league, "category": "sports",
                     "decision_ts": int(r.decision_ts), "close_time": r.close_time,
                     "outcome": int(r.result == "yes"), **st})
    return pd.DataFrame(rows).sort_values("decision_ts").reset_index(drop=True)


def all_leagues(conn):
    for series, cfg in SPORTS_SERIES.items():
        yield cfg["league"], series
