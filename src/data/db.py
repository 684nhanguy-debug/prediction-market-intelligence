"""SQLite storage. One file (data/pmi.db) holds everything.

Every row written by the pipeline carries a UTC `fetched_at` / `created_at` timestamp so we can
prove what was known before a market resolved.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    ticker TEXT PRIMARY KEY,
    event_ticker TEXT, series_ticker TEXT, category TEXT,
    title TEXT, yes_sub_title TEXT, rules_primary TEXT,
    open_time TEXT, close_time TEXT, expected_expiration_time TEXT,
    status TEXT, result TEXT,
    last_price REAL, yes_bid REAL, yes_ask REAL, volume REAL, open_interest REAL,
    fetched_at TEXT,
    strike_type TEXT, floor_strike REAL, cap_strike REAL, expiration_value TEXT
);
CREATE INDEX IF NOT EXISTS ix_markets_series ON markets(series_ticker, status);

-- Hourly price history for each market (only the window we need around decision time).
CREATE TABLE IF NOT EXISTS candles (
    ticker TEXT, end_ts INTEGER,
    price_close REAL, yes_bid_close REAL, yes_ask_close REAL,
    volume REAL, open_interest REAL, fetched_at TEXT,
    PRIMARY KEY (ticker, end_ts)
);

-- Trade tape around each decision, summed by (hour after decision, buyer's side, price).
CREATE TABLE IF NOT EXISTS fill_tape (
    ticker TEXT, decision_ts INTEGER, hour_offset INTEGER, taker_side TEXT, price REAL, contracts REAL,
    PRIMARY KEY (ticker, decision_ts, hour_offset, taker_side, price)
);
CREATE TABLE IF NOT EXISTS tape_fetch_log (ticker TEXT, decision_ts INTEGER, fetched_at TEXT,
    PRIMARY KEY (ticker, decision_ts));

-- Intraday weather: market quotes at fixed local hours, station observations, official highs,
-- and hourly forecasts issued ~24h ahead.
CREATE TABLE IF NOT EXISTS intraday_quotes (
    ticker TEXT, local_hour INTEGER, decision_ts INTEGER, market_prob REAL, yes_bid REAL, yes_ask REAL,
    volume_day REAL, PRIMARY KEY (ticker, local_hour)
);
CREATE TABLE IF NOT EXISTS intraday_fetch_log (ticker TEXT PRIMARY KEY, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS station_obs (station TEXT, ts INTEGER, tmpf REAL, PRIMARY KEY (station, ts));
CREATE TABLE IF NOT EXISTS cli_highs (series_ticker TEXT, day TEXT, high REAL, high_time TEXT,
    PRIMARY KEY (series_ticker, day));
CREATE TABLE IF NOT EXISTS hourly_forecasts (series_ticker TEXT, ts INTEGER, fc_prev1 REAL, fetched_at TEXT,
    PRIMARY KEY (series_ticker, ts));

-- Which markets' candles we've already downloaded (so pruned history isn't fetched again).
CREATE TABLE IF NOT EXISTS candle_fetch_log (ticker TEXT PRIMARY KEY, fetched_upto INTEGER, fetched_at TEXT);

-- Point-in-time snapshot of every open market each time the daily job runs.
CREATE TABLE IF NOT EXISTS market_snapshots (
    ticker TEXT, snapshot_ts TEXT,
    last_price REAL, yes_bid REAL, yes_ask REAL, volume REAL, open_interest REAL,
    PRIMARY KEY (ticker, snapshot_ts)
);

CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY, league TEXT, season INTEGER, season_type INTEGER,
    start_time TEXT, home TEXT, away TEXT, home_name TEXT, away_name TEXT,
    home_score REAL, away_score REAL, completed INTEGER, neutral_site INTEGER,
    fetched_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_games_league_time ON games(league, start_time);
CREATE TABLE IF NOT EXISTS fetched_days (league TEXT, day TEXT, fetched_at TEXT, PRIMARY KEY (league, day));

-- Economic data (FRED) and weather forecasts, stored with when we fetched them.
CREATE TABLE IF NOT EXISTS econ_series (
    series_id TEXT, obs_date TEXT, value REAL, fetched_at TEXT, PRIMARY KEY (series_id, obs_date)
);
CREATE TABLE IF NOT EXISTS weather_forecasts (
    series_ticker TEXT, target_date TEXT, source TEXT, forecast_high REAL, issued_note TEXT,
    fetched_at TEXT, PRIMARY KEY (series_ticker, target_date, source)
);

CREATE TABLE IF NOT EXISTS injuries (
    league TEXT, team TEXT, player TEXT, status TEXT, detail TEXT, fetched_at TEXT,
    PRIMARY KEY (league, team, player, fetched_at)
);

CREATE TABLE IF NOT EXISTS news (
    link TEXT PRIMARY KEY, league TEXT, team TEXT, title TEXT, source TEXT,
    published TEXT, sentiment REAL, flags TEXT, fetched_at TEXT
);

-- Kalshi market <-> real-world game link.
CREATE TABLE IF NOT EXISTS market_game_map (
    ticker TEXT PRIMARY KEY, game_id TEXT, yes_team TEXT, yes_is_home INTEGER
);

-- Model outputs, written BEFORE the market resolves (live) or simulated (backtest).
CREATE TABLE IF NOT EXISTS predictions (
    ticker TEXT, as_of TEXT, category TEXT, model TEXT,
    model_prob REAL, market_prob REAL, yes_bid REAL, yes_ask REAL, edge REAL,
    factors TEXT, features TEXT, created_at TEXT,
    PRIMARY KEY (ticker, as_of, model)
);

CREATE TABLE IF NOT EXISTS signals (
    ticker TEXT, as_of TEXT, signal TEXT, value REAL, detail TEXT, created_at TEXT,
    PRIMARY KEY (ticker, as_of, signal)
);

CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id TEXT PRIMARY KEY, mode TEXT,            -- 'live' or 'backtest'
    ticker TEXT, category TEXT, opened_at TEXT, side TEXT,
    contracts INTEGER, price REAL, fee REAL, cost REAL,
    model_prob REAL, market_prob REAL, edge REAL,
    status TEXT, result TEXT, payout REAL, pnl REAL, closed_at TEXT
);

-- Out-of-sample backtest predictions (one row per game market) and summary metrics.
CREATE TABLE IF NOT EXISTS backtest_predictions (
    ticker TEXT PRIMARY KEY, category TEXT, league TEXT, decision_ts TEXT,
    model_prob REAL, fundamental_prob REAL, market_prob REAL, yes_bid REAL, yes_ask REAL,
    outcome INTEGER, run_at TEXT
);
CREATE TABLE IF NOT EXISTS backtest_metrics (
    run_at TEXT, scope TEXT, metric TEXT, value REAL, PRIMARY KEY (run_at, scope, metric)
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unix_seconds(ts: pd.Series) -> pd.Series:
    """UTC datetimes -> integer Unix seconds, whatever pandas' internal resolution (ns or us)."""
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after the first release, so old databases keep working."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(markets)")}
    for col, typ in [("strike_type", "TEXT"), ("floor_strike", "REAL"), ("cap_strike", "REAL"),
                     ("expiration_value", "TEXT")]:
        if col not in have:
            conn.execute(f"ALTER TABLE markets ADD COLUMN {col} {typ}")
    have = {r[1] for r in conn.execute("PRAGMA table_info(paper_trades)")}
    for col, typ in [("requested_contracts", "INTEGER"), ("fill_status", "TEXT")]:
        if col not in have:
            conn.execute(f"ALTER TABLE paper_trades ADD COLUMN {col} {typ}")
    have = {r[1] for r in conn.execute("PRAGMA table_info(backtest_predictions)")}
    for col, typ in [("event_ticker", "TEXT"), ("detail", "TEXT")]:
        if col not in have:
            conn.execute(f"ALTER TABLE backtest_predictions ADD COLUMN {col} {typ}")
    conn.commit()


def upsert(conn: sqlite3.Connection, table: str, rows: Iterable[dict]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    cols = list(rows[0].keys())
    sql = f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    conn.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])
    conn.commit()
    return len(rows)


def read_sql(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)
