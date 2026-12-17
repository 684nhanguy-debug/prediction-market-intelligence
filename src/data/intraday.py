"""Intraday data for temperature markets.

* Market quotes at fixed local hours on the contract day (from Kalshi hourly candles).
* Station observations so far (Iowa Environmental Mesonet ASOS archive: the same NWS stations
  Kalshi settles on), and the official daily high from the NWS climate report (CLI).
* Hourly forecasts issued ~24h ahead (Open-Meteo previous runs), for the hours still to come.
"""
from __future__ import annotations

import io
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src.data.db import upsert, utcnow
from src.data.http import get_json, get_text
from src.data.kalshi import fetch_candles, to_ts
from src.features.matching import parse_event_date

DECISION_HOURS = (10, 12, 14, 16)   # local clock hours at which the intraday model decides
IEM_STATION = {"KXHIGHNY": "NYC", "KXHIGHCHI": "MDW", "KXHIGHMIA": "MIA", "KXHIGHAUS": "AUS"}
CLI_STATION = {"KXHIGHNY": "KNYC", "KXHIGHCHI": "KMDW", "KXHIGHMIA": "KMIA", "KXHIGHAUS": "KAUS"}


def local_ts(day: date, hour: int, tz: str) -> int:
    return int(datetime(day.year, day.month, day.day, hour, tzinfo=ZoneInfo(tz)).timestamp())


# ------------------------------------------------------------------ market quotes
def quotes_from_candles(rows: list[dict], ticker: str, day: date, tz: str) -> list[dict]:
    c = pd.DataFrame(rows)
    out = []
    if c.empty:
        return out
    c = c.sort_values("end_ts")
    for h in DECISION_HOURS:
        t = local_ts(day, h, tz)
        prev = c[c["end_ts"] <= t]
        if prev.empty or t - int(prev["end_ts"].iloc[-1]) > 3 * 3600:
            continue
        last = prev.iloc[-1]
        bid, ask = last["yes_bid_close"], last["yes_ask_close"]
        ok = pd.notna(bid) and pd.notna(ask) and 0 < bid < ask < 1
        price = prev["price_close"].dropna()
        mid = (bid + ask) / 2 if ok else (float(price.iloc[-1]) if len(price) else None)
        if mid is None:
            continue
        out.append({"ticker": ticker, "local_hour": h, "decision_ts": t, "market_prob": float(mid),
                    "yes_bid": float(bid) if ok else None, "yes_ask": float(ask) if ok else None,
                    "volume_day": float(c[c["end_ts"] <= t]["volume"].fillna(0).sum())})
    return out


def ingest_intraday_quotes(conn, series_cfg: dict, since: str, cutoff_ts: int, log_every: int = 500) -> int:
    done = {r[0] for r in conn.execute("SELECT ticker FROM intraday_fetch_log")}
    mk = pd.read_sql_query(
        """SELECT ticker, series_ticker, event_ticker, open_time, close_time FROM markets
           WHERE series_ticker IN (%s) AND close_time >= ? AND result IN ('yes','no')""" %
        ",".join("?" * len(series_cfg)), conn, params=(*series_cfg, since))
    mk = mk[~mk["ticker"].isin(done)]
    n = 0
    for i, r in enumerate(mk.itertuples(index=False), 1):
        cfg = series_cfg[r.series_ticker]
        day = parse_event_date(r.event_ticker)
        if day is None:
            continue
        day = day.date()
        end = local_ts(day, max(DECISION_HOURS), cfg["tz"])
        start = to_ts(r.open_time) - 3600
        rows = fetch_candles(r.ticker, r.series_ticker, start, end, historical=end < cutoff_ts)
        n += upsert(conn, "intraday_quotes", quotes_from_candles(rows, r.ticker, day, cfg["tz"]))
        conn.execute("INSERT OR REPLACE INTO intraday_fetch_log VALUES (?,?)", (r.ticker, utcnow()))
        conn.commit()  # release the write lock before the next network call
        if i % log_every == 0:
            print(f"  intraday quotes: {i}/{len(mk)} markets", flush=True)
    conn.commit()
    return n


# ------------------------------------------------------------------ observations
def fetch_asos(stations: list[str], start: date, end: date) -> pd.DataFrame:
    params = [("station", s) for s in stations] + [
        ("data", "tmpf"), ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day), ("tz", "Etc/UTC"),
        ("format", "onlycomma"), ("latlon", "no"), ("missing", "empty"), ("trace", "empty"),
        ("report_type", 3), ("report_type", 4)]
    txt = get_text("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params=params, timeout=120)
    df = pd.read_csv(io.StringIO(txt))
    df["tmpf"] = pd.to_numeric(df["tmpf"], errors="coerce")
    df = df.dropna(subset=["tmpf"])
    df["ts"] = (pd.to_datetime(df["valid"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    return df[["station", "ts", "tmpf"]]


def ingest_observations(conn, start: date, end: date) -> int:
    n, cur = 0, start
    while cur <= end:  # month-sized requests keep each download modest
        nxt = min(end, cur + timedelta(days=31))
        df = fetch_asos(list(IEM_STATION.values()), cur, nxt + timedelta(days=1))
        n += upsert(conn, "station_obs", [{"station": s, "ts": int(t), "tmpf": float(v)}
                                         for s, t, v in df.itertuples(index=False)])
        cur = nxt + timedelta(days=1)
    return n


def ingest_cli_highs(conn, years: list[int]) -> int:
    rows = []
    for series, st in CLI_STATION.items():
        for y in years:
            data = get_json("https://mesonet.agron.iastate.edu/json/cli.py", {"station": st, "year": y})
            for r in data.get("results", []):
                if r.get("high") not in (None, "M"):
                    rows.append({"series_ticker": series, "day": r["valid"], "high": float(r["high"]),
                                 "high_time": r.get("high_time")})
    return upsert(conn, "cli_highs", rows)


# ------------------------------------------------------------------ hourly forecasts
def ingest_hourly_forecasts(conn, series_cfg: dict, start: date, end: date) -> int:
    n, now = 0, utcnow()
    for ticker, cfg in series_cfg.items():
        data = get_json("https://previous-runs-api.open-meteo.com/v1/forecast", {
            "latitude": cfg["lat"], "longitude": cfg["lon"], "hourly": "temperature_2m_previous_day1",
            "temperature_unit": "fahrenheit", "timezone": "UTC",
            "start_date": start.isoformat(), "end_date": end.isoformat()})
        t = pd.to_datetime(data["hourly"]["time"], utc=True)
        vals = data["hourly"]["temperature_2m_previous_day1"]
        rows = [{"series_ticker": ticker, "ts": int(x.timestamp()), "fc_prev1": float(v), "fetched_at": now}
                for x, v in zip(t, vals) if v is not None]
        n += upsert(conn, "hourly_forecasts", rows)
    return n
