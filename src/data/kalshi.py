"""Kalshi public market-data client (no login or API key needed for reading prices).

Kalshi splits data in two places:
  * /markets             -> live markets and recently settled ones
  * /historical/markets  -> older settled markets (before the "historical cutoff")
Candlesticks (hourly OHLC prices) live under matching paths.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from src.config import KALSHI_BASE
from src.data.db import upsert, utcnow
from src.data.http import get_json


def _num(d: dict, *keys: str) -> float | None:
    """Kalshi renamed fields over time (e.g. 'close' -> 'close_dollars'); accept either."""
    for k in keys:
        if d.get(k) not in (None, ""):
            return float(d[k])
    return None


def iter_markets(series_ticker: str, status: str | None = None, historical: bool = False):
    path = "/historical/markets" if historical else "/markets"
    params = {"series_ticker": series_ticker, "limit": 1000}
    if status and not historical:
        params["status"] = status
    cursor = ""
    while True:
        params["cursor"] = cursor
        data = get_json(KALSHI_BASE + path, params)
        yield from data.get("markets", [])
        cursor = data.get("cursor")
        if not cursor or not data.get("markets"):
            break


def market_row(m: dict, series_ticker: str, category: str) -> dict:
    return {
        "ticker": m["ticker"],
        "event_ticker": m.get("event_ticker"),
        "series_ticker": series_ticker,
        "category": category,
        "title": m.get("title"),
        "yes_sub_title": m.get("yes_sub_title"),
        "rules_primary": m.get("rules_primary"),
        "open_time": m.get("open_time"),
        "close_time": m.get("close_time"),
        "expected_expiration_time": m.get("expected_expiration_time"),
        "status": m.get("status"),
        "result": m.get("result") or None,
        "last_price": _num(m, "last_price_dollars", "last_price"),
        "yes_bid": _num(m, "yes_bid_dollars", "yes_bid"),
        "yes_ask": _num(m, "yes_ask_dollars", "yes_ask"),
        "volume": _num(m, "volume_fp", "volume"),
        "open_interest": _num(m, "open_interest_fp", "open_interest"),
        "fetched_at": utcnow(),
        "strike_type": m.get("strike_type"),
        "floor_strike": _num(m, "floor_strike"),
        "cap_strike": _num(m, "cap_strike"),
        "expiration_value": m.get("expiration_value"),
    }


def _parse_candle(ticker: str, c: dict, now: str) -> dict:
    price, bid, ask = c.get("price", {}), c.get("yes_bid", {}), c.get("yes_ask", {})
    return {
        "ticker": ticker,
        "end_ts": int(c["end_period_ts"]),
        "price_close": _num(price, "close_dollars", "close"),
        "yes_bid_close": _num(bid, "close_dollars", "close"),
        "yes_ask_close": _num(ask, "close_dollars", "close"),
        "volume": _num(c, "volume_fp", "volume"),
        "open_interest": _num(c, "open_interest_fp", "open_interest"),
        "fetched_at": now,
    }


def fetch_candles_batch(tickers: list[str], start_ts: int, end_ts: int, period_minutes: int = 60) -> list[dict]:
    """Live (non-archived) markets: up to ~100 tickers in one request."""
    data = get_json(f"{KALSHI_BASE}/markets/candlesticks", {
        "market_tickers": ",".join(tickers), "start_ts": start_ts, "end_ts": end_ts,
        "period_interval": period_minutes})
    now = utcnow()
    return [_parse_candle(m["market_ticker"], c, now)
            for m in data.get("markets", []) for c in m.get("candlesticks", [])]


def fetch_candles(ticker: str, series_ticker: str, start_ts: int, end_ts: int,
                  historical: bool, period_minutes: int = 60) -> list[dict]:
    if historical:
        url = f"{KALSHI_BASE}/historical/markets/{ticker}/candlesticks"
    else:
        url = f"{KALSHI_BASE}/series/{series_ticker}/markets/{ticker}/candlesticks"
    params = {"start_ts": start_ts, "end_ts": end_ts, "period_interval": period_minutes}
    try:
        data = get_json(url, params)
    except Exception:
        # A market may have moved to the historical archive since we listed it: try the other path.
        alt = (f"{KALSHI_BASE}/series/{series_ticker}/markets/{ticker}/candlesticks" if historical
               else f"{KALSHI_BASE}/historical/markets/{ticker}/candlesticks")
        try:
            data = get_json(alt, params)
        except Exception:
            return []
    now = utcnow()
    return [_parse_candle(ticker, c, now) for c in data.get("candlesticks", [])]


def ingest_series(conn, series_ticker: str, category: str, include_history: bool = True) -> int:
    """Store every market (open, settled, and archived) for a series."""
    rows = {}
    if include_history:
        for m in iter_markets(series_ticker, historical=True):
            rows[m["ticker"]] = market_row(m, series_ticker, category)
    for status in ("settled", "open"):
        for m in iter_markets(series_ticker, status=status):
            rows[m["ticker"]] = market_row(m, series_ticker, category)
    return upsert(conn, "markets", rows.values())


def snapshot_open_markets(conn, series_ticker: str) -> int:
    ts = utcnow()
    rows = [{
        "ticker": m["ticker"], "snapshot_ts": ts,
        "last_price": _num(m, "last_price_dollars"), "yes_bid": _num(m, "yes_bid_dollars"),
        "yes_ask": _num(m, "yes_ask_dollars"), "volume": _num(m, "volume_fp"),
        "open_interest": _num(m, "open_interest_fp"),
    } for m in iter_markets(series_ticker, status="open")]
    return upsert(conn, "market_snapshots", rows)


def ingest_candles(conn, jobs: list[tuple], workers: int = 2) -> int:
    """jobs = [(ticker, series_ticker, fetch_start, end_ts[, keep_from])].

    Kalshi only returns candles when the window starts at/before the market's first candle, so
    callers pass fetch_start = market open time and keep_from = the earliest hour we store."""
    jobs = [j if len(j) == 5 else (*j, j[2]) for j in jobs]
    keep = {j[0]: j[4] for j in jobs}
    cutoff = get_json(KALSHI_BASE + "/historical/cutoff").get("market_settled_ts")
    cutoff_ts = int(datetime.fromisoformat(cutoff.replace("Z", "+00:00")).timestamp()) if cutoff else 0

    def work(job):
        ticker, series, start, end, keep_from = job
        rows = fetch_candles(ticker, series, start, end, historical=end < cutoff_ts)
        return [r for r in rows if r["end_ts"] >= keep_from]

    total = 0
    # Markets still on the live API: fetch in batches of 50 (one request each).
    live = [j for j in jobs if j[3] >= cutoff_ts + 86400]
    jobs = [j for j in jobs if j[3] < cutoff_ts + 86400]
    for i in range(0, len(live), 50):
        chunk = live[i:i + 50]
        try:
            rows = fetch_candles_batch([j[0] for j in chunk], min(j[2] for j in chunk), max(j[3] for j in chunk))
            rows = [r for r in rows if r["end_ts"] >= keep[r["ticker"]]]
            total += upsert(conn, "candles", rows)
            got = {r["ticker"] for r in rows}
            jobs += [j for j in chunk if j[0] not in got]  # anything missing: retry one by one
        except Exception:
            jobs += chunk
    print(f"  candles: {len(live)} live markets batched, {len(jobs)} archived one-by-one", flush=True)
    upsert(conn, "candle_fetch_log", [{"ticker": j[0], "fetched_upto": int(j[3]), "fetched_at": utcnow()}
                                      for j in live if j not in jobs])
    with ThreadPoolExecutor(workers) as pool:
        batch, log_rows = [], []
        for i, (job, rows) in enumerate(zip(jobs, pool.map(work, jobs)), 1):
            batch.extend(rows)
            log_rows.append({"ticker": job[0], "fetched_upto": int(job[3]), "fetched_at": utcnow()})
            if i % 250 == 0:
                print(f"  candles: {i}/{len(jobs)} markets", flush=True)
            if len(batch) > 1000:
                total += upsert(conn, "candles", batch)
                upsert(conn, "candle_fetch_log", log_rows)
                batch, log_rows = [], []
        total += upsert(conn, "candles", batch)
        upsert(conn, "candle_fetch_log", log_rows)
    return total


def to_ts(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())
