"""Kalshi trade history ("the tape") around each decision, used to test whether a paper trade
could really have been filled.

For each market we only need the first few hours after our decision. Individual trades are
summed into buckets of (hour after decision, which side the buyer took, price), which keeps the
database small while preserving everything the fill model needs.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from src.config import KALSHI_BASE
from src.data.db import upsert, utcnow
from src.data.http import get_json

TAPE_HOURS = 2  # the realistic fill model looks 2h ahead, the strict one 1h


def _ts(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


def fetch_trades(ticker: str, start_ts: int, end_ts: int, historical: bool, max_pages: int = 2) -> list[dict]:
    """Up to `max_pages` x 1000 trades. Capping only ever UNDER-counts available liquidity
    (the conservative direction): 2,000 trades in a few hours means liquidity wasn't the issue."""
    paths = ["/historical/trades", "/markets/trades"] if historical else ["/markets/trades", "/historical/trades"]
    for path in paths:  # fall back to the other archive only if this one doesn't know the market
        out, cursor = [], ""
        try:
            for _ in range(max_pages):
                data = get_json(KALSHI_BASE + path, {"ticker": ticker, "min_ts": start_ts, "max_ts": end_ts,
                                                     "limit": 1000, "cursor": cursor})
                out.extend(data.get("trades", []))
                cursor = data.get("cursor")
                if not cursor or not data.get("trades"):
                    break
            return out
        except Exception:
            continue
    return []


def aggregate(ticker: str, decision_ts: int, trades: list[dict]) -> list[dict]:
    buckets: dict[tuple, float] = defaultdict(float)
    for t in trades:
        hour = (_ts(t["created_time"]) - decision_ts) // 3600
        if not 0 <= hour < TAPE_HOURS:
            continue
        side = t.get("taker_side") or t.get("taker_outcome_side")
        price = float(t["yes_price_dollars"] if side == "yes" else t["no_price_dollars"])
        buckets[(int(hour), side, round(price, 2))] += float(t.get("count_fp") or t.get("count") or 0)
    return [{"ticker": ticker, "decision_ts": decision_ts, "hour_offset": h, "taker_side": s, "price": p,
             "contracts": c} for (h, s, p), c in buckets.items()]


def ingest_tape(conn, jobs: list[tuple[str, int]], cutoff_ts: int, log_every: int = 250) -> int:
    """jobs = [(ticker, decision_ts)]. Skips anything already fetched."""
    done = {(r[0], r[1]) for r in conn.execute("SELECT ticker, decision_ts FROM tape_fetch_log")}
    todo = [j for j in jobs if (j[0], int(j[1])) not in done]
    n = 0
    for i, (ticker, d) in enumerate(todo, 1):
        d = int(d)
        rows = aggregate(ticker, d, fetch_trades(ticker, d, d + TAPE_HOURS * 3600, historical=d < cutoff_ts))
        n += upsert(conn, "fill_tape", rows)
        conn.execute("INSERT OR REPLACE INTO tape_fetch_log VALUES (?,?,?)", (ticker, d, utcnow()))
        conn.commit()  # release the write lock before the next network call
        if i % log_every == 0:
            print(f"  tape: {i}/{len(todo)} markets", flush=True)
    conn.commit()
    return n
