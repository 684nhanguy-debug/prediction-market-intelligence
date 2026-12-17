"""Point-in-time dataset + walk-forward for economics, weather and politics markets.

For every resolved market we pick a decision time, rebuild the forecast using only data that
existed before it, read the market price from the last candle before it, and record the outcome.
"""
from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.config import THRESHOLD_HISTORY_START, THRESHOLD_SERIES
from src.data.db import read_sql, unix_seconds
from src.features.market import market_state
from src.features.matching import parse_event_date
from src.models.sports import MarketBlend
from src.models.threshold import (approval_forecast, econ_forecast, event_month,
                                  parse_settlement_value, strike_prob, weather_forecast)

RESULT_LAG = 6 * 3600
LIVE_BAND = (0.02, 0.98)   # skip strikes the model already calls near-certain (untradeable, no info)


def _ts(iso) -> pd.Timestamp:
    return pd.Timestamp(iso).tz_convert("UTC") if pd.Timestamp(iso).tzinfo else pd.Timestamp(iso, tz="UTC")


def decision_time(cfg: dict, m: pd.Series, now: pd.Timestamp | None = None) -> pd.Timestamp | None:
    if now is not None:
        return now
    close, open_ = _ts(m["close_time"]), _ts(m["open_time"])
    if cfg["kind"] == "fred":
        d = close - pd.Timedelta(hours=24)
    elif cfg["kind"] == "temp":
        day = parse_event_date(m["event_ticker"])
        if day is None:
            return None
        d = pd.Timestamp(datetime(day.year, day.month, day.day, 1), tz=ZoneInfo(cfg["tz"])).tz_convert("UTC")
    else:
        d = close - pd.Timedelta(hours=18)
    d = max(d, open_ + pd.Timedelta(hours=2))
    return d if d < close else None


class Forecaster:
    """Loads each series' inputs once, then answers point-in-time forecast queries."""

    def __init__(self, conn, series: str, cfg: dict):
        self.cfg, self.series = cfg, series
        if cfg["kind"] == "fred":
            e = read_sql(conn, "SELECT obs_date, value FROM econ_series WHERE series_id=?", (cfg["fred"],))
            self.levels = pd.Series(e["value"].values, index=pd.to_datetime(e["obs_date"])).sort_index()
        settled = read_sql(conn, """SELECT event_ticker, close_time, expiration_value FROM markets
                                    WHERE series_ticker=? AND result IN ('yes','no')""", (series,))
        settled["value"] = settled["expiration_value"].map(parse_settlement_value)
        settled = settled.dropna(subset=["value"]).drop_duplicates("event_ticker")
        settled["close"] = pd.to_datetime(settled["close_time"], utc=True, format="ISO8601")
        self.settled = settled.sort_values("close")
        if cfg["kind"] == "temp":
            w = read_sql(conn, "SELECT target_date, source, forecast_high, fetched_at FROM weather_forecasts WHERE series_ticker=?",
                         (series,))
            self.prev = w[w["source"] == "openmeteo_prev1"].set_index("target_date")["forecast_high"]
            self.live = w[w["source"].str.startswith("openmeteo_live")].sort_values("fetched_at") \
                         .groupby("target_date")["forecast_high"].last()
            nws = w[w["source"].str.startswith("nws")].sort_values("fetched_at")
            self.nws = nws.groupby("target_date")["forecast_high"].last()
            s = self.settled.copy()
            s["date"] = s["event_ticker"].map(lambda e: parse_event_date(e).date().isoformat() if parse_event_date(e) else None)
            s["raw"] = s["date"].map(self.prev)
            s["err"] = s["value"] - s["raw"]
            self.errors = s.set_index("close")["err"]
        self._cache: dict = {}

    def forecast(self, event_ticker: str, decision: pd.Timestamp, close: pd.Timestamp, live: bool = False) -> dict | None:
        key = (event_ticker, decision)
        if key in self._cache:
            return self._cache[key]
        cfg, out = self.cfg, None
        if cfg["kind"] == "fred":
            target = event_month(event_ticker)
            if target is not None:
                out = econ_forecast(self.levels, cfg["transform"], target, decision, cfg["lag_days"])
        elif cfg["kind"] == "temp":
            day = parse_event_date(event_ticker)
            iso = day.date().isoformat() if day else None
            raw, src = (self.prev.get(iso), "Open-Meteo forecast issued ~24h earlier")
            if (raw is None or pd.isna(raw)) and live:
                raw, src = self.live.get(iso), "Open-Meteo latest forecast"
            if raw is not None and pd.notna(raw):
                errs = self.errors[self.errors.index < decision - pd.Timedelta(seconds=RESULT_LAG)]
                out = weather_forecast(float(raw), errs)
                out["source"] = src
                if live and iso in self.nws.index:
                    out["nws_forecast"] = float(self.nws[iso])
        else:
            hist = self.settled[self.settled["close"] < decision]
            out = approval_forecast(pd.Series(hist["value"].values, index=hist["close"]), close)
        self._cache[key] = out
        return out


def candidates(conn, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per market with decision time and our distribution-based probability.
    now=None -> resolved markets (backtest); now=Timestamp -> open markets (live)."""
    rows = []
    for series, cfg in THRESHOLD_SERIES.items():
        if now is None:
            mk = read_sql(conn, """SELECT * FROM markets WHERE series_ticker=? AND result IN ('yes','no')
                                   AND close_time >= ?""", (series, THRESHOLD_HISTORY_START[cfg["category"]]))
        else:
            mk = read_sql(conn, "SELECT * FROM markets WHERE series_ticker=? AND status IN ('active','open')", (series,))
        if mk.empty:
            continue
        fc = Forecaster(conn, series, cfg)
        for _, m in mk.iterrows():
            d = decision_time(cfg, m, now)
            if d is None or (now is not None and _ts(m["close_time"]) <= now):
                continue
            f = fc.forecast(m["event_ticker"], d, _ts(m["close_time"]), live=now is not None)
            if not f:
                continue
            p = strike_prob(m["strike_type"], m["floor_strike"], m["cap_strike"], f["mu"], f["sigma"], cfg["unit"])
            if p is None or (now is None and not LIVE_BAND[0] <= p <= LIVE_BAND[1]):
                continue
            rows.append({"ticker": m["ticker"], "event_ticker": m["event_ticker"], "series": series,
                         "league": series, "category": cfg["category"], "game_id": None,
                         "decision_ts": int(d.timestamp()), "close_time": m["close_time"], "open_time": m["open_time"],
                         "outcome": int(m["result"] == "yes") if m["result"] in ("yes", "no") else -1,
                         "fundamental_prob": p, "title": m["title"],
                         "detail": json.dumps({**f, "label": cfg["label"], "strike_type": m["strike_type"],
                                               "floor": m["floor_strike"], "cap": m["cap_strike"]}, default=str)})
    return pd.DataFrame(rows)


def walk_forward_thresholds(conn, step_days: int = 14) -> pd.DataFrame:
    cand = candidates(conn)
    if cand.empty:
        return cand
    candles = read_sql(conn, "SELECT * FROM candles WHERE ticker IN (%s)" % ",".join("?" * len(cand)),
                       tuple(cand["ticker"])) if len(cand) < 30000 else read_sql(conn, "SELECT * FROM candles")
    by_t = {t: c for t, c in candles.groupby("ticker")}
    states = []
    for r in cand.itertuples(index=False):
        c = by_t.get(r.ticker)
        st = market_state(c, r.decision_ts) if c is not None else None
        states.append(st)
    cand = cand[[s is not None for s in states]].copy()
    st_df = pd.DataFrame([s for s in states if s is not None], index=cand.index)
    ds = pd.concat([cand, st_df], axis=1).sort_values("decision_ts").reset_index(drop=True)

    out = []
    for cat, g in ds.groupby("category"):
        t, end, step, done = int(g["decision_ts"].min()), int(g["decision_ts"].max()), step_days * 86400, []
        while t <= end:
            w = g[(g["decision_ts"] >= t) & (g["decision_ts"] < t + step)].copy()
            if len(w):
                prior = pd.concat(done) if done else pd.DataFrame()
                if len(prior):  # only markets that had SETTLED before this window (outcome known)
                    prior = prior[unix_seconds(pd.to_datetime(prior["close_time"], utc=True, format="ISO8601")) < t]
                blend = MarketBlend().fit(prior.get("market_prob", []), prior.get("fundamental_prob", []),
                                          prior.get("outcome", []))
                w["model_prob"] = blend.predict(w["market_prob"].values, w["fundamental_prob"].values)
                w["blend_ready"] = blend.ok
                done.append(w)
            t += step
        out.extend(done)
    return pd.concat(out).reset_index(drop=True) if out else pd.DataFrame()


def candle_jobs(conn) -> list[tuple[str, str, int, int]]:
    cand = candidates(conn)
    if cand.empty:
        return []
    have = {r[0] for r in conn.execute("SELECT DISTINCT ticker FROM candles")}
    return [(r.ticker, r.series, int(_ts(r.open_time).timestamp()) - 3600, r.decision_ts, r.decision_ts - 30 * 3600)
            for r in cand.itertuples(index=False) if r.ticker not in have]
