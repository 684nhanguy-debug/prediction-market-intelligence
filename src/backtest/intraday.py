"""Walk-forward test of the intraday weather model against the market at the same moment.

For every resolved temperature market and each decision hour (10am, noon, 2pm, 4pm local) we have
the market's quote at that time (intraday_quotes) and compute the model's probability using only
observations, forecasts and settlement history available before then. Then:
  * accuracy: Brier score / log loss, model vs market, per hour,
  * blend: the market-anchored blend, fitted only on markets settled before each 14-day window,
  * the resulting probabilities feed the same fee-, spread- and fill-aware trading simulation.
"""
from __future__ import annotations

import pandas as pd

from src.config import THRESHOLD_SERIES
from src.data.db import read_sql, unix_seconds
from src.features.matching import parse_event_date
from src.models.intraday_weather import IntradayWeather
from src.models.sports import MarketBlend


def build_rows(conn, hours=(10, 12, 14, 16)) -> pd.DataFrame:
    q = read_sql(conn, """SELECT i.*, m.series_ticker, m.event_ticker, m.strike_type, m.floor_strike,
                                 m.cap_strike, m.result, m.close_time, m.title
                          FROM intraday_quotes i JOIN markets m USING(ticker)
                          WHERE m.result IN ('yes','no')""")
    q = q[q["local_hour"].isin(hours)]
    out = []
    for series, g in q.groupby("series_ticker"):
        model = IntradayWeather(conn, series, THRESHOLD_SERIES[series])
        for (ev, hour), e in g.groupby(["event_ticker", "local_hour"]):
            day = parse_event_date(ev)
            if day is None:
                continue
            r = model.distribution(day.date(), int(hour))
            if r is None:
                continue
            draws, info = r
            for m in e.itertuples(index=False):
                p = model.strike_prob(draws, m.strike_type, m.floor_strike, m.cap_strike)
                if p is None:
                    continue
                out.append({"ticker": m.ticker, "event_ticker": ev, "series": series, "league": series,
                            "category": "weather", "local_hour": int(hour), "decision_ts": int(m.decision_ts),
                            "close_time": m.close_time, "market_prob": m.market_prob, "yes_bid": m.yes_bid,
                            "yes_ask": m.yes_ask, "fundamental_prob": p, "outcome": int(m.result == "yes"),
                            "expected_high": info["expected_high"], "obs_so_far": info["obs_so_far"],
                            "title": m.title})
    return pd.DataFrame(out).sort_values("decision_ts").reset_index(drop=True)


def walk_forward_blend(rows: pd.DataFrame, step_days: int = 14) -> pd.DataFrame:
    """Fit the market-anchored blend per decision hour, only on markets settled before each window."""
    out = []
    rows = rows.assign(settle_ts=unix_seconds(pd.to_datetime(rows["close_time"], utc=True, format="ISO8601")))
    for hour, g in rows.groupby("local_hour"):
        t, end, step = int(g["decision_ts"].min()), int(g["decision_ts"].max()), step_days * 86400
        while t <= end:
            w = g[(g["decision_ts"] >= t) & (g["decision_ts"] < t + step)].copy()
            if len(w):
                prior = g[g["settle_ts"] < t]
                blend = MarketBlend().fit(prior["market_prob"], prior["fundamental_prob"], prior["outcome"])
                w["model_prob"] = blend.predict(w["market_prob"].values, w["fundamental_prob"].values)
                w["blend_ready"] = blend.ok
                w["blend_c"] = blend.c
                out.append(w)
            t += step
    return pd.concat(out).sort_values("decision_ts").reset_index(drop=True)
