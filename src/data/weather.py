"""Weather forecasts for the stations Kalshi's temperature markets settle on.

* Open-Meteo "previous runs" API (free, no key): what the weather models predicted ~24h before
  each hour. This is the archive that makes an honest backtest possible: the value for day D was
  issued before day D began, so it was knowable at our decision time.
* NWS API (free, no key): the official forecast, snapshotted daily for live context.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.data.db import upsert, utcnow
from src.data.http import get_json


def previous_day_highs(lat: float, lon: float, tz: str, start: date, end: date) -> pd.Series:
    """Daily max of the forecast issued one day earlier, for each local date in [start, end]."""
    data = get_json("https://previous-runs-api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "hourly": "temperature_2m_previous_day1",
        "temperature_unit": "fahrenheit", "timezone": tz,
        "start_date": start.isoformat(), "end_date": end.isoformat()})
    h = pd.DataFrame({"time": pd.to_datetime(data["hourly"]["time"]),
                      "t": data["hourly"]["temperature_2m_previous_day1"]}).dropna()
    return h.groupby(h["time"].dt.date)["t"].max()


def forecast_highs(lat: float, lon: float, tz: str, days: int = 3) -> pd.Series:
    """Current forecast (used live for today/tomorrow, which have no 'previous run' yet)."""
    data = get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "daily": "temperature_2m_max",
        "temperature_unit": "fahrenheit", "timezone": tz, "forecast_days": days})
    return pd.Series(data["daily"]["temperature_2m_max"], index=pd.to_datetime(data["daily"]["time"]).date)


def nws_highs(lat: float, lon: float) -> pd.Series:
    point = get_json(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}")
    fc = get_json(point["properties"]["forecast"])
    out = {}
    for p in fc["properties"]["periods"]:
        if p.get("isDaytime"):
            out[pd.Timestamp(p["startTime"]).date()] = float(p["temperature"])
    return pd.Series(out)


def ingest_weather(conn, series: dict[str, dict], start: date) -> int:
    n, now, today = 0, utcnow(), date.today()
    for ticker, cfg in series.items():
        rows = []
        try:
            prev = previous_day_highs(cfg["lat"], cfg["lon"], cfg["tz"], start, today)
            rows += [{"series_ticker": ticker, "target_date": d.isoformat(), "source": "openmeteo_prev1",
                      "forecast_high": float(v), "issued_note": "issued ~24h before each hour", "fetched_at": now}
                     for d, v in prev.items()]
        except Exception as exc:
            print(f"  weather prev-runs failed for {ticker}: {exc}")
        try:
            fc = forecast_highs(cfg["lat"], cfg["lon"], cfg["tz"])
            rows += [{"series_ticker": ticker, "target_date": d.isoformat(), "source": f"openmeteo_live_{now[:10]}",
                      "forecast_high": float(v), "issued_note": f"fetched {now}", "fetched_at": now}
                     for d, v in fc.items()]
        except Exception as exc:
            print(f"  weather forecast failed for {ticker}: {exc}")
        try:
            nws = nws_highs(cfg["lat"], cfg["lon"])
            rows += [{"series_ticker": ticker, "target_date": d.isoformat(), "source": f"nws_{now[:10]}",
                      "forecast_high": float(v), "issued_note": f"fetched {now}", "fetched_at": now}
                     for d, v in nws.items()]
        except Exception as exc:
            print(f"  NWS failed for {ticker}: {exc}")
        n += upsert(conn, "weather_forecasts", rows)
    return n
