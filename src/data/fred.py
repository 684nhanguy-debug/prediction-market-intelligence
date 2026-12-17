"""FRED economic data (St. Louis Fed).

Uses the official API when FRED_API_KEY is set; otherwise the public fredgraph CSV, which
needs no key. Both are free.
"""
from __future__ import annotations

import io

import pandas as pd

from src.config import FRED_API_KEY
from src.data.db import upsert, utcnow
from src.data.http import get_json, get_text


def fetch_series(series_id: str) -> pd.DataFrame:
    if FRED_API_KEY:
        data = get_json("https://api.stlouisfed.org/fred/series/observations",
                        {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json"})
        df = pd.DataFrame(data["observations"])[["date", "value"]]
    else:
        df = pd.read_csv(io.StringIO(get_text("https://fred.stlouisfed.org/graph/fredgraph.csv",
                                              {"id": series_id})))
        df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def ingest_fred(conn, series_ids: list[str]) -> int:
    n, now = 0, utcnow()
    for sid in series_ids:
        df = fetch_series(sid)
        n += upsert(conn, "econ_series", [{"series_id": sid, "obs_date": d, "value": float(v), "fetched_at": now}
                                          for d, v in zip(df["date"], df["value"])])
    return n
