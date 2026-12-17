"""What the market believed at decision time, built only from candles that had closed by then."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MOMENTUM_LOOKBACK_H


def market_state(candles: pd.DataFrame, decision_ts: int) -> dict | None:
    """candles: one market's rows (end_ts, price_close, yes_bid_close, yes_ask_close, volume).
    Returns implied probability, quotes, momentum and volume stats as of `decision_ts`."""
    c = candles[candles["end_ts"] <= decision_ts].sort_values("end_ts")
    if c.empty:
        return None
    c = c.copy()
    c["price_close"] = c["price_close"].ffill()
    last = c.iloc[-1]
    bid, ask = last["yes_bid_close"], last["yes_ask_close"]
    valid_quote = pd.notna(bid) and pd.notna(ask) and 0 < bid < ask < 1
    if valid_quote:
        prob = (bid + ask) / 2
    elif pd.notna(last["price_close"]):
        prob = float(last["price_close"])
    else:
        return None
    if decision_ts - int(last["end_ts"]) > 6 * 3600:  # stale: nothing traded/quoted in 6h
        return None

    lookback = c[c["end_ts"] <= decision_ts - MOMENTUM_LOOKBACK_H * 3600]["price_close"].dropna()
    traded = c["price_close"].dropna()
    past_price = lookback.iloc[-1] if len(lookback) else (traded.iloc[0] if len(traded) else prob)
    vol = c["volume"].fillna(0)
    trailing = vol.iloc[:-1].tail(24)
    return {
        "market_prob": float(prob),
        "yes_bid": float(bid) if valid_quote else np.nan,
        "yes_ask": float(ask) if valid_quote else np.nan,
        "spread": float(ask - bid) if valid_quote else np.nan,
        "momentum": float(prob - past_price) if pd.notna(past_price) else 0.0,
        "last_hour_volume": float(vol.iloc[-1]),
        "volume_ratio": float(vol.iloc[-1] / trailing.mean()) if len(trailing) and trailing.mean() > 0 else np.nan,
        "quote_ts": int(last["end_ts"]),
    }
