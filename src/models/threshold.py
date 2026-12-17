"""Forecasters for "Will X be above / below / between K?" markets.

Each forecaster answers one question using only information available at `decision_ts`:
what is the mean (mu) and uncertainty (sigma) of the number that will be reported?
A probability for any strike then follows from a normal distribution, with the official
rounding applied (e.g. "above 0.2%" for CPI means the *reported* figure is >= 0.3, which is a
true value >= 0.25).
"""
from __future__ import annotations

import math
import re
from datetime import datetime

import numpy as np
import pandas as pd

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}


def parse_settlement_value(text) -> float | None:
    """Kalshi expiration values look like '38.3', '38.0 to 38.2', 'Above 39.0', 'Below 36.5'."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(text))]
    if not nums:
        return None
    t = str(text).lower()
    if "above" in t or "more than" in t:
        return nums[0] + 0.1
    if "below" in t or "less than" in t:
        return nums[0] - 0.1
    return sum(nums) / len(nums)


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def strike_prob(strike_type: str, floor: float | None, cap: float | None,
                mu: float, sigma: float, unit: float) -> float | None:
    """P(market resolves YES) for a normal(mu, sigma) quantity reported at precision `unit`."""
    h = unit / 2
    sigma = max(sigma, 1e-9)
    if strike_type == "greater" and floor is not None:
        p = 1 - norm_cdf((floor + h - mu) / sigma)
    elif strike_type == "less" and cap is not None:
        p = norm_cdf((cap - h - mu) / sigma)
    elif strike_type == "between" and floor is not None and cap is not None:
        p = norm_cdf((cap + h - mu) / sigma) - norm_cdf((floor - h - mu) / sigma)
    else:
        return None
    return float(min(max(p, 0.003), 0.997))


# ------------------------------------------------------------------ economics
def event_month(event_ticker: str) -> pd.Timestamp | None:
    m = re.search(r"-(\d{2})([A-Z]{3})(?:\d{2})?$", event_ticker) or re.search(r"-(\d{2})([A-Z]{3})", event_ticker)
    if not m or m.group(2) not in _MONTHS:
        return None
    return pd.Timestamp(2000 + int(m.group(1)), _MONTHS[m.group(2)], 1)


def transform(levels: pd.Series, kind: str) -> pd.Series:
    if kind == "mom":
        return (levels / levels.shift(1) - 1) * 100
    if kind == "yoy":
        return (levels / levels.shift(12) - 1) * 100
    if kind == "diff_jobs":
        return levels.diff() * 1000      # PAYEMS is in thousands
    return levels                        # level


def _point_forecast(y: pd.Series, kind: str, h: int) -> float:
    """Chosen by ablation (scripts/ablation_econ.py) on 2,336 Kalshi macro markets: for monthly
    changes (CPI MoM, payrolls) the trailing 12-month average beat 3-month, last-value and blended
    rules (Brier 0.1095 vs 0.1126 before); for levels (unemployment) "no change" beat a damped trend
    in both halves of the test period. Simple and stable wins over reactive here."""
    if kind in ("mom", "diff_jobs"):
        return float(y.tail(12).mean())
    return float(y.iloc[-1])


def _yoy_forecast(levels: pd.Series, h: int) -> float:
    """YoY inflation h months ahead, built from the (not seasonally adjusted) price index:
    project each future month's change = recent trend + that calendar month's usual seasonal
    pattern, compound onto the latest index, and compare with the index 12 months before target."""
    m = levels.pct_change().dropna()
    recent = m.tail(60)
    seasonal = (recent - recent.rolling(12, min_periods=6).mean()).groupby(recent.index.month).mean()
    trend = 0.5 * m.tail(12).mean() + 0.5 * (m.tail(3) - seasonal.reindex(m.tail(3).index.month).values).mean()
    idx, last = levels.iloc[-1], levels.index[-1]
    for k in range(1, h + 1):
        month = (last + pd.DateOffset(months=k)).month
        idx *= 1 + trend + seasonal.get(month, 0.0)
    base = levels.get(last + pd.DateOffset(months=h) - pd.DateOffset(months=12))
    return float((idx / base - 1) * 100) if base is not None and pd.notna(base) else float("nan")


def econ_forecast(levels: pd.Series, kind: str, target: pd.Timestamp, decision: pd.Timestamp,
                  lag_days: int) -> dict | None:
    """levels: FRED series indexed by observation month. Uses only months already published."""
    if decision.tzinfo is not None:  # FRED dates are timezone-naive
        decision = decision.tz_convert("UTC").tz_localize(None)
    known_levels = levels[levels.index + pd.Timedelta(days=lag_days) < decision]
    y = transform(known_levels, kind).dropna()
    if len(y) < 36:
        return None
    last = y.index[-1]
    h = (target.year - last.year) * 12 + target.month - last.month
    if h < 1 or h > 3:
        return None
    if kind == "yoy":
        lv = known_levels.dropna()
        mu = _yoy_forecast(lv, h)
        errs = []
        for i in range(max(72, len(lv) - 120), len(lv) - h + 1):
            actual = y.get(lv.index[i + h - 1])
            if actual is not None:
                errs.append(actual - _yoy_forecast(lv.iloc[:i], h))
        errs = np.array(errs)
        errs = errs[~np.isnan(errs)]
    else:
        mu = _point_forecast(y, kind, h)
        # sigma = how wrong this same forecaster was, at this horizon, over the last 10 years
        errs = []
        for i in range(max(24, len(y) - 120), len(y) - h + 1):
            errs.append(y.iloc[i + h - 1] - _point_forecast(y.iloc[:i], kind, h))
        errs = np.array(errs[-120:])
    # Drop extreme shocks (e.g. COVID 2020) so one episode doesn't dominate the uncertainty estimate.
    errs = errs[np.abs(errs) < 5 * np.median(np.abs(errs)) + 1e-9]
    sigma = float(np.sqrt(np.mean(errs ** 2))) if len(errs) else float(y.std())
    return {"mu": mu, "sigma": sigma, "last_value": float(y.iloc[-1]), "last_month": str(last.date()),
            "horizon_months": h, "trailing_3": float(y.tail(3).mean())}


# ------------------------------------------------------------------ weather
def weather_forecast(raw_high: float, past_errors: pd.Series) -> dict:
    """raw_high: model forecast of the daily high. past_errors: (actual - forecast) for earlier days,
    used to correct the station's bias and size the uncertainty."""
    # 30 days won the ablation (scripts/ablation_weather.py): Brier 0.1327 vs 0.1353 for 90 days and
    # 0.1477 with no bias correction, better in both halves of the test period.
    e = past_errors.dropna().tail(30)
    if len(e) >= 20:
        bias, sigma = float(e.mean()), float(max(e.std(), 1.0))
    else:
        bias, sigma = 0.0, 2.5
    return {"mu": raw_high + bias, "sigma": sigma, "raw_forecast": raw_high, "bias_correction": bias,
            "error_days": int(len(e))}


# ------------------------------------------------------------------ politics
def approval_forecast(history: pd.Series, target_ts: pd.Timestamp) -> dict | None:
    """history: RCP approval average by settlement time (from earlier Kalshi settlements, so it's
    data we genuinely had). Random walk: mu = last value, sigma grows with sqrt(days ahead)."""
    h = history.dropna().sort_index()
    if len(h) < 8:
        return None
    # Observations can be days apart (Kalshi's approval markets settle weekly): scale each change
    # by its gap so the volatility is per day, then grow it with sqrt(days ahead).
    h = h.tail(40)
    gaps = h.index.to_series().diff().dt.total_seconds().div(86400).iloc[1:]
    per_day_var = (h.diff().iloc[1:] ** 2 / gaps.clip(lower=0.5)).mean()
    days = max((target_ts - h.index[-1]).total_seconds() / 86400, 0.5)
    sigma = float(max(math.sqrt(per_day_var), 0.03) * math.sqrt(days))
    return {"mu": float(h.iloc[-1]), "sigma": sigma, "last_value": float(h.iloc[-1]),
            "last_seen": str(h.index[-1]), "days_ahead": round(days, 2)}
