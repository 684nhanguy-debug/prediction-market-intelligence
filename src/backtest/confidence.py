"""Is the edge real, or luck? Three checks on a strategy's backtest trades.

1. Bootstrap confidence interval for ROI. Trades on the same day aren't independent (one bad
   weather day can hit several cities), so we resample whole DAYS with replacement, recompute
   ROI each time, and read the 2.5th-97.5th percentiles. "P(loss)" is the share of resamples
   where the strategy lost money.
2. Stability: ROI in each calendar quarter. A real edge should show up in most periods, not
   just one lucky stretch.
3. A verdict that combines both with a minimum sample size.

The same day-block bootstrap is used to test whether my probabilities beat the market's Brier score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TRADES = 100
MIN_TRADES_PER_PERIOD = 20
VERDICTS = {2: "Real edge", 1: "Inconclusive", 0: "No edge"}


def _day(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True, format="ISO8601").dt.floor("D")


def bootstrap_roi(trades: pd.DataFrame, n_boot: int = 4000, seed: int = 7) -> dict:
    t = trades[trades["contracts"] > 0]
    if t.empty:
        return {"trades": 0}
    by_day = t.assign(day=_day(t["opened_at"])).groupby("day")[["pnl", "cost"]].sum()
    pnl, cost = by_day["pnl"].to_numpy(), by_day["cost"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by_day), size=(n_boot, len(by_day)))
    rois = pnl[idx].sum(axis=1) / np.maximum(cost[idx].sum(axis=1), 1e-9)
    return {"trades": int(len(t)), "days": int(len(by_day)), "roi": float(pnl.sum() / cost.sum()),
            "roi_ci_low": float(np.percentile(rois, 2.5)), "roi_ci_high": float(np.percentile(rois, 97.5)),
            "p_loss": float((rois <= 0).mean())}


def period_table(trades: pd.DataFrame, freq: str = "Q") -> pd.DataFrame:
    t = trades[trades["contracts"] > 0]
    if t.empty:
        return pd.DataFrame(columns=["period", "trades", "pnl", "cost", "roi"])
    per = _day(t["opened_at"]).dt.tz_localize(None).dt.to_period(freq).astype(str)
    g = t.assign(period=per).groupby("period").agg(trades=("pnl", "size"), pnl=("pnl", "sum"), cost=("cost", "sum"))
    g["roi"] = g["pnl"] / g["cost"]
    return g.reset_index()


def verdict(boot: dict, periods: pd.DataFrame) -> dict:
    big = periods[periods["trades"] >= MIN_TRADES_PER_PERIOD] if len(periods) else periods
    pos = int((big["roi"] > 0).sum()) if len(big) else 0
    n = int(len(big))
    if boot.get("trades", 0) == 0 or boot.get("roi", 0) <= 0:
        code = 0
    elif boot["trades"] >= MIN_TRADES and boot["roi_ci_low"] > 0 and n and pos / n >= 0.6:
        code = 2
    else:
        code = 1
    return {"periods_positive": pos, "periods_counted": n, "verdict_code": code}


def strategy_confidence(trades: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    boot = bootstrap_roi(trades)
    periods = period_table(trades)
    return {**boot, **verdict(boot, periods)}, periods


def bootstrap_brier_gap(preds: pd.DataFrame, a: str = "model_prob", b: str = "market_prob",
                        n_boot: int = 2000, seed: int = 11) -> dict:
    """Brier(a) - Brier(b) with a day-block 95% interval. Negative = `a` is more accurate."""
    d = preds.assign(day=pd.to_datetime(preds["decision_ts"], unit="s", utc=True).dt.floor("D")
                     if np.issubdtype(preds["decision_ts"].dtype, np.number)
                     else _day(preds["decision_ts"]))
    d = d.assign(gap=(d[a] - d["outcome"]) ** 2 - (d[b] - d["outcome"]) ** 2)
    g = d.groupby("day")["gap"].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    gaps = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return {"brier_gap": float(s.sum() / n.sum()), "gap_ci_low": float(np.percentile(gaps, 2.5)),
            "gap_ci_high": float(np.percentile(gaps, 97.5))}
