"""Forecast-quality and portfolio metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    p, y = np.clip(np.asarray(p, float), EPS, 1 - EPS), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(p, y, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    t = df.groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    return t.reset_index(drop=True)


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float(((equity - peak) / peak).min()) if len(equity) else 0.0


def sharpe_sortino(daily_returns: pd.Series, periods: int = 365) -> tuple[float, float]:
    r = daily_returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return 0.0, 0.0
    sharpe = r.mean() / r.std() * np.sqrt(periods)
    downside = r[r < 0].std()
    sortino = r.mean() / downside * np.sqrt(periods) if downside and downside > 0 else 0.0
    return float(sharpe), float(sortino)
