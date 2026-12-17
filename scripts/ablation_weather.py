"""Which weather-forecast settings are most accurate? Scores the distribution-based probability
(before any market blending) on every resolved temperature market since the backtest start.

    python scripts/ablation_weather.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.backtest.threshold as TH  # noqa: E402
from src.backtest import metrics as M  # noqa: E402
from src.data.db import connect  # noqa: E402
from src.models import threshold as MT  # noqa: E402

ORIG = MT.weather_forecast


def variant(window: int | None, sigma_scale: float = 1.0, fixed_sigma: float | None = None):
    def wf(raw_high, past_errors):
        e = past_errors.dropna().tail(window or 1)
        if window and len(e) >= 20:
            bias, sigma = float(e.mean()), float(max(e.std(), 1.0))
        else:
            bias, sigma = 0.0, 2.5
        if fixed_sigma:
            sigma = fixed_sigma
        return {"mu": raw_high + bias, "sigma": sigma * sigma_scale, "raw_forecast": raw_high,
                "bias_correction": bias, "error_days": int(len(e))}
    return wf


VARIANTS = {
    "no bias correction (σ=2.5)": variant(None),
    "bias 30d": variant(30), "bias 60d": variant(60), "bias 90d (current)": variant(90),
    "bias 180d": variant(180), "bias 365d": variant(365),
    "bias 90d, σ×0.8": variant(90, 0.8), "bias 90d, σ×1.2": variant(90, 1.2),
    "bias 60d, σ×0.8": variant(60, 0.8), "bias 30d, σ×0.8": variant(30, 0.8),
}


def main():
    conn = connect()
    TH.LIVE_BAND = (0.0, 1.0)                     # score every strike, not just the live ones
    TH.THRESHOLD_SERIES = {k: v for k, v in TH.THRESHOLD_SERIES.items() if v["kind"] == "temp"}
    out = None
    for name, fn in VARIANTS.items():
        TH.weather_forecast = fn
        c = TH.candidates(conn)[["ticker", "decision_ts", "outcome", "fundamental_prob"]]
        c = c.rename(columns={"fundamental_prob": name})
        out = c if out is None else out.merge(c[["ticker", name]], on="ticker")
    half = out["decision_ts"] < out["decision_ts"].median()
    rows = [{"variant": n, "brier": M.brier(out[n], out.outcome), "logloss": M.log_loss(out[n], out.outcome),
             "brier_1st_half": M.brier(out.loc[half, n], out.loc[half, "outcome"]),
             "brier_2nd_half": M.brier(out.loc[~half, n], out.loc[~half, "outcome"])} for n in VARIANTS]
    print(f"{len(out):,} weather markets")
    print(pd.DataFrame(rows).sort_values("brier").to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
