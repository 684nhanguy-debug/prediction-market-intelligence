"""Which simple macro forecaster is most accurate for Kalshi's CPI / jobs / unemployment markets?

    python scripts/ablation_econ.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.backtest.threshold as TH  # noqa: E402
from src.backtest import metrics as M  # noqa: E402
from src.data.db import connect  # noqa: E402
from src.models import threshold as MT  # noqa: E402

ORIG = MT._point_forecast


def make(mom_rule: str, level_rule: str):
    def pf(y, kind, h):
        if kind in ("mom", "diff_jobs"):
            return {"last": float(y.iloc[-1]), "avg3": float(y.tail(3).mean()), "avg12": float(y.tail(12).mean()),
                    "blend": float(0.6 * y.tail(3).mean() + 0.4 * y.tail(12).mean())}[mom_rule]
        if level_rule == "random_walk":
            return float(y.iloc[-1])
        trend = (y.iloc[-1] - y.iloc[-4]) / 3 if len(y) >= 4 else 0.0
        return float(y.iloc[-1] + 0.5 * trend * h)
    return pf


VARIANTS = {f"changes={m}, levels={lv}": (m, lv) for m in ("blend", "avg3", "avg12", "last")
            for lv in ("damped_trend", "random_walk")}


def main():
    conn = connect()
    TH.LIVE_BAND = (0.0, 1.0)
    TH.THRESHOLD_SERIES = {k: v for k, v in TH.THRESHOLD_SERIES.items() if v["kind"] == "fred"}
    out = None
    for name, (m, lv) in VARIANTS.items():
        MT._point_forecast = make(m, lv)
        c = TH.candidates(conn)[["ticker", "series", "decision_ts", "outcome", "fundamental_prob"]]
        c = c.rename(columns={"fundamental_prob": name})
        out = c if out is None else out.merge(c[["ticker", name]], on="ticker")
    half = out["decision_ts"] < out["decision_ts"].median()
    rows = [{"variant": n, "brier": M.brier(out[n], out.outcome), "logloss": M.log_loss(out[n], out.outcome),
             "brier_1st_half": M.brier(out.loc[half, n], out.loc[half, "outcome"]),
             "brier_2nd_half": M.brier(out.loc[~half, n], out.loc[~half, "outcome"])} for n in VARIANTS]
    print(f"{len(out):,} economics markets")
    print(pd.DataFrame(rows).sort_values("brier").to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
