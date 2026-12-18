"""Research: can an intraday model (observations so far + forecast for the remaining hours) beat
Kalshi's temperature markets at 10am / noon / 2pm / 4pm local?

Result (Dec 2026, 33,686 market-hours across NYC, Chicago, Miami, Austin): no. Brier at 10am/noon/
2pm/4pm: market 0.089/0.079/0.052/0.026 vs model 0.128/0.124/0.106/0.080. The market was more
accurate at every hour in every city with 95% ranges far from zero;
the market-anchored blend learned ~0 weight for the model. Cause: free backtestable station data
is hourly, while active traders watch 1-5 minute feeds and the newest model runs, so the market
sees the day's peak first. The model is therefore NOT used in production.

    python scripts/evaluate_intraday_weather.py      (needs intraday data; see src/data/intraday.py)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backtest import metrics as M  # noqa: E402
from src.backtest.confidence import bootstrap_brier_gap  # noqa: E402
from src.backtest.intraday import build_rows, walk_forward_blend  # noqa: E402
from src.data.db import connect  # noqa: E402


def main():
    rows = walk_forward_blend(build_rows(connect()))
    print(f"{len(rows):,} market-hours over {rows.event_ticker.nunique():,} days")
    for hour, g in rows.groupby("local_hour"):
        gap = bootstrap_brier_gap(g, "fundamental_prob", "market_prob")
        print(f"{hour:2d}:00 local  market {M.brier(g.market_prob, g.outcome):.4f}  "
              f"intraday model {M.brier(g.fundamental_prob, g.outcome):.4f}  "
              f"gap {gap['brier_gap']:+.4f} [{gap['gap_ci_low']:+.4f}, {gap['gap_ci_high']:+.4f}]  "
              f"blend weight {g.blend_c.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()
