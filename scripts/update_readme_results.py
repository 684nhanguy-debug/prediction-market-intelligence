"""Rewrite the results section of README.md from the latest backtest in data/pmi.db.

    python scripts/update_readme_results.py
"""
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DB_PATH  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LABELS = {"blend": "Blend", "raw_model": "Raw model", "longshot_fade": "Longshot fade"}


def main() -> None:
    m = pd.read_sql_query("SELECT * FROM backtest_metrics", sqlite3.connect(DB_PATH))
    bt = pd.read_sql_query("SELECT category, league, decision_ts FROM backtest_predictions", sqlite3.connect(DB_PATH))
    get = lambda s, k: m.loc[(m.scope == s) & (m.metric == k), "value"].squeeze() \
        if ((m.scope == s) & (m.metric == k)).any() else float("nan")
    pct = lambda x: "–" if pd.isna(x) else f"{x:+.1%}"
    lines = [f"Out-of-sample window: **{bt.decision_ts.min()[:10]} → {bt.decision_ts.max()[:10]}**, "
             f"**{int(get('all', 'markets')):,} resolved Kalshi markets**. Run at {m.run_at.iloc[0]} UTC.", "",
             "**Forecast accuracy** (Brier score, lower is better)", "",
             "| Scope | Markets | Mine (blend) | Market | Stats-only model |", "|---|---:|---:|---:|---:|"]
    scopes = ["all"] + sorted(bt.category.unique()) + sorted(bt.league.unique())
    for s in scopes:
        if pd.isna(get(s, "markets")):
            continue
        name = {"all": "**All**"}.get(s, s.upper() if s.islower() else s)
        lines.append(f"| {name} | {int(get(s, 'markets')):,} | {get(s, 'brier_model'):.4f} | "
                     f"{get(s, 'brier_market'):.4f} | {get(s, 'brier_fundamental'):.4f} |")
    lines += ["", "**Paper trading** ($10,000 bankroll per strategy, after Kalshi fees and the bid/ask spread)", "",
              "| Strategy | Fills | Orders | Filled | Win rate | ROI on stake | ROI 95% range | P(loss) | "
              "Profitable quarters | Total return | Max DD | Sharpe | Verdict |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    verdicts = {2: "✅ Real edge", 1: "⚠️ Inconclusive", 0: "❌ No edge"}
    for k, label in LABELS.items():
        for f in ("ideal", "realistic", "strict"):
            sc, cc = f"strategy:{k}@{f}", f"confidence:{k}@{f}"
            n = get(sc, "trades")
            if pd.isna(n) or n == 0:
                lines.append(f"| {label} | {f} | {int(get(sc, 'orders') or 0):,} | 0 | – | – | – | – | – | – | – | – | ❌ No trades |")
                continue
            lines.append(
                f"| {label} | {f} | {int(get(sc, 'orders')):,} | {int(n):,} | {get(sc, 'win_rate'):.0%} | "
                f"{pct(get(sc, 'roi'))} | {pct(get(cc, 'roi_ci_low'))} to {pct(get(cc, 'roi_ci_high'))} | "
                f"{get(cc, 'p_loss'):.0%} | {int(get(cc, 'periods_positive'))}/{int(get(cc, 'periods_counted'))} | "
                f"{pct(get(sc, 'total_return'))} | {get(sc, 'max_drawdown'):.1%} | {get(sc, 'sharpe'):.2f} | "
                f"{verdicts.get(int(get(cc, 'verdict_code')), '?')} |")
    gap = lambda n: (f"{get('all', n + '_brier_gap'):+.4f} (95% range {get('all', n + '_gap_ci_low'):+.4f} to "
                     f"{get('all', n + '_gap_ci_high'):+.4f})")
    lines += ["", f"Brier score minus the market's (negative = more accurate than the market): blend {gap('blend')}, "
                  f"stats-only model {gap('stats')}."]
    block = START + "\n" + "\n".join(lines) + "\n" + END
    readme = (ROOT / "README.md").read_text()
    if START in readme:
        readme = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: block, readme, flags=re.S)
    else:
        readme = readme.replace("_RESULTS_TABLE_", block)
    (ROOT / "README.md").write_text(readme)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
