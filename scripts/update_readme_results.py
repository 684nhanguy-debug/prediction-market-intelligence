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
LABELS = {"blend": "Blend (market-anchored)", "raw_model": "Raw model (stats only)",
          "longshot_fade": "Longshot fade (rules)"}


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
              "| Strategy | Trades | Win rate | ROI on stake | Total return | Max drawdown | Sharpe | Sortino |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in LABELS.items():
        s = f"strategy:{k}"
        n = get(s, "trades")
        if pd.isna(n) or n == 0:
            lines.append(f"| {label} | 0 | – | – | – | – | – | – |")
            continue
        lines.append(f"| {label} | {int(n):,} | {get(s, 'win_rate'):.0%} | {pct(get(s, 'roi'))} | "
                     f"{pct(get(s, 'total_return'))} | {get(s, 'max_drawdown'):.1%} | "
                     f"{get(s, 'sharpe'):.2f} | {get(s, 'sortino'):.2f} |")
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
