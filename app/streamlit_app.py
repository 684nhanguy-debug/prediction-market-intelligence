"""Streamlit dashboard. Run locally with:   streamlit run app/streamlit_app.py

It reads data/pmi.db. On Streamlit Cloud the database isn't in the main branch (the daily job
publishes it to the `data` branch), so the app downloads it from PMI_DB_URL on startup.
"""
from __future__ import annotations

import gzip
import json
import os
import tempfile
import sqlite3
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backtest import metrics as M  # noqa: E402
from src.signals.rules import longshot_bias_table  # noqa: E402

DEFAULT_DB_URL = ("https://raw.githubusercontent.com/684nhanguy-debug/"
                  "prediction-market-intelligence/data/pmi.db.gz")
MODEL_C, MARKET_C, FUND_C = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
GOOD_C, BAD_C, GRID_C = "#008a17", "#ec4647", "rgba(128,128,128,0.18)"

st.set_page_config(page_title="Prediction Market Intelligence", page_icon="📈", layout="wide")


@st.cache_resource(ttl=3600)
def db_path() -> str:
    local = ROOT / "data" / "pmi.db"
    if local.exists() and not os.getenv("PMI_FORCE_DOWNLOAD"):
        return str(local)
    try:
        url = os.getenv("PMI_DB_URL") or st.secrets.get("PMI_DB_URL", DEFAULT_DB_URL)
    except Exception:  # no secrets file configured
        url = os.getenv("PMI_DB_URL") or DEFAULT_DB_URL
    tmp = Path(tempfile.gettempdir()) / "pmi.db"
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = resp.read()
    tmp.write_bytes(gzip.decompress(raw) if url.endswith(".gz") else raw)
    return str(tmp)


@st.cache_data(ttl=900)
def q(sql: str) -> pd.DataFrame:
    with sqlite3.connect(db_path()) as c:
        return pd.read_sql_query(sql, c)


def style(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    layout = dict(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  legend=dict(orientation="h", y=1.08, x=0))
    fig.update_layout(**{**layout, **kw})
    fig.update_xaxes(gridcolor=GRID_C, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_C, zeroline=False)
    return fig


st.title("Prediction Market Intelligence Engine")
st.caption("My own probabilities for Kalshi event contracts (sports, economics, weather, politics) vs. the market's. **Paper trading only**, "
           "nothing here is financial advice.")

metrics = q("SELECT scope, metric, value, run_at FROM backtest_metrics")
mget = lambda s, k: metrics.loc[(metrics.scope == s) & (metrics.metric == k), "value"].squeeze() \
    if not metrics.empty and ((metrics.scope == s) & (metrics.metric == k)).any() else np.nan
last_run = q("SELECT MAX(as_of) AS t FROM predictions")["t"].iloc[0]
st.caption(f"Last pipeline run: {last_run or 'n/a'} UTC · backtest run: "
           f"{metrics['run_at'].iloc[0] if len(metrics) else 'n/a'} UTC")

tab_today, tab_perf, tab_sig, tab_about = st.tabs(["Today's mispricings", "Performance", "Signals", "Method & data"])

# ------------------------------------------------------------------ TODAY
with tab_today:
    preds = q("""SELECT p.*, m.title, m.yes_sub_title, m.close_time FROM predictions p
                 JOIN markets m USING(ticker)
                 WHERE p.as_of = (SELECT MAX(as_of) FROM predictions)""")
    if preds.empty:
        st.info("No open markets were priced on the last run.")
    else:
        preds["factors_d"] = preds["factors"].apply(json.loads)
        preds["matchup"] = preds["factors_d"].apply(lambda d: d.get("matchup") or d.get("label"))
        preds["league"] = preds["factors_d"].apply(lambda d: d["league"].upper())
        preds["start"] = pd.to_datetime(preds["factors_d"].apply(lambda d: d["start_time"]), utc=True, format="ISO8601")
        f0, f1, f2 = st.columns([1.3, 1, 2])
        source = f0.radio("Measure edge with", ["Blend (market-anchored)", "Stats-only model"],
                          help="The blend is what the main strategy trades. The stats-only model shows where "
                               "my raw model disagrees with the market (it loses money when trusted outright).")
        thr = f1.slider("Edge threshold (percentage points)", 1, 25, 5) / 100
        cats = sorted(preds["category"].unique())
        cat = f2.multiselect("Category", cats, default=cats)
        view = preds[preds["category"].isin(cat)].copy()
        if source == "Stats-only model":
            view["model_prob"] = view["factors_d"].apply(lambda d: d["fundamental_prob"])
            view["edge"] = view["model_prob"] - view["market_prob"]
        view["abs_edge"] = view["edge"].abs()
        flagged = view[view["abs_edge"] > thr].sort_values("abs_edge", ascending=False)

        c1, c2, c3 = st.columns(3)
        c1.metric("Open markets priced", len(view))
        c2.metric(f"Flagged (|edge| > {thr:.0%})", len(flagged))
        c3.metric("Largest edge", f"{view['abs_edge'].max():.1%}" if len(view) else "-")

        def pick(r):
            if r["category"] != "sports":
                return f"BUY {'YES' if r['edge'] > 0 else 'NO'}: {r['title']}"
            home = r["yes_sub_title"]
            return f"BUY YES {home} wins" if r["edge"] > 0 else f"BUY NO (= {r['matchup'].split(' @ ')[0]} wins)"

        if flagged.empty:
            st.success("No market clears the threshold today: the blend agrees with the crowd, which is the usual "
                       "case (see Performance). Switch to the stats-only model to see where my raw model disagrees.")
        for _, r in flagged.iterrows():
            f = r["factors_d"]
            with st.container(border=True):
                a, b, c, d = st.columns([3, 1, 1, 1])
                a.markdown(f"**{r['matchup']}** · {r['league']} · {r['start'].strftime('%a %b %d %H:%M')} UTC  \n"
                           f"Market: *{r['title']}* · `{r['ticker']}`  \n**Paper pick:** {pick(r)}")
                b.metric("My prob.", f"{r['model_prob']:.1%}")
                c.metric("Market", f"{r['market_prob']:.1%}")
                d.metric("Edge", f"{r['edge']:+.1%}")
                if f.get("kind") == "threshold":
                    with st.expander("Why? The forecast behind it"):
                        det = f["detail"]
                        st.markdown(f"**{det['label']}** · forecast mean **{det['mu']:.3g}**, uncertainty (1 s.d.) "
                                    f"**{det['sigma']:.3g}** → P(YES) from the distribution: **{f['fundamental_prob']:.1%}**. "
                                    f"Blend weights (log-odds): market {f['blend_weights']['market']:.2f}, "
                                    f"model {f['blend_weights']['model']:.2f}.")
                        st.json({k: v for k, v in det.items() if k not in ("label",)}, expanded=False)
                        st.markdown(f"Source: [Kalshi]({f['kalshi_url']})")
                    continue
                with st.expander("Why? Factors, injuries & news"):
                    fac = pd.DataFrame(f["model"])
                    fac["pushes toward"] = np.where(fac["impact"] > 0, f"{r['yes_sub_title']} (YES)", "opponent (NO)")
                    st.markdown(f"Stats-only model: **{f['fundamental_prob']:.1%}** home win. Blend weights "
                                f"(log-odds): market {f['blend_weights']['market']:.2f}, model {f['blend_weights']['model']:.2f}.")
                    st.dataframe(fac, hide_index=True, width="stretch")
                    for side in ("home", "away"):
                        ctx = f[side]
                        st.markdown(f"**{side.title()}**: {ctx['injuries_out']} players listed *Out* · "
                                    f"news sentiment (3d VADER): {ctx['news_sentiment'] if ctx['news_sentiment'] is not None else 'n/a'} "
                                    f"from {ctx['news_count']} headlines")
                        for n in ctx["news_flags"]:
                            st.markdown(f"- [{n['title']}]({n['link']}) · `{n['flags']}`")
                    st.markdown(f"Sources: [Kalshi]({f['kalshi_url']}) · "
                                f"[ESPN game page](https://www.espn.com/{f['league']}/game/_/gameId/{f['espn_game_id']})")
        ls = q("""SELECT t.ticker, m.title, t.side, t.price, t.contracts, t.cost, t.market_prob,
                         t.model_prob AS adjusted_prob, t.edge FROM paper_trades t JOIN markets m USING(ticker)
                  WHERE t.mode='live:longshot_fade' AND t.status='open' ORDER BY ABS(t.edge) DESC""")
        st.markdown(f"**Longshot-fade paper positions open now** ({len(ls)}): the rules-based strategy that "
                    "was profitable in the backtest. It sells overpriced longshots / buys underpriced favorites.")
        if len(ls):
            st.dataframe(ls, hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.3f")
                                        for k in ["price", "market_prob", "adjusted_prob", "edge"]}
                         | {"cost": st.column_config.NumberColumn(format="$%.2f")})
        with st.expander(f"All {len(view)} priced markets"):
            st.dataframe(view[["matchup", "league", "start", "yes_sub_title", "model_prob", "market_prob", "edge",
                               "yes_bid", "yes_ask"]].sort_values("start"), hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                        ["model_prob", "market_prob", "edge", "yes_bid", "yes_ask"]})

# ------------------------------------------------------------------ PERFORMANCE
STRATS = {"blend": ("Blend (market-anchored)", MODEL_C),
          "raw_model": ("Raw model (stats only)", MARKET_C),
          "longshot_fade": ("Longshot fade (rules)", FUND_C)}

with tab_perf:
    bt = q("SELECT * FROM backtest_predictions")
    st.subheader("Walk-forward backtest (out-of-sample)")
    if bt.empty:
        st.info("Backtest has not run yet.")
    else:
        c = st.columns(4)
        c[0].metric("Markets tested", f"{int(mget('all', 'markets')):,}")
        c[1].metric("Brier: mine (blend)", f"{mget('all', 'brier_model'):.4f}",
                    f"{mget('all', 'brier_model') - mget('all', 'brier_market'):+.4f} vs market", delta_color="inverse")
        c[2].metric("Brier: market", f"{mget('all', 'brier_market'):.4f}")
        c[3].metric("Brier: stats-only model", f"{mget('all', 'brier_fundamental'):.4f}")

        st.markdown("**Strategies** (same markets, $10,000 paper bankroll each, after fees and spread)")
        srows = []
        for k, (label, _) in STRATS.items():
            sc = f"strategy:{k}"
            srows.append({"strategy": label, "trades": mget(sc, "trades"), "win rate": mget(sc, "win_rate"),
                          "ROI on stake": mget(sc, "roi"), "total return": mget(sc, "total_return"),
                          "max drawdown": mget(sc, "max_drawdown"), "Sharpe": mget(sc, "sharpe"),
                          "Sortino": mget(sc, "sortino"), "fees $": mget(sc, "fees")})
        pct = st.column_config.NumberColumn(format="percent")
        st.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch",
                     column_config={"win rate": pct, "ROI on stake": pct, "total return": pct, "max drawdown": pct,
                                    "trades": st.column_config.NumberColumn(format="%d"),
                                    "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                                    "Sortino": st.column_config.NumberColumn(format="%.2f"),
                                    "fees $": st.column_config.NumberColumn(format="$%.0f")})

        trades = q("SELECT * FROM paper_trades WHERE mode LIKE 'backtest:%'")
        left, right = st.columns(2)
        with left:
            st.markdown("**Paper P&L by strategy**")
            fig = go.Figure()
            for k, (label, color) in STRATS.items():
                t = trades[trades["mode"] == f"backtest:{k}"]
                if t.empty:
                    continue
                t = t.assign(closed=pd.to_datetime(t["closed_at"], utc=True, format="ISO8601")).sort_values("closed")
                fig.add_trace(go.Scatter(x=t["closed"], y=10_000 + t["pnl"].cumsum(), mode="lines", name=label,
                                         line=dict(color=color, width=2),
                                         hovertemplate=f"{label}: $%{{y:,.0f}}<extra></extra>"))
            fig.add_hline(y=10_000, line=dict(color="gray", dash="dot", width=1))
            if not fig.data:
                st.info("No strategy traded yet.")
            else:
                st.plotly_chart(style(fig, yaxis_title="Bankroll ($)"), width="stretch")
        with right:
            st.markdown("**Calibration** (when it says 70%, does it happen 70% of the time?)")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                                     line=dict(color="gray", dash="dot", width=1), hoverinfo="skip"))
            for name, col, color in [("Blend", "model_prob", MODEL_C), ("Market", "market_prob", MARKET_C),
                                     ("Stats-only", "fundamental_prob", FUND_C)]:
                ct = M.calibration_table(bt[col], bt["outcome"])
                fig.add_trace(go.Scatter(x=ct["predicted"], y=ct["actual"], mode="lines+markers", name=name,
                                         line=dict(color=color, width=2), marker=dict(size=8),
                                         customdata=ct["n"],
                                         hovertemplate=f"{name}: predicted %{{x:.0%}} → happened %{{y:.0%}} (n=%{{customdata}})<extra></extra>"))
            style(fig, hovermode="closest", xaxis_title="Predicted probability", yaxis_title="Observed frequency")
            fig.update_xaxes(tickformat=".0%", range=[0, 1]); fig.update_yaxes(tickformat=".0%", range=[0, 1])
            st.plotly_chart(fig, width="stretch")

        st.markdown("**Forecast accuracy by category** (lower is better)")
        rows = []
        for scope in ["all"] + sorted(bt["category"].unique()) + sorted(bt["league"].unique()):
            if pd.isna(mget(scope, "markets")):
                continue
            rows.append({"scope": scope.upper() if scope.islower() else scope, "markets": mget(scope, "markets"),
                         "Brier (blend)": mget(scope, "brier_model"), "Brier (market)": mget(scope, "brier_market"),
                         "Brier (stats only)": mget(scope, "brier_fundamental"),
                         "Log loss (blend)": mget(scope, "logloss_model"), "Log loss (market)": mget(scope, "logloss_market"),
                         "longshot-fade P&L $": mget(f"strategy:longshot_fade:{scope}", "pnl"),
                         "raw-model P&L $": mget(f"strategy:raw_model:{scope}", "pnl")})
        f4 = st.column_config.NumberColumn(format="%.4f")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={k: f4 for k in ["Brier (blend)", "Brier (market)", "Brier (stats only)",
                                                    "Log loss (blend)", "Log loss (market)"]}
                     | {"markets": st.column_config.NumberColumn(format="%d"),
                        "longshot-fade P&L $": st.column_config.NumberColumn(format="$%.0f"),
                        "raw-model P&L $": st.column_config.NumberColumn(format="$%.0f")})

        st.markdown("**Rolling Brier score** (300-market window, lower is better)")
        b = bt.assign(t=pd.to_datetime(bt["decision_ts"], utc=True, format="ISO8601")).sort_values("t")
        fig = go.Figure()
        for name, col, color in [("Blend", "model_prob", MODEL_C), ("Market", "market_prob", MARKET_C),
                                 ("Stats-only", "fundamental_prob", FUND_C)]:
            r = ((b[col] - b["outcome"]) ** 2).rolling(300, min_periods=150).mean()
            fig.add_trace(go.Scatter(x=b["t"], y=r, name=name, mode="lines", line=dict(color=color, width=2),
                                     hovertemplate=f"{name}: %{{y:.4f}}<extra></extra>"))
        st.plotly_chart(style(fig, 300), width="stretch")

        if not trades.empty:
            with st.expander(f"All {len(trades):,} backtest trades"):
                st.dataframe(trades[["mode", "ticker", "opened_at", "side", "contracts", "price", "fee", "cost",
                                     "model_prob", "market_prob", "edge", "result", "pnl"]]
                             .sort_values("opened_at", ascending=False), hide_index=True, width="stretch")

    live = q("SELECT * FROM paper_trades WHERE mode LIKE 'live:%' ORDER BY opened_at DESC")
    st.subheader("Live paper portfolios (forward test since launch)")
    if live.empty:
        st.info("No live paper trades yet. They appear as the daily job finds edges.")
    else:
        for k in ("blend", "longshot_fade"):
            lv = live[live["mode"] == f"live:{k}"]
            s_ = lv[lv["status"] == "settled"]
            c = st.columns(5)
            c[0].markdown(f"**{STRATS[k][0]}**")
            c[1].metric("Trades", len(lv)); c[2].metric("Open", int((lv["status"] == "open").sum()))
            c[3].metric("Realized P&L", f"${s_['pnl'].sum():,.2f}")
            c[4].metric("Win rate", f"{(s_['pnl'] > 0).mean():.0%}" if len(s_) else "-")
        st.dataframe(live.drop(columns=["trade_id"]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ SIGNALS
with tab_sig:
    sig = q("""SELECT s.*, m.title, m.yes_sub_title FROM signals s JOIN markets m USING(ticker)
               WHERE s.as_of = (SELECT MAX(as_of) FROM signals)""")
    st.subheader("Rules-based signals on today's open markets")
    if sig.empty:
        st.info("No signals fired on the last run.")
    else:
        names = {"momentum": "Sharp move / momentum", "volume_spike": "Volume spike",
                 "longshot": "Favorite-longshot flag", "divergence": "Model vs. market divergence"}
        cols = st.columns(4)
        for col, (k, label) in zip(cols, names.items()):
            col.metric(label, int((sig["signal"] == k).sum()))
        for k, label in names.items():
            sub = sig[sig["signal"] == k]
            if len(sub):
                st.markdown(f"**{label}**")
                st.dataframe(sub[["ticker", "title", "detail", "value"]], hide_index=True, width="stretch")

    st.subheader("Does the favorite-longshot bias exist on Kalshi?")
    bt = q("SELECT market_prob, outcome FROM backtest_predictions")
    if len(bt):
        both = pd.concat([bt.rename(columns={"market_prob": "p", "outcome": "y"}),
                          pd.DataFrame({"p": 1 - bt["market_prob"], "y": 1 - bt["outcome"]})])
        lt = longshot_bias_table(both["p"], both["y"])
        fig = go.Figure(go.Bar(x=lt["bucket"].astype(str), y=lt["mispricing"] * 100,
                               marker=dict(color=np.where(lt["mispricing"] >= 0, GOOD_C, BAD_C), cornerradius=4),
                               customdata=np.c_[lt["avg_price"], lt["win_rate"], lt["n"]],
                               hovertemplate="Price %{x}<br>avg price %{customdata[0]:.1%}, won %{customdata[1]:.1%} "
                                             "(n=%{customdata[2]})<br>gap %{y:+.1f} pts<extra></extra>"))
        st.plotly_chart(style(fig, 320, hovermode="closest", xaxis_title="Contract price bucket (1h before start)",
                              yaxis_title="Win rate minus price (pts)"), width="stretch")
        st.caption("Negative bars on cheap buckets = longshots win less often than their price implies (overpriced).")

# ------------------------------------------------------------------ ABOUT
with tab_about:
    counts = q("""SELECT (SELECT COUNT(*) FROM markets) AS markets, (SELECT COUNT(*) FROM candles) AS candles,
                         (SELECT COUNT(*) FROM games) AS games, (SELECT COUNT(*) FROM news) AS headlines,
                         (SELECT COUNT(DISTINCT fetched_at) FROM injuries) AS injury_snapshots""")
    st.dataframe(counts, hide_index=True)
    st.markdown("""
**How "my probability" is made.** A stats-only model (calibrated logistic regression + gradient
boosting, averaged) predicts each game from Elo, recent form, margins, strength of schedule,
home/away splits, rest, head-to-head and loss quality. A second small model learns, from earlier
Kalshi markets only, how much weight to give that view versus the market price.

**No look-ahead.** Features for a game are computed before that game's result is added. The
market price is the last hourly candle that closed 60+ minutes before start. Models are retrained
every 14 days on data available at that moment. Every live prediction is stored with a UTC timestamp.

**Trading rules.** Trade when |mine - market| > 5 points and it is still +EV after the spread and
Kalshi's fee (0.07·P·(1-P) per contract, rounded up). Size with 0.25x Kelly, max 2% of bankroll per
trade and 20% open per category.

Code: [GitHub repo](https://github.com/684nhanguy-debug/prediction-market-intelligence)
""")
