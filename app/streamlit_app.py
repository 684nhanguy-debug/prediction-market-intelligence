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
from src.models.threshold import event_month  # noqa: E402
from src.signals.rules import longshot_bias_table  # noqa: E402

DEFAULT_DB_URL = ("https://raw.githubusercontent.com/684nhanguy-debug/"
                  "prediction-market-intelligence/data/pmi.db.gz")
MODEL_C, MARKET_C, FUND_C = "#338ced", "#e76624", "#00a888"   # validated categorical slots 1-3 (dark steps)
GOOD_C, BAD_C, GRID_C = "#0aac23", "#eb6263", "rgba(255,255,255,0.07)"

st.set_page_config(page_title="Prediction Market Intelligence", page_icon="◆", layout="wide")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui  # noqa: E402

st.html(f"<style>{ui.CSS}</style>")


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
                  font=dict(family="Inter, system-ui, sans-serif", color="#c3cad5", size=12),
                  hoverlabel=dict(bgcolor="#151922", bordercolor="rgba(255,255,255,0.15)",
                                  font=dict(color="#eef1f5")),
                  legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_layout(**{**layout, **kw})
    fig.update_xaxes(gridcolor=GRID_C, zeroline=False)
    fig.update_yaxes(gridcolor=GRID_C, zeroline=False)
    return fig


metrics = q("SELECT scope, metric, value, run_at FROM backtest_metrics")
mget = lambda s, k: metrics.loc[(metrics.scope == s) & (metrics.metric == k), "value"].squeeze() \
    if not metrics.empty and ((metrics.scope == s) & (metrics.metric == k)).any() else np.nan
last_run = q("SELECT MAX(as_of) AS t FROM predictions")["t"].iloc[0]
updated = pd.Timestamp(last_run).tz_convert("America/New_York").strftime("%b %-d, %-I:%M %p ET") if last_run else "n/a"
st.html(ui.hero("Prediction Market Intelligence",
                "My probabilities for Kalshi contracts vs. the market's: sports, economics, weather, politics. "
                "Paper trading only.", f"Updated {updated}"))

tab_today, tab_perf, tab_sig, tab_about = st.tabs(["Live board", "Performance", "Signals", "Method & data"])

CATEGORIES = ["Sports", "Economics", "Weather", "Politics"]


def event_date(iso: str) -> str:
    return pd.Timestamp(iso).tz_convert("America/New_York").strftime("%a %b %-d")


# ------------------------------------------------------------------ LIVE BOARD
with tab_today:
    preds = q("""SELECT p.*, m.title, m.yes_sub_title, m.close_time, m.event_ticker, m.floor_strike, m.cap_strike,
                        g.home, g.away, g.home_name, g.away_name
                 FROM predictions p JOIN markets m USING(ticker)
                 LEFT JOIN market_game_map mg USING(ticker) LEFT JOIN games g ON g.game_id = mg.game_id
                 WHERE p.as_of = (SELECT MAX(as_of) FROM predictions)""")
    positions = q("""SELECT t.*, m.title FROM paper_trades t JOIN markets m USING(ticker)
                     WHERE t.mode LIKE 'live:%' AND t.status='open' AND t.contracts > 0
                     ORDER BY ABS(t.edge) DESC""")
    if preds.empty:
        st.html(ui.grid([], "No open markets were priced on the last run."))
    else:
        preds["factors_d"] = preds["factors"].apply(json.loads)
        c0, c1, c2 = st.columns([2.2, 1.4, 1.2])
        cat_pick = c0.segmented_control("Category", ["All"] + CATEGORIES, default="All", label_visibility="collapsed")
        source = c1.segmented_control("Edge source", ["Blend", "Stats-only"], default="Blend",
                                      label_visibility="collapsed",
                                      help="Blend = what the main strategy trades (anchored to the market). "
                                           "Stats-only = where my raw model disagrees (loses money if trusted outright).")
        thr = c2.slider("Edge threshold (percentage points)", 1, 25, 5,
                        help="Highlight markets where |mine − market| exceeds this many percentage points") / 100
        view = preds.copy()
        if source == "Stats-only":
            view["model_prob"] = view["factors_d"].apply(lambda d: d["fundamental_prob"])
            view["edge"] = view["model_prob"] - view["market_prob"]
        if cat_pick and cat_pick != "All":
            view = view[view["category"] == cat_pick.lower()]
        flagged = view[view["edge"].abs() > thr]

        verdict = mget("confidence:longshot_fade@realistic", "verdict_code")
        verdict_txt = {2: "Real edge", 1: "Inconclusive", 0: "No edge"}.get(int(verdict) if pd.notna(verdict) else -1, "—")
        st.html(ui.kpi_row([
            ui.kpi("Markets priced", f"{len(view):,}", f"{view['category'].nunique()} categories · live from Kalshi"),
            ui.kpi(f"Edges over {thr * 100:.0f} pts", f"{len(flagged):,}", f"measured with {source.lower()} model",
                   accent="rgba(51,140,237,0.30)" if len(flagged) else None),
            ui.kpi("Paper positions", f"{len(positions):,}", f"${positions['cost'].sum():,.0f} at risk" if len(positions) else "none open"),
            ui.kpi("Longshot edge", verdict_txt, "backtest, realistic fills",
                   accent="rgba(10,172,35,0.30)" if verdict_txt == "Real edge" else None),
        ]))
        st.html(ui.legend())

        def sports_cards(df):
            df = df.assign(start=pd.to_datetime(df["factors_d"].apply(lambda d: d["start_time"]), utc=True, format="ISO8601"),
                           flag=df["edge"].abs() > thr).sort_values(["flag", "start"], ascending=[False, True]).head(12)
            return [ui.sports_card({
                "league": r.factors_d["league"], "start": r.start, "home": r.home, "away": r.away,
                "home_name": r.home_name, "away_name": r.away_name, "model_prob": r.model_prob,
                "market_prob": r.market_prob, "edge": r.edge, "factors": r.factors_d.get("model", []),
                "home_ctx": r.factors_d.get("home"), "away_ctx": r.factors_d.get("away")}, thr)
                for r in df.itertuples() if isinstance(r.home, str)]

        def threshold_cards(df):
            cards = []
            events = []
            for ev, g in df.groupby("event_ticker"):
                g = g.sort_values(["floor_strike", "cap_strike"], na_position="first")
                live = g[(g["market_prob"] > 0.03) & (g["market_prob"] < 0.97)]
                rows = (live if len(live) >= 2 else g.nlargest(4, "market_prob")).head(5)
                det = rows.iloc[0]["factors_d"]["detail"]
                extra = []
                if det.get("nws_forecast") is not None:
                    extra.append(f"NWS {det['nws_forecast']:.0f}°")
                if det.get("last_value") is not None and "approval" in det["label"].lower():
                    extra.append(f"last reading {det['last_value']:.1f}")
                elif det.get("last_month"):
                    extra.append(f"last {pd.Timestamp(det['last_month']).strftime('%b')}: "
                                 f"{ui._fmt_value(det['label'], det['last_value'])}")
                label = det["label"]
                ref = event_month(ev) if g.iloc[0]["category"] == "economics" else None
                if ref is not None:
                    label = f"{label} · {ref.strftime('%b %Y')}"
                events.append((g["edge"].abs().max(), g.iloc[0]["close_time"], {
                    "label": label, "date_label": event_date(g.iloc[0]["close_time"]),
                    "mu": det["mu"], "sigma": det["sigma"], "extra": " · ".join(extra),
                    "rows": [{"label": r.yes_sub_title, "mine": r.model_prob, "market": r.market_prob,
                              "edge": r.edge} for r in rows.itertuples()]}))
            events.sort(key=lambda e: (0 if e[0] > thr else 1, e[1]))  # flagged first, then soonest
            return [ui.threshold_card(e[2], thr) for e in events[:12]]

        for cat in CATEGORIES:
            if cat_pick not in ("All", cat, None):
                continue
            df = view[view["category"] == cat.lower()]
            if df.empty:
                continue
            st.html(f'<div class="pmi pmi-section">{cat} <span style="color:#6f7785;font-weight:500">· '
                    f'{len(df)} markets</span></div>')
            st.html(ui.grid(sports_cards(df) if cat == "Sports" else threshold_cards(df)))

        st.html('<div class="pmi pmi-section">Open paper positions '
                '<span style="color:#6f7785;font-weight:500">· longshot fade</span></div>')
        st.html(ui.grid([ui.position_card(r) for r in positions.head(12).to_dict("records")],
                        "No open paper positions. Strategies only trade once their backtest edge is confirmed."))

        with st.expander("Why does the model think that? Factor breakdown for any market"):
            sports_v = view[view["category"] == "sports"].dropna(subset=["home"])
            if len(sports_v):
                opts = {f"{r.away} @ {r.home} · {r.factors_d['league'].upper()}": r for r in sports_v.itertuples()}
                pick = st.selectbox("Game", list(opts))
                r = opts[pick]
                f = r.factors_d
                fac = pd.DataFrame(f["model"]).rename(columns={"impact": "impact (log-odds)"})
                st.markdown(f"Stats-only model: **{f['fundamental_prob']:.1%}** home win · blend weight on my model "
                            f"**{f['blend_weights']['model']:.2f}** (the rest is the market price).")
                st.dataframe(fac, hide_index=True, width="stretch")
                for side in ("away", "home"):
                    ctx = f[side]
                    st.markdown(f"**{side.title()}**: {ctx['injuries_out']} listed *Out* · news tone (3 days) "
                                f"{ctx['news_sentiment'] if ctx['news_sentiment'] is not None else 'n/a'} "
                                f"from {ctx['news_count']} headlines")
                    for n in ctx["news_flags"]:
                        st.markdown(f"- [{n['title']}]({n['link']}) · `{n['flags']}`")
                st.markdown(f"[Kalshi]({f['kalshi_url']}) · "
                            f"[ESPN game page](https://www.espn.com/{f['league']}/game/_/gameId/{f['espn_game_id']})")
        with st.expander(f"All {len(view)} priced markets (table)"):
            st.dataframe(view[["ticker", "category", "title", "model_prob", "market_prob", "edge", "yes_bid",
                               "yes_ask"]].sort_values("edge", key=abs, ascending=False),
                         hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.3f") for k in
                                        ["model_prob", "market_prob", "edge", "yes_bid", "yes_ask"]})

# ------------------------------------------------------------------ PERFORMANCE
STRATS = {"blend": ("Blend (market-anchored)", MODEL_C),
          "raw_model": ("Raw model (stats only)", MARKET_C),
          "longshot_fade": ("Longshot fade (rules)", FUND_C)}

with tab_perf:
    bt = q("SELECT * FROM backtest_predictions")
    if bt.empty:
        st.html(ui.grid([], "Backtest has not run yet."))
    else:
        gap = mget("all", "blend_brier_gap")
        st.html(ui.kpi_row([
            ui.kpi("Markets backtested", f"{int(mget('all', 'markets')):,}",
                   f"{pd.to_datetime(bt['decision_ts'], format='ISO8601').min():%b %Y} – "
                   f"{pd.to_datetime(bt['decision_ts'], format='ISO8601').max():%b %Y} · out-of-sample"),
            ui.kpi("Brier · mine", f"{mget('all', 'brier_model'):.4f}", "blend, lower is better", accent="rgba(51,140,237,0.28)"),
            ui.kpi("Brier · market", f"{mget('all', 'brier_market'):.4f}", "Kalshi mid-price at decision"),
            ui.kpi("Mine vs. market", f"{gap:+.4f}" if pd.notna(gap) else "–",
                   (f"95% range {mget('all', 'blend_gap_ci_low'):+.4f} to {mget('all', 'blend_gap_ci_high'):+.4f}"
                    if pd.notna(gap) else "Brier difference")),
        ]))
        cards = []
        blurbs = {"blend": "Market price, nudged by my model only as far as history justifies",
                  "raw_model": "Trusts my stats model outright against the market",
                  "longshot_fade": "Fades the favorite-longshot bias measured on earlier markets"}
        for k, (label, color) in STRATS.items():
            sc, cc = f"strategy:{k}@realistic", f"confidence:{k}@realistic"
            cards.append(ui.strategy_card(label, blurbs[k], {
                "total_return": mget(sc, "total_return"), "trades": mget(sc, "trades"),
                "win_rate": mget(sc, "win_rate"), "sharpe": mget(sc, "sharpe"), "max_drawdown": mget(sc, "max_drawdown"),
                "roi_low": mget(cc, "roi_ci_low"), "roi_high": mget(cc, "roi_ci_high"),
                "verdict": int(mget(cc, "verdict_code")) if pd.notna(mget(cc, "verdict_code")) else None}, color))
        st.html('<div class="pmi pmi-section">Strategies · realistic fills, $10,000 paper bankroll each</div>')
        st.html(ui.grid(cards))
        st.html('<div class="pmi pmi-section">Details by fill model</div>')
        FILLS = {"Realistic": "realistic", "Strict": "strict", "Ideal (every order fills)": "ideal"}
        fill_label = st.radio(
            "Fill model", list(FILLS), horizontal=True,
            help="Ideal: every order fills in full at the quoted price (optimistic). Realistic: an order fills "
                 "only up to 25% of the contracts other buyers actually bought on the same side at our price "
                 "or better in the next 2 hours (from Kalshi's trade history). Strict: 10% within 1 hour.")
        fk = FILLS[fill_label]
        srows = []
        for k, (label, _) in STRATS.items():
            sc = f"strategy:{k}@{fk}"
            srows.append({"strategy": label, "orders": mget(sc, "orders"), "filled trades": mget(sc, "trades"),
                          "fill rate": mget(sc, "fill_rate"), "win rate": mget(sc, "win_rate"),
                          "ROI on stake": mget(sc, "roi"), "total return": mget(sc, "total_return"),
                          "max drawdown": mget(sc, "max_drawdown"), "Sharpe": mget(sc, "sharpe"),
                          "Sortino": mget(sc, "sortino"), "fees $": mget(sc, "fees")})
        pct = st.column_config.NumberColumn(format="percent")
        st.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch",
                     column_config={"win rate": pct, "ROI on stake": pct, "total return": pct, "max drawdown": pct,
                                    "fill rate": pct,
                                    "orders": st.column_config.NumberColumn(format="%d"),
                                    "filled trades": st.column_config.NumberColumn(format="%d"),
                                    "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                                    "Sortino": st.column_config.NumberColumn(format="%.2f"),
                                    "fees $": st.column_config.NumberColumn(format="$%.0f")})

        st.markdown("**Is the edge real?** 95% range for ROI from resampling whole trading days "
                    "(same-day bets aren't independent), plus how many quarters were profitable.")
        verdicts = {2: "✅ Real edge", 1: "⚠️ Inconclusive", 0: "❌ No edge"}
        crow = []
        for k, (label, _) in STRATS.items():
            for fname, fkey in FILLS.items():
                sc = f"confidence:{k}@{fkey}"
                if pd.isna(mget(sc, "trades")) or not mget(sc, "trades"):
                    crow.append({"strategy": label, "fills": fname, "trades": 0, "verdict": verdicts[0]})
                    continue
                crow.append({"strategy": label, "fills": fname, "trades": mget(sc, "trades"),
                             "ROI": mget(sc, "roi"), "ROI low (2.5%)": mget(sc, "roi_ci_low"),
                             "ROI high (97.5%)": mget(sc, "roi_ci_high"), "P(loss)": mget(sc, "p_loss"),
                             "profitable quarters": f"{int(mget(sc, 'periods_positive'))}/{int(mget(sc, 'periods_counted'))}",
                             "verdict": verdicts.get(int(mget(sc, "verdict_code")), "?")})
        st.dataframe(pd.DataFrame(crow), hide_index=True, width="stretch",
                     column_config={"ROI": pct, "ROI low (2.5%)": pct, "ROI high (97.5%)": pct, "P(loss)": pct,
                                    "trades": st.column_config.NumberColumn(format="%d")})
        st.caption("Verdict rules: 'Real edge' needs 100+ filled trades, a 95% range entirely above 0, and "
                   "profit in at least 60% of quarters with 20+ trades. Only strategies with a real edge "
                   "under realistic fills paper-trade live.")

        trades = q("SELECT * FROM paper_trades WHERE mode LIKE 'backtest:%'")
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Paper P&L by strategy** ({fill_label.split(' (')[0].lower()} fills)")
            fig = go.Figure()
            for k, (label, color) in STRATS.items():
                t = trades[(trades["mode"] == f"backtest:{k}@{fk}") & (trades["contracts"] > 0)]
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
            per = metrics[metrics["scope"].str.startswith(f"period:longshot_fade@{fk}:")]
            if len(per):
                pv = per.pivot_table(index="scope", columns="metric", values="value").reset_index()
                pv["quarter"] = pv["scope"].str.rsplit(":", n=1).str[-1]
                pv = pv.sort_values("quarter")
                st.html("<div class='pmi pmi-section'>Longshot fade: ROI by quarter</div>")
                fig = go.Figure(go.Bar(x=pv["quarter"], y=pv["roi"] * 100,
                                       marker=dict(color=np.where(pv["roi"] >= 0, GOOD_C, BAD_C), cornerradius=4),
                                       customdata=np.c_[pv["trades"], pv["pnl"]],
                                       hovertemplate="%{x}: ROI %{y:+.1f}%<br>%{customdata[0]:.0f} trades, "
                                                     "P&L $%{customdata[1]:,.0f}<extra></extra>"))
                st.plotly_chart(style(fig, 240, hovermode="closest", yaxis_title="ROI on stake (%)"), width="stretch")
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
                         "longshot-fade P&L $ (realistic)": mget(f"strategy:longshot_fade@realistic:{scope}", "pnl"),
                         "raw-model P&L $ (realistic)": mget(f"strategy:raw_model@realistic:{scope}", "pnl")})
        f4 = st.column_config.NumberColumn(format="%.4f")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={k: f4 for k in ["Brier (blend)", "Brier (market)", "Brier (stats only)",
                                                    "Log loss (blend)", "Log loss (market)"]}
                     | {"markets": st.column_config.NumberColumn(format="%d"),
                        "longshot-fade P&L $ (realistic)": st.column_config.NumberColumn(format="$%.0f"),
                        "raw-model P&L $ (realistic)": st.column_config.NumberColumn(format="$%.0f")})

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
                st.dataframe(trades[["mode", "ticker", "opened_at", "side", "requested_contracts", "contracts",
                                 "fill_status", "price", "fee", "cost",
                                     "model_prob", "market_prob", "edge", "result", "pnl"]]
                             .sort_values("opened_at", ascending=False), hide_index=True, width="stretch")

    live = q("SELECT * FROM paper_trades WHERE mode LIKE 'live:%' ORDER BY opened_at DESC")
    st.html("<div class='pmi pmi-section'>Live paper portfolios (forward test since launch)</div>")
    if live.empty:
        st.info("No live paper trades yet. They appear as the daily job finds edges.")
    else:
        for k in ("blend", "longshot_fade"):
            lv = live[live["mode"] == f"live:{k}"]
            s_ = lv[(lv["status"] == "settled") & (lv["contracts"] > 0)]
            c = st.columns(5)
            c[0].markdown(f"**{STRATS[k][0]}**")
            c[1].metric("Orders (unfilled)", f"{len(lv)} ({int((lv['status'] == 'unfilled').sum())})")
            c[2].metric("Open", int((lv["status"] == "open").sum()))
            c[3].metric("Realized P&L", f"${s_['pnl'].sum():,.2f}")
            c[4].metric("Win rate", f"{(s_['pnl'] > 0).mean():.0%}" if len(s_) else "-")
        st.dataframe(live.drop(columns=["trade_id"]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ SIGNALS
with tab_sig:
    sig = q("""SELECT s.*, m.title, m.yes_sub_title FROM signals s JOIN markets m USING(ticker)
               WHERE s.as_of = (SELECT MAX(as_of) FROM signals)""")
    st.html("<div class='pmi pmi-section'>Rules-based signals on today's open markets</div>")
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

    st.html("<div class='pmi pmi-section'>Does the favorite-longshot bias exist on Kalshi?</div>")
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
    counts = q("""SELECT (SELECT COUNT(*) FROM markets) AS markets, (SELECT COUNT(*) FROM games) AS games,
                         (SELECT COUNT(*) FROM backtest_predictions) AS tested,
                         (SELECT COUNT(*) FROM news) AS headlines""").iloc[0]
    st.html(ui.kpi_row([
        ui.kpi("Kalshi markets stored", f"{int(counts['markets']):,}", "sports · economics · weather · politics"),
        ui.kpi("Markets backtested", f"{int(counts['tested']):,}", "out-of-sample, no look-ahead"),
        ui.kpi("Games in history", f"{int(counts['games']):,}", "NBA & NFL since 2022"),
        ui.kpi("Headlines scored", f"{int(counts['headlines']):,}", "context only, not in the model yet"),
    ]))
    st.html("<div class='pmi pmi-section'>How “my probability” is made</div>")
    st.markdown("""
- **Stats-only models**, with every factor kept only if it improved out-of-sample accuracy in *both*
  halves of the test period. NBA: Elo + rest + recent form. NFL: Elo. Weather: day-ahead forecast with a
  30-day station bias correction. Economics: 12-month average (changes) / last value (levels).
  Approval: random walk from the last reading.
- **Market-anchored blend:** start from the market price and move toward my model only as far as
  earlier *settled* markets justify. With free data it mostly trusts the market, which is the honest answer.
- **No look-ahead:** features use only games and releases before the decision; prices come from the last
  hourly candle before it; models retrain every 14 days. Every live prediction is timestamped.
- **Trading rules:** trade only if the edge clears the threshold *and* is still +EV after the spread and
  Kalshi's fee; 0.25× Kelly, max 2% per trade and 20% per category; fills checked against Kalshi's
  real trade history; a strategy trades live only once its backtest edge is statistically confirmed.
""")
    st.html("<div class='pmi pmi-section'>What I tested and rejected</div>")
    st.dataframe(pd.DataFrame([
        ("Intraday weather model", "Market more accurate at every hour, every city",
         "Free station data is hourly; traders watch 1–5 min feeds"),
        ("Gradient boosting, head-to-head, loss quality, schedule strength, splits", "Worse out-of-sample accuracy",
         "Noise on top of Elo, rest, form"),
        ("Team 'choke' factor", "No link to market mispricing (r ≈ 0)", "Already priced correctly"),
        ("Longshot bias per category", "Same result as pooled", "Complexity without gain"),
        ("Bracket arbitrage", "Profitable in 1 of 3,498 day-hours", "Spread + fees eat the ~4-pt overround"),
        ("Rescaling bracket prices to 100%", "~0.1% Brier gain", "Real but too small to ship"),
    ], columns=["Idea", "Result", "Why dropped"]), hide_index=True, width="stretch")
    st.markdown("Code, methodology and full results: "
                "[GitHub repo](https://github.com/684nhanguy-debug/prediction-market-intelligence)")
