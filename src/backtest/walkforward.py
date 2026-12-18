"""Walk-forward (out-of-sample) backtest.

Time is cut into 14-day windows. For each window starting at T:
  * the fundamental model is trained ONLY on games that finished before T,
  * the market blend is trained ONLY on Kalshi markets decided before T (using the fundamental
    model's earlier out-of-sample predictions, never in-sample fits),
  * then every market in [T, T+14d) is predicted using its features and the market price
    from the last hourly candle that closed at least 60 minutes before tip-off.
Trades are then simulated in time order with fees, spread, Kelly sizing and exposure caps.
"""
from __future__ import annotations

import json
import uuid

import numpy as np
import pandas as pd

from src import config
from src.backtest import metrics as M
from src.backtest.confidence import VERDICTS, bootstrap_brier_gap, strategy_confidence
from src.backtest.dataset import all_leagues, build_backtest_rows, game_features
from src.backtest.threshold import walk_forward_thresholds
from src.data.db import unix_seconds, upsert, utcnow
from src.models.sports import FundamentalModel, MarketBlend
from src.trading.fills import FILL_MODELS, FillModel, fillable_contracts
from src.trading.sizing import decide_trade, kalshi_fee, settle

RESULT_LAG = 6 * 3600  # a game counts as "known" 6h after its start


def walk_forward_league(conn, league: str, series: str, step_days: int = 14) -> pd.DataFrame:
    feats = game_features(conn, league)
    ds = build_backtest_rows(conn, league, series)
    if ds.empty:
        return ds
    feats["start_ts"] = unix_seconds(pd.to_datetime(feats["start_time"], utc=True, format="ISO8601"))
    ds = ds.join(feats[[c for c in feats.columns if c not in ds.columns]], on="game_id")
    step = step_days * 86400
    t, end = int(ds["decision_ts"].min()), int(ds["decision_ts"].max())
    out = []
    while t <= end:
        window = ds[(ds["decision_ts"] >= t) & (ds["decision_ts"] < t + step)].copy()
        if not window.empty:
            train = feats[(feats["completed"] == 1) & (feats["start_ts"] < t - RESULT_LAG)].dropna(subset=["home_win"])
            fm = FundamentalModel(league).fit(train)
            window["fundamental_prob"] = fm.predict(window)
            prior = pd.concat(out) if out else pd.DataFrame()
            if not prior.empty:  # only markets that had SETTLED before this window (outcome known)
                prior = prior[unix_seconds(pd.to_datetime(prior["close_time"], utc=True, format="ISO8601")) < t]
            blend = MarketBlend().fit(prior.get("market_prob", []), prior.get("fundamental_prob", []),
                                      prior.get("outcome", []))
            window["model_prob"] = blend.predict(window["market_prob"].values, window["fundamental_prob"].values)
            window["blend_ready"] = blend.ok
            window["train_games"] = len(train)
            out.append(window)
        t += step
    return pd.concat(out).reset_index(drop=True)


# Strategies compared on the same out-of-sample markets: (probability column, edge threshold)
STRATEGIES = {
    "blend": ("model_prob", config.EDGE_THRESHOLD),         # main: market-anchored blend
    "raw_model": ("fundamental_prob", config.EDGE_THRESHOLD),  # trust my stats model outright
    "longshot_fade": ("longshot_prob", 0.02),               # rules-based favorite-longshot correction
}
# Tested and dropped (Dec 2026): measuring the bias per category (shrunk to the pool) gave the same
# realistic-fill result as pooling (+13.4% vs +13.4%), so the simpler pooled version is kept.
STRATEGY_LABELS = {"blend": "Blend (market-anchored)", "raw_model": "Raw model (stats only)",
                   "longshot_fade": "Longshot fade (rules)"}


LONGSHOT_EDGES = [0, 0.05, 0.10, 0.15, 0.85, 0.90, 0.95, 1.0]
SHRINK_K = 300  # pseudo-observations pulling a category's bias toward the all-category bias


def longshot_adjustment(q: float, category: str, prior: pd.DataFrame, min_obs: int = 100) -> tuple[float, float]:
    """Favorite-longshot correction for a contract priced q, from markets that settled earlier.
    Returns (pooled-adjusted prob, category-adjusted prob). The category estimate is shrunk toward
    the pooled one: weight = n_cat / (n_cat + SHRINK_K), so thin categories lean on the pool."""
    if not (q <= config.LONGSHOT_PRICE or q >= 1 - config.LONGSHOT_PRICE) or prior.empty:
        return q, q
    prices = np.r_[prior["market_prob"].values, 1 - prior["market_prob"].values]
    won = np.r_[prior["outcome"].values, 1 - prior["outcome"].values]
    cats = np.r_[prior["category"].values, prior["category"].values]
    bucket = (np.digitize(prices, LONGSHOT_EDGES) - 1) == (np.digitize(q, LONGSHOT_EDGES) - 1)
    if bucket.sum() < min_obs:
        return q, q
    pooled_gap = won[bucket].mean() - prices[bucket].mean()
    in_cat = bucket & (cats == category)
    n = int(in_cat.sum())
    cat_gap = (won[in_cat].mean() - prices[in_cat].mean()) if n else pooled_gap
    w = n / (n + SHRINK_K)
    shrunk_gap = w * cat_gap + (1 - w) * pooled_gap
    clip = lambda x: float(np.clip(x, 0.005, 0.995))
    return clip(q + pooled_gap), clip(q + shrunk_gap)


def add_longshot_prob(preds: pd.DataFrame, min_obs: int = 100) -> pd.DataFrame:
    """Point-in-time favorite-longshot correction. For contracts priced <=15c or >=85c, adjust the
    price by how far that price bucket's realized win rate has differed from its price, using only
    markets that had settled before this decision. Mid-priced contracts are left at the market.
    Two versions: pooled across categories, and per category (shrunk toward the pool)."""
    p = preds.sort_values("decision_ts").copy()
    p["settle_ts"] = unix_seconds(pd.to_datetime(p["close_time"], utc=True, format="ISO8601"))
    settled = p.sort_values("settle_ts")
    pooled, by_cat = [], []
    for r in p.itertuples():
        prior = settled[settled["settle_ts"] < r.decision_ts]
        a, b = longshot_adjustment(r.market_prob, r.category, prior, min_obs)
        pooled.append(a)
        by_cat.append(b)
    p["longshot_prob"], p["longshot_cat_prob"] = pooled, by_cat
    return p.drop(columns="settle_ts").sort_index()


def trade_candidates(preds: pd.DataFrame) -> list[tuple[str, int]]:
    """Every (market, decision time) that some strategy would trade with an unlimited bankroll.
    These are the markets whose trade tape the fill models need."""
    out = set()
    rows = preds[preds["blend_ready"]]
    for col, thr in [(c, t) for c, t in STRATEGIES.values()]:
        for r in rows.itertuples(index=False):
            if decide_trade(getattr(r, col), r.market_prob, r.yes_bid, r.yes_ask, bankroll=1e9,
                            threshold=thr) is not None:
                out.add((r.ticker, int(r.decision_ts)))
    return sorted(out)


def build_predictions(conn) -> pd.DataFrame:
    frames = [walk_forward_league(conn, lg, s) for lg, s in all_leagues(conn)]
    for f in frames:
        if not f.empty:
            f["event_ticker"] = f["game_id"]
            f["detail"] = None
    frames.append(walk_forward_thresholds(conn))
    preds = pd.concat([f for f in frames if not f.empty]).reset_index(drop=True)
    return add_longshot_prob(preds)


def ensure_tape(conn, preds: pd.DataFrame) -> None:
    from src.data.kalshi import KALSHI_BASE, get_json, to_ts
    from src.data.tape import ingest_tape
    jobs = trade_candidates(preds)
    cutoff = get_json(KALSHI_BASE + "/historical/cutoff").get("trades_created_ts")
    print(f"  tape: {len(jobs)} candidate trades", flush=True)
    ingest_tape(conn, jobs, to_ts(cutoff) if cutoff else 0)


def simulate_trades(preds: pd.DataFrame, prob_col: str = "model_prob",
                    threshold: float = config.EDGE_THRESHOLD, strategy: str = "blend",
                    fill: FillModel = FILL_MODELS["ideal"],
                    tape: dict[str, pd.DataFrame] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological paper-trading simulation. Returns (trades, equity curve).

    With a non-ideal fill model, each order is cut to what the trade tape says was really
    available; orders with no available liquidity are recorded as unfilled and cost nothing."""
    tape = tape or {}
    cash = config.STARTING_BANKROLL
    open_pos: list[dict] = []
    preds = preds[preds["blend_ready"]].sort_values("decision_ts")
    if preds.empty:
        return pd.DataFrame(), pd.DataFrame()
    trades, curve = [], [{"ts": int(preds["decision_ts"].min()) - 1, "equity": cash}]
    preds = preds.assign(settle_ts=unix_seconds(pd.to_datetime(preds["close_time"], utc=True, format="ISO8601")))

    def settle_until(ts):
        nonlocal cash
        for pos in sorted([p for p in open_pos if p["settle_ts"] <= ts], key=lambda p: p["settle_ts"]):
            payout, pnl = settle(pos["side"], pos["contracts"], pos["cost"], bool(pos["outcome"]))
            cash += payout
            pos.update(payout=payout, pnl=pnl, status="settled",
                       result="yes" if pos["outcome"] else "no",
                       closed_at=pd.Timestamp(pos["settle_ts"], unit="s", tz="UTC").isoformat())
            open_pos.remove(pos)
            curve.append({"ts": pos["settle_ts"], "equity": cash + sum(p["cost"] for p in open_pos)})

    for r in preds.itertuples(index=False):
        settle_until(r.decision_ts)
        if any(p["event_ticker"] == r.event_ticker for p in open_pos):
            continue  # one position per event (e.g. weather brackets are mutually exclusive)
        open_cost = sum(p["cost"] for p in open_pos)
        cat_cost = sum(p["cost"] for p in open_pos if p["category"] == r.category)
        d = decide_trade(getattr(r, prob_col), r.market_prob, r.yes_bid, r.yes_ask,
                         bankroll=cash + open_cost, category_open_cost=cat_cost, threshold=threshold)
        if d is None or d.cost > cash:
            continue
        requested = d.contracts
        avail = fillable_contracts(tape.get(r.ticker), d.side, d.price, fill)
        contracts = int(min(requested, avail))
        fill_status = "filled" if contracts == requested else ("partial" if contracts >= 1 else "unfilled")
        if contracts < 1:
            trades.append({"trade_id": f"bt-{strategy}-{fill.name}-{uuid.uuid5(uuid.NAMESPACE_URL, r.ticker)}",
                           "mode": f"backtest:{strategy}@{fill.name}", "ticker": r.ticker,
                           "event_ticker": r.event_ticker, "category": r.category, "league": r.league,
                           "opened_at": pd.Timestamp(r.decision_ts, unit="s", tz="UTC").isoformat(),
                           "side": d.side, "contracts": 0, "requested_contracts": requested, "price": d.price,
                           "fee": 0.0, "cost": 0.0, "model_prob": getattr(r, prob_col), "market_prob": r.market_prob,
                           "edge": d.edge, "status": "unfilled", "result": None, "payout": 0.0, "pnl": 0.0,
                           "closed_at": None, "fill_status": "unfilled", "outcome": r.outcome})
            continue
        if contracts < requested:
            fee = kalshi_fee(contracts, d.price)
            d = type(d)(d.side, d.price, d.prob_win, d.edge, contracts, fee, contracts * d.price + fee)
        cash -= d.cost
        pos = {"trade_id": f"bt-{strategy}-{fill.name}-{uuid.uuid5(uuid.NAMESPACE_URL, r.ticker)}",
               "mode": f"backtest:{strategy}@{fill.name}", "requested_contracts": requested, "fill_status": fill_status,
               "ticker": r.ticker, "event_ticker": r.event_ticker, "category": r.category, "league": r.league,
               "opened_at": pd.Timestamp(r.decision_ts, unit="s", tz="UTC").isoformat(),
               "side": d.side, "contracts": d.contracts, "price": d.price, "fee": d.fee, "cost": d.cost,
               "model_prob": getattr(r, prob_col), "market_prob": r.market_prob, "edge": d.edge,
               "outcome": r.outcome, "settle_ts": r.settle_ts}
        open_pos.append(pos)
        trades.append(pos)
    settle_until(10**12)
    return pd.DataFrame(trades), pd.DataFrame(curve)


def trade_stats(t: pd.DataFrame, curve: pd.DataFrame | None = None) -> dict:
    if t.empty:
        return {"trades": 0, "orders": 0}
    orders = len(t)
    req = t["requested_contracts"].fillna(t["contracts"]).sum() if "requested_contracts" in t else t["contracts"].sum()
    filled_contracts = t["contracts"].sum()
    t = t[t["contracts"] > 0]
    out = {"orders": orders, "trades": len(t),
           "fill_rate": float(filled_contracts / req) if req else 0.0,
           "unfilled_orders": int(orders - len(t))}
    if t.empty:
        return out
    out.update({"win_rate": float((t["pnl"] > 0).mean()), "staked": float(t["cost"].sum()),
                "pnl": float(t["pnl"].sum()), "roi": float(t["pnl"].sum() / t["cost"].sum()),
                "fees": float(t["fee"].sum()), "avg_edge": float(t["edge"].abs().mean())})
    if curve is not None and not curve.empty:
        eq = curve.assign(day=pd.to_datetime(curve["ts"], unit="s", utc=True).dt.floor("D")) \
                  .groupby("day")["equity"].last()
        eq = eq.reindex(pd.date_range(eq.index.min(), eq.index.max(), freq="D")).ffill()
        sharpe, sortino = M.sharpe_sortino(eq.pct_change())
        out.update({"total_return": float(eq.iloc[-1] / config.STARTING_BANKROLL - 1),
                    "max_drawdown": M.max_drawdown(eq), "sharpe": sharpe, "sortino": sortino})
    return out


def summarize(preds: pd.DataFrame, results: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> dict[str, dict]:
    """Forecast metrics per scope + trading and confidence metrics per strategy@fill model."""
    out: dict[str, dict] = {}
    scopes = [("all", preds)] + [(c, g) for c, g in preds.groupby("category")] \
        + [(lg, g) for lg, g in preds.groupby("league")]
    for scope, df in scopes:
        y = df["outcome"]
        out[scope] = {
            "markets": len(df),
            "brier_model": M.brier(df["model_prob"], y), "brier_market": M.brier(df["market_prob"], y),
            "brier_fundamental": M.brier(df["fundamental_prob"], y),
            "logloss_model": M.log_loss(df["model_prob"], y), "logloss_market": M.log_loss(df["market_prob"], y),
            "logloss_fundamental": M.log_loss(df["fundamental_prob"], y),
        }
        if scope == "all" or scope in preds["category"].unique():
            for name, col in [("blend", "model_prob"), ("stats", "fundamental_prob")]:
                g = bootstrap_brier_gap(df, col, "market_prob")
                out[scope].update({f"{name}_{k}": v for k, v in g.items()})
    for key, (trades, curve) in results.items():
        out[f"strategy:{key}"] = trade_stats(trades, curve)
        conf, periods = strategy_confidence(trades) if not trades.empty else ({"trades": 0}, pd.DataFrame())
        out[f"confidence:{key}"] = conf
        for p in periods.itertuples(index=False):
            out[f"period:{key}:{p.period}"] = {"trades": p.trades, "pnl": p.pnl, "roi": p.roi}
        for cat in preds["category"].unique():
            t = trades[trades["category"] == cat] if not trades.empty else trades
            out[f"strategy:{key}:{cat}"] = trade_stats(t)
    return out


def load_tape(conn) -> dict[str, pd.DataFrame]:
    tape = pd.read_sql_query("SELECT * FROM fill_tape", conn)
    return {t: g for t, g in tape.groupby("ticker")}


def run_backtest(conn, download_tape: bool = True) -> dict:
    preds = build_predictions(conn)
    if download_tape:
        ensure_tape(conn, preds)
    tape = load_tape(conn)
    results = {}
    for name, (col, thr) in STRATEGIES.items():
        for fname, fm in FILL_MODELS.items():
            results[f"{name}@{fname}"] = simulate_trades(preds, col, thr, name, fm, tape)
    summary = summarize(preds, results)
    run_at = utcnow()

    conn.execute("DELETE FROM backtest_predictions")
    upsert(conn, "backtest_predictions", [{
        "ticker": r.ticker, "event_ticker": r.event_ticker, "category": r.category, "league": r.league,
        "decision_ts": pd.Timestamp(r.decision_ts, unit="s", tz="UTC").isoformat(),
        "model_prob": r.model_prob, "fundamental_prob": r.fundamental_prob, "market_prob": r.market_prob,
        "yes_bid": r.yes_bid, "yes_ask": r.yes_ask, "outcome": int(r.outcome), "run_at": run_at,
        "detail": r.detail,
    } for r in preds.itertuples(index=False)])
    conn.execute("DELETE FROM paper_trades WHERE mode LIKE 'backtest%'")
    cols = ["trade_id", "mode", "ticker", "category", "opened_at", "side", "contracts", "requested_contracts",
            "fill_status", "price", "fee", "cost", "model_prob", "market_prob", "edge", "status", "result",
            "payout", "pnl", "closed_at"]
    for trades, _ in results.values():
        if not trades.empty:
            upsert(conn, "paper_trades", trades.reindex(columns=cols).to_dict("records"))
    conn.execute("DELETE FROM backtest_metrics")
    upsert(conn, "backtest_metrics", [{"run_at": run_at, "scope": s, "metric": k, "value": float(v)}
                                     for s, d in summary.items() for k, v in d.items()])
    conn.commit()
    return summary


def print_summary(summary: dict) -> None:
    for k, v in summary.items():
        if k.startswith("strategy:") and k.count(":") == 1:
            c = summary.get("confidence:" + k.split(":", 1)[1], {})
            if v.get("trades"):
                print(f"{k:34s} orders={v['orders']:5d} filled={v['trades']:5d} fill={v['fill_rate']:.0%} "
                      f"win={v['win_rate']:.2f} roi={v['roi']:+.3f} pnl={v['pnl']:+8.0f} "
                      f"ret={v.get('total_return', float('nan')):+.2f} dd={v.get('max_drawdown', float('nan')):.3f} "
                      f"| ROI 95% CI [{c.get('roi_ci_low', float('nan')):+.3f}, {c.get('roi_ci_high', float('nan')):+.3f}] "
                      f"P(loss)={c.get('p_loss', float('nan')):.2f} periods+ {c.get('periods_positive')}/{c.get('periods_counted')} "
                      f"-> {VERDICTS.get(c.get('verdict_code'), '?')}")
            else:
                print(f"{k:34s} orders={v.get('orders', 0)} filled=0")
        elif ":" not in k:
            extra = (f" | blend-market gap {v['blend_brier_gap']:+.4f} [{v['blend_gap_ci_low']:+.4f},{v['blend_gap_ci_high']:+.4f}]"
                     if "blend_brier_gap" in v else "")
            print(f"{k:12s} n={v['markets']:5d} brier me={v['brier_model']:.4f} market={v['brier_market']:.4f} "
                  f"stats={v['brier_fundamental']:.4f}{extra}")


if __name__ == "__main__":
    from src.data.db import connect
    print_summary(run_backtest(connect()))
