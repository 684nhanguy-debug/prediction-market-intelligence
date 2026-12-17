"""The daily job. Run with:   python -m src.pipeline daily     (or: backfill | backtest)

daily    = pull fresh data -> predict today's open markets -> signals -> paper trades -> backtest
backfill = the same, but first downloads all Kalshi history and price candles (first run only)
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import config
from src.backtest.dataset import game_features, home_markets
from src.backtest.walkforward import run_backtest
from src.backtest import threshold as TH
from src.data import espn, fred, kalshi, news, weather
from src.data.db import connect, read_sql, upsert, utcnow
from src.features.market import market_state
from src.features.matching import build_market_game_map
from src.models.sports import FundamentalModel, MarketBlend
from src.signals.rules import evaluate_signals
from src.trading.sizing import decide_trade, kalshi_fee, settle

LIVE_STATUSES = ("active", "open", "initialized")


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- data
def ingest(conn, full_history: bool) -> None:
    for series, cfg in config.SPORTS_SERIES.items():
        lg = cfg["league"]
        log(f"{series}: markets -> {kalshi.ingest_series(conn, series, 'sports', include_history=full_history)}")
        log(f"{series}: snapshot -> {kalshi.snapshot_open_markets(conn, series)}")
        log(f"{lg}: games -> {espn.ingest_games(conn, lg, cfg['espn_path'])}")
        try:
            log(f"{lg}: injuries -> {espn.ingest_injuries(conn, lg, cfg['espn_path'])}")
        except Exception as exc:
            log(f"{lg}: injuries failed ({exc})")
        build_market_game_map(conn, series, lg)
        teams = [r[0] for r in conn.execute(
            "SELECT DISTINCT home_name FROM games WHERE league=? AND start_time > date('now','-120 days')", (lg,))]
        log(f"{lg}: news headlines -> {news.ingest_news(conn, lg, teams)}")
    ingest_thresholds(conn, full_history)
    ingest_needed_candles(conn)


def ingest_thresholds(conn, full_history: bool) -> None:
    for series, cfg in config.THRESHOLD_SERIES.items():
        try:
            n = kalshi.ingest_series(conn, series, cfg["category"], include_history=full_history)
            log(f"{series}: markets -> {n}; snapshot -> {kalshi.snapshot_open_markets(conn, series)}")
        except Exception as exc:
            log(f"{series}: market download failed ({exc})")
    fred_ids = sorted({c["fred"] for c in config.THRESHOLD_SERIES.values() if c["kind"] == "fred"})
    try:
        log(f"FRED: {fred.ingest_fred(conn, fred_ids)} observations")
    except Exception as exc:
        log(f"FRED failed ({exc})")
    temp = {k: v for k, v in config.THRESHOLD_SERIES.items() if v["kind"] == "temp"}
    start = pd.Timestamp(config.THRESHOLD_HISTORY_START["weather"]).date() - pd.Timedelta(days=120)
    if not full_history:
        start = (pd.Timestamp.now() - pd.Timedelta(days=10)).date()
    log(f"weather: {weather.ingest_weather(conn, temp, start)} forecast rows")


def ingest_needed_candles(conn) -> None:
    now = int(time.time())
    jobs = []
    have = {r[0]: r[1] for r in conn.execute("SELECT ticker, fetched_upto FROM candle_fetch_log")}
    for series in config.SPORTS_SERIES:
        mk = home_markets(conn, series)
        for r in mk.itertuples(index=False):
            start_ts = int(r.start.timestamp())
            end = min(start_ts, now)
            if r.ticker in have and have[r.ticker] >= end - 3600:
                continue  # already have candles up to the needed point
            open_ts = kalshi.to_ts(r.open_time) - 3600 if r.open_time else int(r.decision_ts) - 7 * 86400
            jobs.append((r.ticker, series, open_ts, end, int(r.decision_ts) - 48 * 3600))
    jobs += [j for j in TH.candle_jobs(conn) if j[0] not in have]
    # open threshold markets: last 30h of prices, for live momentum/volume signals
    for series in config.THRESHOLD_SERIES:
        for t, ot in conn.execute("SELECT ticker, open_time FROM markets WHERE series_ticker=? AND status IN ('active','open')", (series,)):
            jobs.append((t, series, kalshi.to_ts(ot) - 3600 if ot else now - 7 * 86400, now, now - 30 * 3600))
    log(f"candles: {len(jobs)} markets to fetch")
    if jobs:
        log(f"candles: stored {kalshi.ingest_candles(conn, jobs)} rows")


# ---------------------------------------------------------------- live predictions
def live_context(conn, league: str, team_name: str) -> dict:
    inj = conn.execute("""SELECT COUNT(*) FROM injuries WHERE league=? AND team=? AND status='Out'
        AND fetched_at = (SELECT MAX(fetched_at) FROM injuries WHERE league=?)""", (league, team_name, league)).fetchone()[0]
    nw = read_sql(conn, """SELECT title, link, sentiment, flags FROM news WHERE league=? AND team=?
        AND published > datetime('now','-3 days') ORDER BY published DESC""", (league, team_name))
    flagged = nw[nw["flags"].fillna("") != ""]
    return {"injuries_out": int(inj),
            "news_sentiment": round(float(nw["sentiment"].mean()), 3) if len(nw) else None,
            "news_count": len(nw),
            "news_flags": flagged.head(3)[["title", "link", "flags"]].to_dict("records")}


def predict_live(conn) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    as_of = utcnow()
    bt = read_sql(conn, "SELECT * FROM backtest_predictions")
    blend = MarketBlend().fit(bt["market_prob"], bt["fundamental_prob"], bt["outcome"]) if len(bt) else MarketBlend().fit([], [], [])
    out = []
    for series, cfg in config.SPORTS_SERIES.items():
        lg = cfg["league"]
        feats = game_features(conn, lg)
        train = feats[feats["completed"] == 1].dropna(subset=["home_win"])
        fm = FundamentalModel(lg).fit(train)
        mk = home_markets(conn, series)
        mk = mk[mk["status"].isin(LIVE_STATUSES) & (mk["start"] > now)]
        names = read_sql(conn, "SELECT game_id, home_name, away_name FROM games WHERE league=?", (lg,)).set_index("game_id")
        for r in mk.itertuples(index=False):
            if r.game_id not in feats.index:
                continue
            frow = feats.loc[r.game_id]
            c = read_sql(conn, "SELECT * FROM candles WHERE ticker=?", (r.ticker,))
            st = market_state(c, int(now.timestamp())) if len(c) else None
            snap = conn.execute("""SELECT yes_bid, yes_ask, last_price FROM market_snapshots WHERE ticker=?
                                   ORDER BY snapshot_ts DESC LIMIT 1""", (r.ticker,)).fetchone()
            if snap and snap[0] and snap[1] and 0 < snap[0] < snap[1] < 1:
                st = st or {"momentum": 0.0, "volume_ratio": np.nan}
                st.update(yes_bid=snap[0], yes_ask=snap[1], market_prob=(snap[0] + snap[1]) / 2)
            if st is None:
                continue
            fund = float(fm.predict(frow.to_frame().T)[0])
            prob = float(blend.predict([st["market_prob"]], [fund])[0])
            hn, an = names.loc[r.game_id, "home_name"], names.loc[r.game_id, "away_name"]
            factors = {"model": fm.explain(frow), "home": live_context(conn, lg, hn),
                       "away": live_context(conn, lg, an), "fundamental_prob": round(fund, 4),
                       "blend_weights": blend.weights,
                       "matchup": f"{an} @ {hn}", "start_time": r.start_time,
                       "kalshi_url": f"https://kalshi.com/markets/{series.lower()}",
                       "espn_game_id": r.game_id.split("-", 1)[1], "league": lg}
            row = {"ticker": r.ticker, "as_of": as_of, "category": "sports", "model": "blend_v1",
                   "model_prob": prob, "market_prob": st["market_prob"], "yes_bid": st["yes_bid"],
                   "yes_ask": st["yes_ask"], "edge": prob - st["market_prob"],
                   "factors": json.dumps(factors, default=str),
                   "features": json.dumps({k: float(frow[k]) for k in fm.features}), "created_at": as_of}
            out.append(row)
            sigs = evaluate_signals(st, prob)
            upsert(conn, "signals", [{"ticker": r.ticker, "as_of": as_of, **s, "created_at": as_of} for s in sigs])
    out += predict_live_thresholds(conn, bt, as_of)
    upsert(conn, "predictions", out)
    log(f"live predictions: {len(out)}")
    return pd.DataFrame(out)


def predict_live_thresholds(conn, bt: pd.DataFrame, as_of: str) -> list[dict]:
    now = pd.Timestamp.now(tz="UTC")
    cand = TH.candidates(conn, now=now)
    out = []
    if cand.empty:
        return out
    for cat, g in cand.groupby("category"):
        prior = bt[bt["category"] == cat] if len(bt) else bt
        blend = MarketBlend().fit(prior.get("market_prob", []), prior.get("fundamental_prob", []), prior.get("outcome", []))
        for r in g.itertuples(index=False):
            snap = conn.execute("""SELECT yes_bid, yes_ask FROM market_snapshots WHERE ticker=?
                                   ORDER BY snapshot_ts DESC LIMIT 1""", (r.ticker,)).fetchone()
            if not snap or not snap[0] or not snap[1] or not 0 < snap[0] < snap[1] < 1:
                continue
            c = read_sql(conn, "SELECT * FROM candles WHERE ticker=?", (r.ticker,))
            st = (market_state(c, int(now.timestamp())) if len(c) else None) or {"momentum": 0.0, "volume_ratio": np.nan}
            st.update(yes_bid=snap[0], yes_ask=snap[1], market_prob=(snap[0] + snap[1]) / 2)
            prob = float(blend.predict([st["market_prob"]], [r.fundamental_prob])[0])
            det = json.loads(r.detail)
            factors = {"kind": "threshold", "label": det["label"], "detail": det, "title": r.title,
                       "fundamental_prob": round(r.fundamental_prob, 4), "blend_weights": blend.weights,
                       "start_time": r.close_time, "league": r.series,
                       "kalshi_url": f"https://kalshi.com/markets/{r.series.lower()}"}
            out.append({"ticker": r.ticker, "as_of": as_of, "category": cat, "model": "blend_v1",
                        "model_prob": prob, "market_prob": st["market_prob"], "yes_bid": snap[0], "yes_ask": snap[1],
                        "edge": prob - st["market_prob"], "factors": json.dumps(factors, default=str),
                        "features": r.detail, "created_at": as_of})
            sigs = evaluate_signals(st, prob)
            upsert(conn, "signals", [{"ticker": r.ticker, "as_of": as_of, **s_, "created_at": as_of} for s_ in sigs])
    return out


# ---------------------------------------------------------------- live paper trading
def longshot_adjust(q: float, bt: pd.DataFrame, min_obs: int = 100) -> float:
    """Live version of the backtest's favorite-longshot correction, using every settled
    backtest market (all of which resolved before today)."""
    if len(bt) == 0 or config.LONGSHOT_PRICE < q < 1 - config.LONGSHOT_PRICE:
        return q
    edges = [0, 0.05, 0.10, 0.15, 0.85, 0.90, 0.95, 1.0]
    prices = np.r_[bt["market_prob"].values, 1 - bt["market_prob"].values]
    won = np.r_[bt["outcome"].values, 1 - bt["outcome"].values]
    mask = (np.digitize(prices, edges) - 1) == (np.digitize(q, edges) - 1)
    if mask.sum() < min_obs:
        return q
    return float(np.clip(q + (won[mask].mean() - prices[mask].mean()), 0.005, 0.995))


def check_live_fills(conn) -> None:
    """Apply the realistic fill model to live paper trades once 2h of trade tape exists after them."""
    from src.data.tape import aggregate, fetch_trades
    from src.trading.fills import FILL_MODELS, fillable_contracts
    model = FILL_MODELS["realistic"]
    pending = read_sql(conn, """SELECT * FROM paper_trades WHERE mode LIKE 'live:%' AND status='open'
                                AND fill_status IS NULL""")
    now = int(time.time())
    for r in pending.itertuples(index=False):
        opened = int(pd.Timestamp(r.opened_at).timestamp())
        if now < opened + model.hours * 3600:
            continue  # not enough tape yet; check on the next run
        tape = pd.DataFrame(aggregate(r.ticker, opened, fetch_trades(r.ticker, opened, opened + model.hours * 3600,
                                                                     historical=False)))
        avail = fillable_contracts(tape if len(tape) else None, r.side, r.price, model)
        n = int(min(r.contracts, avail))
        if n < 1:
            conn.execute("""UPDATE paper_trades SET status='unfilled', fill_status='unfilled', requested_contracts=?,
                            contracts=0, fee=0, cost=0, pnl=0, payout=0 WHERE trade_id=?""", (r.contracts, r.trade_id))
        else:
            fee = kalshi_fee(n, r.price)
            conn.execute("""UPDATE paper_trades SET fill_status=?, requested_contracts=?, contracts=?, fee=?, cost=?
                            WHERE trade_id=?""",
                         ("filled" if n == r.contracts else "partial", r.contracts, n, fee, n * r.price + fee, r.trade_id))
    conn.commit()


def strategy_verified(conn, name: str) -> bool:
    """Only paper-trade live with strategies whose backtest edge is 'real' under realistic fills."""
    row = conn.execute("SELECT value FROM backtest_metrics WHERE scope=? AND metric='verdict_code'",
                       (f"confidence:{name}@realistic",)).fetchone()
    return bool(row and row[0] == 2)


def settle_live_trades(conn) -> None:
    check_live_fills(conn)
    open_t = read_sql(conn, """SELECT t.*, m.result AS mres FROM paper_trades t JOIN markets m USING(ticker)
                               WHERE t.mode LIKE 'live%' AND t.status='open' AND t.contracts > 0""")
    for r in open_t.itertuples(index=False):
        if r.mres in ("yes", "no"):
            payout, pnl = settle(r.side, r.contracts, r.cost, r.mres == "yes")
            conn.execute("UPDATE paper_trades SET status='settled', result=?, payout=?, pnl=?, closed_at=? WHERE trade_id=?",
                         (r.mres, payout, pnl, utcnow(), r.trade_id))
    conn.commit()


def live_paper_trade(conn, preds: pd.DataFrame) -> None:
    """Each live strategy has its own $10k paper bankroll, mirroring the backtest's rules."""
    settle_live_trades(conn)
    if not len(preds):
        return
    bt = read_sql(conn, "SELECT market_prob, outcome FROM backtest_predictions")
    preds = preds.copy()
    preds["ready"] = preds["factors"].map(lambda f: json.loads(f).get("blend_weights", {}).get("ready", False))
    preds["longshot_prob"] = preds["market_prob"].map(lambda q: longshot_adjust(q, bt))
    strategies = {"blend": ("model_prob", config.EDGE_THRESHOLD, True),
                  "longshot_fade": ("longshot_prob", 0.02, False)}
    ev = lambda t: t.rsplit("-", 1)[0]
    for name, (col, thr, needs_blend) in strategies.items():
        mode = f"live:{name}"
        if not strategy_verified(conn, name):
            log(f"live paper trading skipped ({name}): backtest edge not confirmed under realistic fills")
            continue
        trades = read_sql(conn, "SELECT * FROM paper_trades WHERE mode=?", (mode,))
        is_open = trades["status"] == "open" if len(trades) else pd.Series(dtype=bool)
        realized = trades.loc[trades["status"] == "settled", "pnl"].sum() if len(trades) else 0.0
        open_cost = trades.loc[is_open, "cost"].sum() if len(trades) else 0.0
        bankroll = config.STARTING_BANKROLL + realized
        traded = set(trades["ticker"]) if len(trades) else set()
        open_events = {ev(t) for t in trades.loc[is_open, "ticker"]} if len(trades) else set()
        cat_cost = trades[is_open].groupby("category")["cost"].sum().to_dict() if len(trades) else {}
        order = (preds[col] - preds["market_prob"]).abs().sort_values(ascending=False).index
        new = []
        for r in preds.loc[order].itertuples(index=False):  # biggest edges first
            if r.ticker in traded or ev(r.ticker) in open_events or (needs_blend and not r.ready):
                continue
            p = getattr(r, col)
            d = decide_trade(p, r.market_prob, r.yes_bid, r.yes_ask, bankroll,
                             cat_cost.get(r.category, 0.0), threshold=thr)
            if d is None or d.cost > bankroll - open_cost:   # can't spend cash tied up in open trades
                continue
            open_cost += d.cost
            cat_cost[r.category] = cat_cost.get(r.category, 0.0) + d.cost
            open_events.add(ev(r.ticker))
            new.append({"trade_id": f"live-{name}-{uuid.uuid4().hex[:10]}", "mode": mode, "ticker": r.ticker,
                        "category": r.category, "opened_at": r.as_of, "side": d.side, "contracts": d.contracts,
                        "price": d.price, "fee": d.fee, "cost": d.cost, "model_prob": p,
                        "market_prob": r.market_prob, "edge": d.edge, "status": "open", "result": None,
                        "payout": None, "pnl": None, "closed_at": None})
        upsert(conn, "paper_trades", new)
        log(f"live paper trades opened ({name}): {len(new)}")


def prune_candles(conn) -> None:
    """Keep only what the models read: the 30h before each backtest decision, and the last 48h of
    open markets. Everything else was used once (or not at all) and is logged as fetched."""
    now = int(time.time())
    conn.execute("CREATE TEMP TABLE keep_win AS SELECT ticker, CAST(strftime('%s', decision_ts) AS INTEGER) AS d "
                 "FROM backtest_predictions")
    conn.execute("""DELETE FROM candles WHERE
        (ticker IN (SELECT ticker FROM keep_win) AND NOT EXISTS (
            SELECT 1 FROM keep_win k WHERE k.ticker = candles.ticker
            AND candles.end_ts BETWEEN k.d - 30*3600 AND k.d))
        OR (ticker NOT IN (SELECT ticker FROM keep_win) AND ticker IN
            (SELECT ticker FROM markets WHERE result IN ('yes','no','scalar') OR status = 'finalized'))
        OR (ticker IN (SELECT ticker FROM markets WHERE status IN ('active','open')) AND end_ts < ?)""",
                 (now - 48 * 3600,))
    conn.execute("DROP TABLE keep_win")
    # Long rule text is only useful while a market is open.
    conn.execute("UPDATE markets SET rules_primary = NULL WHERE status = 'finalized' AND rules_primary IS NOT NULL")
    conn.commit()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["daily", "backfill", "backtest"])
    args = ap.parse_args()
    conn = connect()
    if args.mode in ("daily", "backfill"):
        ingest(conn, full_history=(args.mode == "backfill"))
    log("running walk-forward backtest")
    summary = run_backtest(conn)
    from src.backtest.walkforward import print_summary
    print_summary({k: v for k, v in summary.items() if ":" not in k or k.count(":") == 1})
    if args.mode != "backtest":
        live_paper_trade(conn, predict_live(conn))
    prune_candles(conn)
    conn.execute("VACUUM")
    conn.close()


if __name__ == "__main__":
    main()
