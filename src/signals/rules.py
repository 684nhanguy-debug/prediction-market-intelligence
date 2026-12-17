"""Transparent, rules-based flags, the prediction-market version of technical signals."""
from __future__ import annotations

from src import config


def evaluate_signals(state: dict, model_prob: float | None = None) -> list[dict]:
    """state comes from features.market.market_state. Returns the signals that fire."""
    out = []
    p = state["market_prob"]
    if abs(state.get("momentum") or 0) >= config.MOMENTUM_MOVE:
        direction = "up" if state["momentum"] > 0 else "down"
        out.append({"signal": "momentum", "value": state["momentum"],
                    "detail": f"Price moved {state['momentum']*100:+.0f}c ({direction}) in {config.MOMENTUM_LOOKBACK_H}h"})
    vr = state.get("volume_ratio")
    if vr is not None and vr == vr and vr >= config.VOLUME_SPIKE_RATIO:
        out.append({"signal": "volume_spike", "value": vr,
                    "detail": f"Last-hour volume {vr:.1f}x the trailing average"})
    if p <= config.LONGSHOT_PRICE:
        out.append({"signal": "longshot", "value": p,
                    "detail": f"YES priced {p*100:.0f}c; longshots tend to be overpriced (favorite-longshot bias)"})
    elif p >= 1 - config.LONGSHOT_PRICE:
        out.append({"signal": "longshot", "value": 1 - p,
                    "detail": f"NO side priced {(1-p)*100:.0f}c; longshots tend to be overpriced"})
    if model_prob is not None and abs(model_prob - p) > config.EDGE_THRESHOLD:
        out.append({"signal": "divergence", "value": model_prob - p,
                    "detail": f"Model {model_prob*100:.0f}% vs market {p*100:.0f}%"})
    return out


def longshot_bias_table(prices, outcomes, edges=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0)):
    """Realized win rate by price bucket across resolved markets (do cheap contracts win as often as priced?)."""
    import pandas as pd
    df = pd.DataFrame({"price": prices, "won": outcomes})
    df["bucket"] = pd.cut(df["price"], edges, include_lowest=True)
    t = df.groupby("bucket", observed=True).agg(avg_price=("price", "mean"), win_rate=("won", "mean"), n=("won", "size"))
    t["mispricing"] = t["win_rate"] - t["avg_price"]
    return t.reset_index()
