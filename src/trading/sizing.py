"""Kalshi fees, edge decisions and fractional-Kelly sizing. Pure functions, easy to test."""
from __future__ import annotations

import math
from dataclasses import dataclass

from src import config


def kalshi_fee(contracts: int, price: float, rate: float = config.KALSHI_TAKER_FEE_RATE) -> float:
    """Kalshi taker fee: 0.07 x contracts x P x (1-P), rounded UP to the next cent."""
    if contracts <= 0:
        return 0.0
    raw = rate * contracts * price * (1 - price)
    return math.ceil(round(raw * 100, 6)) / 100


def kelly_fraction(prob_win: float, price: float) -> float:
    """Full-Kelly fraction of bankroll for a $1 binary contract bought at `price`.
    Profit if win = 1 - price, loss if lose = price  ->  f* = (p - price) / (1 - price)."""
    if not 0 < price < 1:
        return 0.0
    return max(0.0, (prob_win - price) / (1 - price))


@dataclass
class TradeDecision:
    side: str          # "yes" or "no"
    price: float       # price paid per contract for that side
    prob_win: float    # our probability that this side wins
    edge: float        # model - market on the YES scale
    contracts: int
    fee: float
    cost: float        # contracts * price + fee


def decide_trade(model_prob: float, market_prob: float, yes_bid: float, yes_ask: float,
                 bankroll: float, category_open_cost: float = 0.0,
                 threshold: float = config.EDGE_THRESHOLD) -> TradeDecision | None:
    """Return a trade if |model - market| > threshold and it is still +EV after spread and fees."""
    edge = model_prob - market_prob
    if abs(edge) <= threshold:
        return None
    if not (0 < yes_bid < yes_ask < 1) or yes_ask - yes_bid > config.MAX_SPREAD:
        return None
    if edge > 0:   # buy YES at the ask
        side, price, p_win = "yes", yes_ask, model_prob
    else:          # buy NO, which costs 1 - yes_bid
        side, price, p_win = "no", 1 - yes_bid, 1 - model_prob
    if not config.MIN_PRICE <= price <= config.MAX_PRICE:
        return None
    fee_per = config.KALSHI_TAKER_FEE_RATE * price * (1 - price)
    if p_win - price - fee_per <= 0:   # not +EV once you pay the spread and the fee
        return None

    frac = config.KELLY_FRACTION * kelly_fraction(p_win, price + fee_per)
    stake = min(frac, config.MAX_TRADE_FRACTION) * bankroll
    stake = min(stake, max(0.0, config.MAX_CATEGORY_FRACTION * bankroll - category_open_cost))
    contracts = int(stake // (price + fee_per))
    if contracts < 1:
        return None
    fee = kalshi_fee(contracts, price)
    return TradeDecision(side, price, p_win, edge, contracts, fee, contracts * price + fee)


def settle(side: str, contracts: int, cost: float, yes_won: bool) -> tuple[float, float]:
    """Returns (payout, pnl). Kalshi charges no fee at settlement for this simple taker flow."""
    won = (side == "yes") == yes_won
    payout = float(contracts) if won else 0.0
    return payout, payout - cost
