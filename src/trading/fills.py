"""Fill models: how many of the contracts we wanted could we really have bought?

The backtest's default ("ideal") assumes every order fills in full at the quoted ask. That's
optimistic: the ask might only have had a few contracts behind it, or the quote might have gone
stale. The "realistic" model asks the trade tape instead:

    Over the hours after our decision, how many contracts did other buyers take on the SAME side
    at our price or better? That's liquidity that demonstrably existed. We assume we could have
    captured only a fraction of it (we'd be competing with those buyers), at our limit price.

If nobody traded on our side at our price, the order doesn't fill at all.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FillModel:
    name: str
    hours: int | None          # None = ideal (no tape check)
    participation: float = 1.0  # share of observed same-side volume we could have taken

    @property
    def ideal(self) -> bool:
        return self.hours is None


FILL_MODELS = {
    "ideal": FillModel("ideal", None),
    "realistic": FillModel("realistic", hours=2, participation=0.25),
    "strict": FillModel("strict", hours=1, participation=0.10),
}


def fillable_contracts(tape: pd.DataFrame | None, side: str, limit_price: float, model: FillModel) -> float:
    """tape: this market's rows from fill_tape (hour_offset, taker_side, price, contracts)."""
    if model.ideal:
        return float("inf")
    if tape is None or tape.empty:
        return 0.0
    m = (tape["hour_offset"] < model.hours) & (tape["taker_side"] == side) & (tape["price"] <= limit_price + 1e-9)
    return float(tape.loc[m, "contracts"].sum() * model.participation)
