"""Sports forecasting models.

Two stages:
1. FundamentalModel: predicts P(home team wins) from team stats only, never from prices.
   It averages a calibrated logistic regression and a calibrated gradient-boosting model.
2. MarketBlend: starts from the market price and lets our model pull it toward its view by a
   learned amount, fitted on earlier settled Kalshi markets. It answers "how far should I trust
   my model over the crowd?"
   Its output is the final "my probability".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.sports import FEATURE_LABELS, FEATURES

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


# Chosen by ablation (scripts/ablation_sports.py): walk-forward over 4,366 NBA and 1,017 NFL games
# since 2023-24, keeping only factor groups whose inclusion improved Brier score in BOTH halves of
# the test period. Gradient boosting, head-to-head, loss quality, schedule strength, home/away
# splits, season record and sample size all made predictions worse and were removed.
#   NBA: Elo + rest + recent form, logistic regression   Brier 0.2118 (was 0.2137 with every factor)
#   NFL: Elo only                                          Brier 0.2197 (was 0.2217)
LEAGUE_SPEC = {
    "nba": {"features": ["elo_diff", "rest_diff", "home_b2b", "away_b2b", "form10_diff", "margin10_diff"],
            "gb_weight": 0.0, "C": 1.0},
    "nfl": {"features": ["elo_diff"], "gb_weight": 0.0, "C": 1.0},
}


class FundamentalModel:
    def __init__(self, league: str = "nba", features: list[str] | None = None,
                 gb_weight: float | None = None, C: float | None = None):
        spec = LEAGUE_SPEC.get(league, LEAGUE_SPEC["nba"])
        self.features = features if features is not None else spec["features"]
        self.gb_weight = gb_weight if gb_weight is not None else spec["gb_weight"]
        self.C = C if C is not None else spec["C"]

    def fit(self, df: pd.DataFrame) -> "FundamentalModel":
        X, y = df[self.features].fillna(0).values, df["home_win"].astype(int).values
        method = "isotonic" if len(y) >= 2000 else "sigmoid"  # isotonic needs lots of data
        self.lr = CalibratedClassifierCV(
            make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000)), method=method, cv=5
        ).fit(X, y)
        self.gb = None if self.gb_weight == 0 else CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                           min_samples_leaf=40, l2_regularization=1.0),
            method=method, cv=5,
        )
        if self.gb is not None:
            self.gb.fit(X, y)
        # An uncalibrated LR on standardized features, used only to explain predictions.
        self.explainer = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000)).fit(X, y)
        self.n_train = len(y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].fillna(0).values
        p = self.lr.predict_proba(X)[:, 1]
        if self.gb is None:
            return p
        return (1 - self.gb_weight) * p + self.gb_weight * self.gb.predict_proba(X)[:, 1]

    def explain(self, row: pd.Series, top: int = 4, yes_is_home: bool = True) -> list[dict]:
        """Top factors pushing the prediction, as signed log-odds contributions."""
        scaler = self.explainer.named_steps["standardscaler"]
        lr = self.explainer.named_steps["logisticregression"]
        x = row[self.features].astype(float).fillna(0).values
        z = (x - scaler.mean_) / np.where(scaler.scale_ == 0, 1, scaler.scale_)
        contrib = lr.coef_[0] * z * (1 if yes_is_home else -1)
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"factor": FEATURE_LABELS.get(self.features[i], self.features[i]),
                 "value": round(float(x[i]), 3), "impact": round(float(contrib[i]), 3)} for i in order]


class MarketBlend:
    """Final probability = sigmoid( logit(market) + c * (logit(mine) - logit(market)) ).

    The market price is the baseline. The model may only pull it toward its own view, by a
    fraction 0 <= c <= 1 fitted on earlier, settled markets with a ridge penalty that shrinks it
    to zero, i.e. toward "trust the market". With little history, or a model that adds nothing,
    c -> 0 and no edges appear. That is the conservative failure mode we want. (A free intercept
    was tried and removed: it bet one side across every strike and lost out of sample.)
    """
    MIN_ROWS = 200
    RIDGE = 10.0

    def fit(self, market_prob, fundamental_prob, outcome) -> "MarketBlend":
        y = np.asarray(outcome, dtype=float)
        self.ok = len(y) >= self.MIN_ROWS
        self.c = 0.0
        if not self.ok:
            return self
        lm = logit(market_prob)
        d = logit(fundamental_prob) - lm
        c = 0.0
        for _ in range(50):  # Newton-Raphson: ridge logistic regression with logit(market) as offset
            p = 1 / (1 + np.exp(-(lm + c * d)))
            grad = d @ (p - y) + self.RIDGE * c
            hess = (d * d) @ (p * (1 - p)) + self.RIDGE
            step = grad / hess
            c -= step
            if abs(step) < 1e-9:
                break
        self.c = float(np.clip(c, 0.0, 1.0))
        return self

    def predict(self, market_prob, fundamental_prob) -> np.ndarray:
        lm = logit(market_prob)
        if not self.ok:
            return np.asarray(market_prob, dtype=float)  # no history yet: no opinion beyond the price
        z = lm + self.c * (logit(fundamental_prob) - lm)
        return 1 / (1 + np.exp(-z))

    @property
    def weights(self) -> dict:
        # In log-odds: final = (1-c)*market + c*mine
        return {"market": 1 - self.c, "model": self.c, "ready": bool(self.ok)}
