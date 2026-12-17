"""Which sports factors actually improve out-of-sample accuracy?

Walk-forward over every completed game since the 2023-24 season: retrain every 45 days on all
earlier games, predict the next 45 days. Score each configuration by Brier score and log loss,
overall and in each half of the test period. A factor group is only judged harmful if removing
it improves accuracy in BOTH halves (guards against picking winners by chance).

    python scripts/ablation_sports.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backtest import metrics as M  # noqa: E402
from src.backtest.dataset import game_features  # noqa: E402
from src.data.db import connect, unix_seconds  # noqa: E402
from src.features.sports import FEATURES  # noqa: E402
from src.models.sports import FundamentalModel  # noqa: E402

GROUPS = {
    "elo": ["elo_diff", "elo_prob"],
    "recent_form": ["form10_diff", "margin10_diff"],
    "season_record": ["season_winpct_diff", "season_margin_diff"],
    "schedule_strength": ["sos10_diff"],
    "home_away_splits": ["split_diff"],
    "rest": ["rest_diff", "home_b2b", "away_b2b"],
    "head_to_head": ["h2h_rate", "h2h_n"],
    "loss_quality": ["bad_loss10_diff", "loss_margin10_diff", "quality_win10_diff"],
    "sample_size": ["min_games_played"],
}


def walk_forward(feats, configs, start="2023-10-01", step_days=45):
    f = feats[(feats["completed"] == 1)].dropna(subset=["home_win"]).copy()
    f["ts"] = unix_seconds(pd.to_datetime(f["start_time"], utc=True, format="ISO8601"))
    t = int(pd.Timestamp(start, tz="UTC").timestamp())
    end, step = int(f["ts"].max()), step_days * 86400
    preds = {name: [] for name in configs}
    rows = []
    while t <= end:
        test = f[(f["ts"] >= t) & (f["ts"] < t + step)]
        train = f[f["ts"] < t - 6 * 3600]
        if len(test) and len(train) > 300:
            rows.append(test[["home_win", "ts", "elo_prob"]])
            for name, kw in configs.items():
                preds[name].append(FundamentalModel(**kw).fit(train).predict(test))
        t += step
    base = pd.concat(rows)
    for name in configs:
        base[name] = np.concatenate(preds[name])
    return base


def score(df, cols):
    half = df["ts"] < df["ts"].median()
    out = []
    for c in cols:
        out.append({"config": c, "brier": M.brier(df[c], df.home_win), "logloss": M.log_loss(df[c], df.home_win),
                    "brier_1st_half": M.brier(df.loc[half, c], df.loc[half, "home_win"]),
                    "brier_2nd_half": M.brier(df.loc[~half, c], df.loc[~half, "home_win"])})
    return pd.DataFrame(out)


def run(league):
    conn = connect()
    feats = game_features(conn, league)
    base_feats = FEATURES
    configs = {
        "full (LR+GB)": {"league": league, "features": base_feats, "gb_weight": 0.5, "C": 0.5},
        "full LR only": {"league": league, "features": base_feats, "gb_weight": 0.0, "C": 0.5},
        "full GB only": {"league": league, "features": base_feats, "gb_weight": 1.0, "C": 0.5},
        "current spec": {"league": league},
        "Elo only (LR)": {"league": league, "features": ["elo_diff"], "gb_weight": 0.0, "C": 1.0},
        "Elo + rest": {"league": league, "features": ["elo_diff", "rest_diff", "home_b2b", "away_b2b"],
                       "gb_weight": 0.0, "C": 1.0},
        "Elo + rest + recent form": {"league": league, "features": ["elo_diff", "rest_diff", "home_b2b", "away_b2b",
                                                                    "form10_diff", "margin10_diff"],
                                     "gb_weight": 0.0, "C": 1.0},
        "Elo + season margin": {"league": league, "features": ["elo_diff", "season_margin_diff"],
                                "gb_weight": 0.0, "C": 1.0},
    }
    for g, cols in GROUPS.items():
        configs[f"drop {g}"] = {"league": league, "features": [c for c in base_feats if c not in cols],
                                "gb_weight": 0.0, "C": 0.5}
    df = walk_forward(feats, configs)
    res = score(df, list(configs) + ["elo_prob"]).sort_values("brier")
    ref = res.set_index("config").loc["full LR only"]
    res["vs_full_LR"] = res["brier"] - ref["brier"]
    res["helps_if_dropped_both_halves"] = (res["brier_1st_half"] < ref["brier_1st_half"]) & \
                                          (res["brier_2nd_half"] < ref["brier_2nd_half"])
    print(f"\n=== {league.upper()} · {len(df):,} out-of-sample games ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return res


if __name__ == "__main__":
    for lg in sys.argv[1:] or ["nba", "nfl"]:
        run(lg)
