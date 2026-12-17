"""Pre-game features for every game, built strictly from games that finished earlier.

The function walks through games in time order. For each game it first *reads* each team's
state (Elo rating, recent results, rest...), writes those as the game's features, and only then
*updates* the state with that game's final score. That ordering is what guarantees no look-ahead:
a game's features can never contain its own result or any later result.

All features are from the home team's point of view (home minus away).
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ELO_PARAMS = {  # K-factor, home-field advantage in Elo points, between-season regression to mean
    "nba": {"k": 20.0, "hfa": 70.0, "regress": 0.25},
    "nfl": {"k": 20.0, "hfa": 48.0, "regress": 0.33},
}

FEATURES = [
    "elo_diff", "elo_prob",
    "form10_diff", "margin10_diff",
    "season_winpct_diff", "season_margin_diff",
    "sos10_diff", "split_diff",
    "rest_diff", "home_b2b", "away_b2b",
    "h2h_rate", "h2h_n",
    "bad_loss10_diff", "loss_margin10_diff", "quality_win10_diff",
    "min_games_played",
]

FEATURE_LABELS = {
    "elo_diff": "Elo rating gap (incl. home edge)", "elo_prob": "Elo win probability",
    "form10_diff": "Recent form (last 10 win %)", "margin10_diff": "Avg point margin, last 10",
    "season_winpct_diff": "Season win %", "season_margin_diff": "Season point margin",
    "sos10_diff": "Strength of schedule, last 10", "split_diff": "Home win % at home vs. away win % on road",
    "rest_diff": "Rest-day advantage", "home_b2b": "Home team on back-to-back",
    "away_b2b": "Away team on back-to-back", "h2h_rate": "Head-to-head record (last 5)",
    "h2h_n": "Head-to-head games found", "bad_loss10_diff": "Losses to weaker teams, last 10",
    "loss_margin10_diff": "Avg margin of defeats, last 10", "quality_win10_diff": "Wins vs. stronger teams, last 10",
    "min_games_played": "Games played (sample size)",
}


@dataclass
class TeamState:
    elo: float = 1500.0
    last_game: pd.Timestamp | None = None
    season: int | None = None
    season_w: int = 0
    season_n: int = 0
    season_margin: float = 0.0
    recent: deque = field(default_factory=lambda: deque(maxlen=10))  # (won, margin, opp_elo, own_elo)
    home_games: deque = field(default_factory=lambda: deque(maxlen=20))
    away_games: deque = field(default_factory=lambda: deque(maxlen=20))


def _recent_stats(s: TeamState) -> dict:
    r = list(s.recent)
    if not r:
        return {"form": 0.5, "margin": 0.0, "sos": 1500.0, "bad_loss": 0.0, "loss_margin": 0.0, "quality_win": 0.0}
    won = np.array([x[0] for x in r]); margin = np.array([x[1] for x in r])
    opp = np.array([x[2] for x in r]); own = np.array([x[3] for x in r])
    losses = ~won.astype(bool)
    return {
        "form": won.mean(),
        "margin": margin.mean(),
        "sos": opp.mean(),
        "bad_loss": float((losses & (opp < own)).mean()),          # lost to a lower-rated team
        "loss_margin": float(margin[losses].mean()) if losses.any() else 0.0,  # how badly they lose
        "quality_win": float((won.astype(bool) & (opp > own)).mean()),
    }


def build_game_features(games: pd.DataFrame, league: str) -> pd.DataFrame:
    """games: rows from the `games` table for one league. Returns one feature row per game_id."""
    p = ELO_PARAMS[league]
    g = games.copy()
    g["start"] = pd.to_datetime(g["start_time"], utc=True, format="ISO8601")
    g = g.sort_values("start")
    teams: dict[str, TeamState] = defaultdict(TeamState)
    h2h: dict[frozenset, deque] = defaultdict(lambda: deque(maxlen=5))  # (winner) per pairing
    out = []

    for row in g.itertuples(index=False):
        H, A = teams[row.home], teams[row.away]
        for s in (H, A):  # new season: regress Elo toward the mean, reset season stats
            if s.season != row.season:
                if s.season is not None:
                    s.elo = 1500 + (1 - p["regress"]) * (s.elo - 1500)
                s.season, s.season_w, s.season_n, s.season_margin = row.season, 0, 0, 0.0
        hfa = 0.0 if row.neutral_site else p["hfa"]
        elo_diff = H.elo + hfa - A.elo
        hs, as_ = _recent_stats(H), _recent_stats(A)

        def rest(s):
            return 7.0 if s.last_game is None else min((row.start - s.last_game).total_seconds() / 86400, 7.0)

        hr, ar = rest(H), rest(A)
        pair = h2h[frozenset((row.home, row.away))]
        h2h_wins = [1.0 if w == row.home else 0.0 for w in pair]
        hh = np.mean([x[0] for x in H.home_games]) if H.home_games else 0.5
        aa = np.mean([x[0] for x in A.away_games]) if A.away_games else 0.5

        out.append({
            "game_id": row.game_id, "league": league, "start_time": row.start_time,
            "season": row.season, "home": row.home, "away": row.away,
            "completed": row.completed,
            "home_win": (float(row.home_score > row.away_score) if row.completed else np.nan),
            "elo_diff": elo_diff,
            "elo_prob": 1 / (1 + 10 ** (-elo_diff / 400)),
            "form10_diff": hs["form"] - as_["form"],
            "margin10_diff": hs["margin"] - as_["margin"],
            "season_winpct_diff": (H.season_w / H.season_n if H.season_n else 0.5)
                                  - (A.season_w / A.season_n if A.season_n else 0.5),
            "season_margin_diff": (H.season_margin / H.season_n if H.season_n else 0.0)
                                  - (A.season_margin / A.season_n if A.season_n else 0.0),
            "sos10_diff": (hs["sos"] - as_["sos"]) / 100,
            "split_diff": hh - aa,
            "rest_diff": hr - ar,
            "home_b2b": float(hr < 1.5), "away_b2b": float(ar < 1.5),
            "h2h_rate": (np.mean(h2h_wins) - 0.5) if h2h_wins else 0.0,
            "h2h_n": len(h2h_wins),
            "bad_loss10_diff": hs["bad_loss"] - as_["bad_loss"],
            "loss_margin10_diff": hs["loss_margin"] - as_["loss_margin"],
            "quality_win10_diff": hs["quality_win"] - as_["quality_win"],
            "min_games_played": min(H.season_n, A.season_n),
        })

        if not row.completed or pd.isna(row.home_score):
            continue
        # ---- update state with the result (only AFTER features were recorded) ----
        margin = row.home_score - row.away_score
        home_won = float(margin > 0)
        exp_home = 1 / (1 + 10 ** (-elo_diff / 400))
        mov_mult = np.log(abs(margin) + 1) * (2.2 / (abs(elo_diff) * 0.001 + 2.2))
        delta = p["k"] * mov_mult * (home_won - exp_home)
        h_pre, a_pre = H.elo, A.elo
        H.elo += delta
        A.elo -= delta
        H.recent.append((home_won, margin, a_pre, h_pre))
        A.recent.append((1 - home_won, -margin, h_pre, a_pre))
        H.home_games.append((home_won,))
        A.away_games.append((1 - home_won,))
        for s, w, m in ((H, home_won, margin), (A, 1 - home_won, -margin)):
            s.season_n += 1; s.season_w += int(w); s.season_margin += m; s.last_game = row.start
        pair.append(row.home if home_won else row.away)

    return pd.DataFrame(out)
