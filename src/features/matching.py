"""Link Kalshi game markets to ESPN games.

A Kalshi event ticker looks like KXNBAGAME-26DEC16LALMIN: series, date (YYMMMDD, US Eastern),
then the two team codes. Each event has one market per team, e.g. ...-LAL and ...-MIN, where
YES means that team wins. We find the ESPN game on that date involving both teams.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import pandas as pd

from src.data.db import read_sql, upsert

# Kalshi code -> ESPN abbreviation, where they differ.
ALIASES = {
    "nba": {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX"},
    "nfl": {"JAC": "JAX", "LA": "LAR", "WAS": "WSH", "LVR": "LV"},
}
_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}


def parse_event_date(event_ticker: str) -> datetime | None:
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", event_ticker)
    if not m or m.group(2) not in _MONTHS:
        return None
    return datetime(2000 + int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3)))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", (s or "").lower())


def team_matches(code: str, sub_title: str, abbr: str, full_name: str, league: str) -> bool:
    if ALIASES.get(league, {}).get(code, code) == abbr or code == abbr:
        return True
    st, fn = _norm(sub_title), _norm(full_name)
    return bool(st) and (fn.startswith(st) or st.startswith(fn))


def build_market_game_map(conn, series_ticker: str, league: str) -> pd.DataFrame:
    markets = read_sql(conn, "SELECT ticker, event_ticker, yes_sub_title FROM markets WHERE series_ticker=?",
                       (series_ticker,))
    games = read_sql(conn, "SELECT game_id, start_time, home, away, home_name, away_name FROM games WHERE league=?",
                     (league,))
    if markets.empty or games.empty:
        return pd.DataFrame()
    games["start"] = pd.to_datetime(games["start_time"], utc=True, format="ISO8601")
    # ESPN times are UTC; a US evening game on date D can start after midnight UTC on D+1.
    games["et_date"] = (games["start"] - pd.Timedelta(hours=5)).dt.date
    by_date = {d: g for d, g in games.groupby("et_date")}

    rows = []
    for ev, grp in markets.groupby("event_ticker"):
        d = parse_event_date(ev)
        if d is None:
            continue
        cands = pd.concat([by_date.get((d + timedelta(k)).date(), pd.DataFrame()) for k in (0, -1, 1)])
        for _, mk in grp.iterrows():
            code = mk["ticker"].rsplit("-", 1)[-1]
            for _, g in cands.iterrows():
                home_hit = team_matches(code, mk["yes_sub_title"], g["home"], g["home_name"], league)
                away_hit = team_matches(code, mk["yes_sub_title"], g["away"], g["away_name"], league)
                if home_hit == away_hit:
                    continue
                # The *other* market in the event must be the opponent, to avoid mismatching rematches.
                others = [t.rsplit("-", 1)[-1] for t in grp["ticker"] if t != mk["ticker"]]
                opp_abbr, opp_name = (g["away"], g["away_name"]) if home_hit else (g["home"], g["home_name"])
                if others and not any(team_matches(o, "", opp_abbr, opp_name, league) or
                                      _norm(o) in _norm(opp_name) for o in others):
                    sub_other = grp.loc[grp["ticker"] != mk["ticker"], "yes_sub_title"]
                    if not any(team_matches("", s, opp_abbr, opp_name, league) for s in sub_other):
                        continue
                rows.append({"ticker": mk["ticker"], "game_id": g["game_id"],
                             "yes_team": g["home"] if home_hit else g["away"], "yes_is_home": int(home_hit)})
                break
    upsert(conn, "market_game_map", rows)
    return pd.DataFrame(rows)
