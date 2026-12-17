"""ESPN public JSON endpoints: schedules, final scores, and current injury reports.

ESPN is used as the single source for NBA and NFL because the same endpoints work for every
league and they are reachable from GitHub Actions (stats.nba.com blocks most cloud IPs).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

from src.config import ESPN_BASE, SPORTS_HISTORY_START
from src.data.db import upsert, utcnow
from src.data.http import get_json


def parse_scoreboard(data: dict, league: str) -> list[dict]:
    rows, now = [], utcnow()
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        if "home" not in teams or "away" not in teams:
            continue
        status = ev.get("status", {}).get("type", {})
        h, a = teams["home"], teams["away"]

        def score(c):
            try:
                return float(c.get("score")) if status.get("completed") else None
            except (TypeError, ValueError):
                return None

        rows.append({
            "game_id": f"{league}-{ev['id']}",
            "league": league,
            "season": ev.get("season", {}).get("year"),
            "season_type": ev.get("season", {}).get("type"),
            "start_time": ev["date"].replace("Z", ":00Z") if len(ev["date"]) == 17 else ev["date"],
            "home": h["team"]["abbreviation"], "away": a["team"]["abbreviation"],
            "home_name": h["team"].get("displayName"), "away_name": a["team"].get("displayName"),
            "home_score": score(h), "away_score": score(a),
            "completed": int(bool(status.get("completed"))),
            "neutral_site": int(bool(comp.get("neutralSite"))),
            "fetched_at": now,
        })
    return rows


def fetch_day(espn_path: str, league: str, day: date) -> list[dict]:
    data = get_json(f"{ESPN_BASE}/{espn_path}/scoreboard", {"dates": day.strftime("%Y%m%d"), "limit": 100})
    return parse_scoreboard(data, league)


def ingest_games(conn, league: str, espn_path: str, start: date | None = None,
                 end: date | None = None, refresh_days: int = 4, workers: int = 8) -> int:
    """Fetch every day in [start, end]. Days already stored are skipped, except the last
    `refresh_days` and anything in the future (scores and schedules change)."""
    today = datetime.now(timezone.utc).date()
    start = start or date.fromisoformat(SPORTS_HISTORY_START[league])
    end = end or today + timedelta(days=10)
    done = {r[0] for r in conn.execute("SELECT day FROM fetched_days WHERE league=?", (league,))}
    days = [start + timedelta(d) for d in range((end - start).days + 1)]
    todo = [d for d in days if d.isoformat() not in done or d >= today - timedelta(refresh_days)]

    def work(d):
        try:
            return d, fetch_day(espn_path, league, d)
        except Exception:
            return d, None

    n = 0
    with ThreadPoolExecutor(workers) as pool:
        for d, rows in pool.map(work, todo):
            if rows is None:
                continue
            n += upsert(conn, "games", rows)
            conn.execute("INSERT OR REPLACE INTO fetched_days VALUES (?,?,?)", (league, d.isoformat(), utcnow()))
    conn.commit()
    return n


def ingest_injuries(conn, league: str, espn_path: str) -> int:
    """ESPN only publishes the *current* injury report, so we snapshot it daily with a timestamp."""
    data = get_json(f"{ESPN_BASE}/{espn_path}/injuries")
    now, rows = utcnow(), []
    for team in data.get("injuries", []):
        team_name = team.get("displayName")
        for inj in team.get("injuries", []):
            athlete = inj.get("athlete", {})
            rows.append({
                "league": league,
                "team": team_name,
                "player": athlete.get("displayName") or inj.get("id"),
                "status": inj.get("status"),
                "detail": (inj.get("shortComment") or "")[:300],
                "fetched_at": now,
            })
    return upsert(conn, "injuries", rows)
