"""Google News RSS headlines per team, scored with VADER sentiment and keyword flags."""
from __future__ import annotations

import re
from email.utils import parsedate_to_datetime

import feedparser
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.data.db import upsert, utcnow
from src.data.http import get_text

_vader = SentimentIntensityAnalyzer()

# Headline keywords that often move a line before stats catch up.
FLAGS = {
    "trade": r"\btrade[sd]?\b|\btrading\b|\bdeal(s|t)?\b",
    "rumor": r"\brumou?rs?\b|\breportedly\b",
    "coaching": r"\bcoach\b.*\b(fired|out|hire[sd]?|interim)\b|\bfired\b",
    "injury": r"\binjur(y|ed|ies)\b|\bout for\b|\bACL\b|\bsprain|\bconcussion|\bsurgery\b",
    "discipline": r"\bsuspend(ed|sion)\b|\bfined\b|\barrest(ed)?\b",
    "locker_room": r"\blocker room\b|\bfeud\b|\bunhappy\b|\bdrama\b|\bturmoil\b",
}


def score_headline(title: str) -> tuple[float, list[str]]:
    flags = [k for k, pat in FLAGS.items() if re.search(pat, title, re.I)]
    return _vader.polarity_scores(title)["compound"], flags


def fetch_team_news(team_name: str, league: str) -> list[dict]:
    q = f'"{team_name}" {league.upper()}'
    xml = get_text("https://news.google.com/rss/search",
                   {"q": q + " when:7d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    feed = feedparser.parse(xml)
    now, rows = utcnow(), []
    for e in feed.entries[:40]:
        title = re.sub(r"\s+-\s+[^-]+$", "", e.get("title", ""))  # strip " - Publisher"
        sent, flags = score_headline(title)
        try:
            published = parsedate_to_datetime(e.published).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            published = None
        rows.append({
            "link": e.get("link"), "league": league, "team": team_name, "title": title,
            "source": (e.get("source") or {}).get("title"), "published": published,
            "sentiment": sent, "flags": ",".join(flags), "fetched_at": now,
        })
    return rows


def ingest_news(conn, league: str, team_names: list[str]) -> int:
    n = 0
    for name in team_names:
        try:
            n += upsert(conn, "news", fetch_team_news(name, league))
        except Exception:
            continue
    return n
