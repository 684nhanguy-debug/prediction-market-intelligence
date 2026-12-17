"""Central settings. Every knob the strategy uses lives here so it is easy to find and change.

Values can be overridden with environment variables (or a local .env file), e.g. EDGE_THRESHOLD=0.07.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional: load a local .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = Path(os.getenv("PMI_DB_PATH", DATA_DIR / "pmi.db"))

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports"

# Kalshi series we track, grouped by category. Each sports series maps to an ESPN league.
SPORTS_SERIES = {
    "KXNBAGAME": {"league": "nba", "espn_path": "basketball/nba"},
    "KXNFLGAME": {"league": "nfl", "espn_path": "football/nfl"},
}

# Threshold-style markets ("Will X be above K?"): each series has a forecaster that outputs a
# mean and standard deviation for the quantity, which become a probability for every strike.
#   unit = the precision the official number is reported in (used for rounding at the strike).
THRESHOLD_SERIES = {
    # ---- economics (FRED; release lag = days after the reference month starts until it's published)
    "KXCPI":      {"category": "economics", "kind": "fred", "fred": "CPIAUCSL", "transform": "mom",
                   "unit": 0.1, "lag_days": 46, "label": "CPI MoM %"},
    "KXCPICORE":  {"category": "economics", "kind": "fred", "fred": "CPILFESL", "transform": "mom",
                   "unit": 0.1, "lag_days": 46, "label": "Core CPI MoM %"},
    "KXCPIYOY":   {"category": "economics", "kind": "fred", "fred": "CPIAUCNS", "transform": "yoy",
                   "unit": 0.1, "lag_days": 46, "label": "CPI YoY %"},
    "KXPAYROLLS": {"category": "economics", "kind": "fred", "fred": "PAYEMS", "transform": "diff_jobs",
                   "unit": 1000, "lag_days": 38, "label": "Nonfarm payrolls change"},
    "KXU3":       {"category": "economics", "kind": "fred", "fred": "UNRATE", "transform": "level",
                   "unit": 0.1, "lag_days": 38, "label": "Unemployment rate %"},
    # ---- weather (daily high at the NWS station Kalshi settles on)
    "KXHIGHNY":   {"category": "weather", "kind": "temp", "lat": 40.7789, "lon": -73.9692,
                   "tz": "America/New_York", "unit": 1, "label": "NYC (Central Park) high °F"},
    "KXHIGHCHI":  {"category": "weather", "kind": "temp", "lat": 41.7861, "lon": -87.7522,
                   "tz": "America/Chicago", "unit": 1, "label": "Chicago (Midway) high °F"},
    "KXHIGHMIA":  {"category": "weather", "kind": "temp", "lat": 25.7881, "lon": -80.3169,
                   "tz": "America/New_York", "unit": 1, "label": "Miami high °F"},
    "KXHIGHAUS":  {"category": "weather", "kind": "temp", "lat": 30.1831, "lon": -97.6800,
                   "tz": "America/Chicago", "unit": 1, "label": "Austin high °F"},
    # ---- politics
    "KXAPRPOTUS": {"category": "politics", "kind": "approval", "unit": 0.1,
                   "label": "Presidential approval (RCP average)"},
}
# Only backtest threshold markets that close after this date (bounds the number of price downloads).
THRESHOLD_HISTORY_START = {"economics": "2023-01-01", "weather": "2026-01-01", "politics": "2025-09-01"}

# Seasons of ESPN game history to pull for training (calendar start dates, ET).
SPORTS_HISTORY_START = {"nba": "2022-10-01", "nfl": "2022-09-01"}


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# --- Trading rules -------------------------------------------------------
EDGE_THRESHOLD = _f("EDGE_THRESHOLD", 0.05)      # trade when |model - market| > 5 points
KELLY_FRACTION = _f("KELLY_FRACTION", 0.25)      # 0.25x Kelly
MAX_TRADE_FRACTION = _f("MAX_TRADE_FRACTION", 0.02)     # never risk > 2% of bankroll on one trade
MAX_CATEGORY_FRACTION = _f("MAX_CATEGORY_FRACTION", 0.20)  # <= 20% of bankroll open per category
STARTING_BANKROLL = _f("STARTING_BANKROLL", 10_000.0)
MIN_PRICE, MAX_PRICE = 0.05, 0.95                # skip near-certain contracts (thin, fee-heavy)
MAX_SPREAD = _f("MAX_SPREAD", 0.06)              # skip markets with a bid/ask spread wider than this

# Kalshi taker fee: ceil(0.07 * contracts * P * (1 - P)) to the next cent.
KALSHI_TAKER_FEE_RATE = 0.07

# When the model "decides": this many minutes before scheduled start.
DECISION_LEAD_MINUTES = 60

# --- Signal thresholds ---------------------------------------------------
MOMENTUM_MOVE = 0.08       # price moved >= 8 cents over the lookback
MOMENTUM_LOOKBACK_H = 24
VOLUME_SPIKE_RATIO = 3.0   # latest-hour volume >= 3x trailing hourly average
LONGSHOT_PRICE = 0.15      # contracts priced <= 15c

FRED_API_KEY = os.getenv("FRED_API_KEY", "")
USER_AGENT = "prediction-market-intelligence/0.1 (research; paper trading only)"
