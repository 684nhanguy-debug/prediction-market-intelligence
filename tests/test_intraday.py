"""Intraday weather model: settlement semantics and climate-day boundaries."""
from datetime import date, datetime, timezone

import numpy as np

from src.models.intraday_weather import IntradayWeather, climate_day_bounds


def test_bracket_semantics_match_kalshi():
    draws = np.array([30, 31, 32, 33, 38, 39, 40, 41])
    sp = IntradayWeather.strike_prob
    assert sp(draws, "greater", 38, None) == 3 / 8          # "39° or above"
    assert sp(draws, "less", None, 31) == 1 / 8             # "30° or below"
    assert sp(draws, "between", 31, 32) == 2 / 8            # "31° to 32°" inclusive


def test_climate_day_uses_standard_time_even_in_summer():
    start, end = climate_day_bounds(date(2026, 7, 4), "America/New_York")
    assert datetime.fromtimestamp(start, timezone.utc).hour == 5      # midnight EST = 05:00 UTC
    assert end - start == 86400
