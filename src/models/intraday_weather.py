"""Intraday model for daily-high temperature markets.

At a decision time T on day D (e.g. 2pm local), the official high is

    high = max(hottest reading so far today, hottest reading still to come) + settlement gap

* hottest so far      : observed at the station (known at T)
* hottest still to come: the forecast for the remaining hours (issued ~24h earlier), corrected by
                        how that same forecast missed at this hour over the previous 45 days
* settlement gap      : the NWS climate report (what Kalshi settles on) records the true peak from
                        continuous sensing, which usually sits 0-2°F above the hourly readings;
                        its distribution is learned from the previous 60 days

The pieces are combined by simulation (4,000 draws), then each bracket's probability is the share of
draws that land in it. Only data that existed before T is used; calibration windows end the day before D.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.data.intraday import CLI_STATION, IEM_STATION

STANDARD_OFFSET_H = {"America/New_York": -5, "America/Chicago": -6}
BIAS_WINDOW_DAYS = 45
GAP_WINDOW_DAYS = 60
N_DRAWS = 4000


def climate_day_bounds(day: date, tz: str) -> tuple[int, int]:
    """NWS climate days run midnight-to-midnight local STANDARD time, even during daylight saving."""
    off = timezone(timedelta(hours=STANDARD_OFFSET_H[tz]))
    start = int(datetime(day.year, day.month, day.day, tzinfo=off).timestamp())
    return start, start + 86400


class IntradayWeather:
    def __init__(self, conn, series: str, cfg: dict, seed: int = 3, method: str = "empirical"):
        self.series, self.tz, self.method = series, cfg["tz"], method
        st = IEM_STATION[series]
        self.obs = pd.read_sql_query("SELECT ts, tmpf FROM station_obs WHERE station=? ORDER BY ts", conn, params=(st,))
        self.fc = pd.read_sql_query("SELECT ts, fc_prev1 FROM hourly_forecasts WHERE series_ticker=? ORDER BY ts",
                                    conn, params=(series,))
        cli = pd.read_sql_query("SELECT day, high FROM cli_highs WHERE series_ticker=?", conn, params=(series,))
        self.cli = dict(zip(cli["day"], cli["high"]))
        self.rng = np.random.default_rng(seed)
        self._hist: dict[int, pd.DataFrame] = {}

    # -------------------------------------------------- per-day facts
    def _window_max(self, df: pd.DataFrame, col: str, a: int, b: int) -> float:
        v = df.loc[(df["ts"] > a) & (df["ts"] <= b), col]
        return float(v.max()) if len(v) else float("nan")

    def day_facts(self, day: date, hour: int) -> dict:
        start, end = climate_day_bounds(day, self.tz)
        t = int(datetime(day.year, day.month, day.day, hour, tzinfo=ZoneInfo(self.tz)).timestamp())
        return {"day": day, "t": t,
                "obs_so_far": self._window_max(self.obs, "tmpf", start - 1, t),
                "fc_rest": self._window_max(self.fc, "fc_prev1", t, end),
                "obs_rest": self._window_max(self.obs, "tmpf", t, end),     # only used for past days
                "obs_day_max": self._window_max(self.obs, "tmpf", start - 1, end),
                "cli": self.cli.get(day.isoformat())}

    def history(self, hour: int) -> pd.DataFrame:
        """Facts for every day with data, at this decision hour (built once, filtered by date later)."""
        if hour not in self._hist:
            first = datetime.fromtimestamp(int(self.obs["ts"].min()), timezone.utc).date() + timedelta(days=1)
            last = datetime.fromtimestamp(int(self.obs["ts"].max()), timezone.utc).date()
            days = [first + timedelta(d) for d in range((last - first).days + 1)]
            h = pd.DataFrame([self.day_facts(d, hour) for d in days])
            h["rest_err"] = h["obs_rest"] - h["fc_rest"]
            h["gap"] = h["cli"] - h["obs_day_max"]
            self._hist[hour] = h
        return self._hist[hour]

    # -------------------------------------------------- prediction
    def distribution(self, day: date, hour: int, facts: dict | None = None) -> tuple[np.ndarray, dict] | None:
        f = facts or self.day_facts(day, hour)
        if np.isnan(f["obs_so_far"]) or np.isnan(f["fc_rest"]):
            return None
        h = self.history(hour)
        past = h[(h["day"] < day) & (h["day"] >= day - timedelta(days=BIAS_WINDOW_DAYS))]["rest_err"].dropna()
        gaps = h[(h["day"] < day) & (h["day"] >= day - timedelta(days=GAP_WINDOW_DAYS))]["gap"].dropna()
        if len(past) < 15 or len(gaps) < 15:
            return None
        bias, sd = float(past.mean()), float(max(past.std(), 0.8))
        if self.method == "simulate":
            rest = f["fc_rest"] + bias + sd * self.rng.standard_normal(N_DRAWS)
            gap = self.rng.choice(gaps.to_numpy(), size=N_DRAWS)
            high = np.round(np.maximum(f["obs_so_far"], rest) + gap)
        else:
            # "empirical": best guess = max(so far, bias-corrected rest-of-day forecast) + typical gap,
            # then add the ACTUAL misses of that same best guess on recent days at this hour.
            hh = h[(h["day"] < day) & (h["day"] >= day - timedelta(days=BIAS_WINDOW_DAYS))].dropna(
                subset=["cli", "fc_rest", "obs_so_far", "rest_err"])
            if len(hh) < 15:
                return None
            g = float(gaps.mean())
            guess_past = np.maximum(hh["obs_so_far"], hh["fc_rest"] + bias) + g
            resid = (hh["cli"] - guess_past).to_numpy()
            guess = max(f["obs_so_far"], f["fc_rest"] + bias) + g
            high = np.round(guess + self.rng.choice(resid, size=N_DRAWS))
            high = np.maximum(high, np.round(f["obs_so_far"]))  # the official high can't be below what's observed
        info = {"obs_so_far": f["obs_so_far"], "fc_rest": f["fc_rest"], "rest_bias": bias, "rest_sd": sd,
                "gap_mean": float(gaps.mean()), "expected_high": float(high.mean()), "hour": hour}
        return high, info

    @staticmethod
    def strike_prob(draws: np.ndarray, strike_type: str, floor, cap) -> float | None:
        if strike_type == "greater" and floor is not None and not pd.isna(floor):
            p = (draws > floor).mean()
        elif strike_type == "less" and cap is not None and not pd.isna(cap):
            p = (draws < cap).mean()
        elif strike_type == "between" and not pd.isna(floor) and not pd.isna(cap):
            p = ((draws >= floor) & (draws <= cap)).mean()
        else:
            return None
        return float(min(max(p, 0.005), 0.995))
