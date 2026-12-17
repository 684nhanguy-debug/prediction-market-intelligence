"""A small shared HTTP helper: retries, polite back-off, and a per-host rate limit.

Kalshi's public API allows roughly 5 requests/second for unauthenticated reads, so every call
to a host goes through a shared token bucket (thread-safe, since downloads run in parallel).
"""
from __future__ import annotations

import threading
import time
from urllib.parse import urlparse

import requests

from src.config import USER_AGENT

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})
_adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
_session.mount("https://", _adapter)

RATE_LIMITS = {"api.elections.kalshi.com": 5.0, "mesonet.agron.iastate.edu": 0.2}  # requests per second (candle calls cost 50 of 600 points)
_locks: dict[str, threading.Lock] = {}
_next_slot: dict[str, float] = {}


def _throttle(url: str) -> None:
    host = urlparse(url).netloc
    rate = RATE_LIMITS.get(host)
    if not rate:
        return
    lock = _locks.setdefault(host, threading.Lock())
    with lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = slot + 1.0 / rate
    time.sleep(max(0.0, slot - now))


def get_json(url: str, params: dict | None = None, retries: int = 6, timeout: int = 10) -> dict:
    for attempt in range(retries):
        _throttle(url)
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                raise
            if attempt == retries - 1:
                raise
            wait = min(30.0, 1.0 * 2**attempt)
            if status == 429:
                print(f"  rate-limited by {urlparse(url).netloc}; waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def get_text(url: str, params=None, timeout: int = 30, retries: int = 5) -> str:
    for attempt in range(retries):
        _throttle(url)
        r = _session.get(url, params=params, timeout=timeout)
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(min(60.0, 5.0 * 2**attempt))
            continue
        r.raise_for_status()
        return r.text
    raise RuntimeError("unreachable")
