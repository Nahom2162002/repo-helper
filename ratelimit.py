"""Daily question quotas for the public web app.

Two counters per UTC day, so the site owner's API spend is bounded:
- per visitor (keyed by a salted hash of their IP, so raw IPs are never stored),
- across the whole site.

In production the counters live in Upstash Redis (via its REST API, so no extra
dependency). Locally, without Redis configured, an in-memory counter is used. On
Vercel without Redis the app refuses questions rather than run unmetered.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from config import GLOBAL_DAILY_LIMIT, PER_IP_DAILY_LIMIT

_TWO_DAYS = 2 * 24 * 60 * 60


class LimiterUnavailable(Exception):
    """The quota store can't be reached or isn't configured; fail closed."""


class Limiter(Protocol):
    def hit(self, key: str, ttl_seconds: int) -> int:
        """Increment key and return its new count."""
        ...


class MemoryLimiter:
    """Process-local counters for local development and tests."""

    def __init__(self) -> None:
        self._counts: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, ttl_seconds: int) -> int:
        now = time.time()
        with self._lock:
            count, expires = self._counts.get(key, (0, 0.0))
            if expires < now:
                count = 0
            count += 1
            self._counts[key] = (count, now + ttl_seconds)
            return count


class UpstashLimiter:
    """Counters in Upstash Redis, using the REST /pipeline endpoint (INCR + EXPIRE in one call)."""

    def __init__(self, url: str, token: str, timeout: float = 5.0) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def hit(self, key: str, ttl_seconds: int) -> int:
        body = json.dumps([["INCR", key], ["EXPIRE", key, str(ttl_seconds)]]).encode()
        request = urllib.request.Request(
            f"{self.url}/pipeline",
            data=body,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                results = json.loads(resp.read())
        except Exception as e:  # network, HTTP or JSON error: refuse rather than run unmetered
            raise LimiterUnavailable(f"Upstash request failed: {type(e).__name__}") from e
        first = results[0] if isinstance(results, list) and results else {}
        if not isinstance(first, dict) or "error" in first or not isinstance(first.get("result"), int):
            raise LimiterUnavailable(f"Unexpected Upstash response: {str(results)[:200]}")
        return first["result"]


def limiter_from_env() -> Limiter:
    """Upstash if configured (Vercel's integration sets KV_REST_API_*), else memory locally."""
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    token = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if url and token:
        return UpstashLimiter(url, token)
    if os.environ.get("VERCEL"):
        raise LimiterUnavailable(
            "No Upstash Redis configured. Connect an Upstash Redis store to the Vercel project "
            "(it sets KV_REST_API_URL and KV_REST_API_TOKEN)."
        )
    return MemoryLimiter()


@dataclass(frozen=True)
class Quota:
    allowed: bool
    remaining: int  # questions this visitor has left today (after this one, if allowed)
    reason: str = ""


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def visitor_id(ip: str) -> str:
    """Salted hash of the IP: stable for a day's counting, but the IP itself is never stored."""
    salt = os.environ.get("RATE_LIMIT_SALT", "repo-helper")
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:20]


def check_quota(limiter: Limiter, ip: str, now: datetime | None = None) -> Quota:
    """Count this question against the visitor's and the site's daily quotas."""
    day = (now or datetime.now(timezone.utc)).strftime("%Y%m%d")
    per_ip = _int_env("PER_IP_DAILY_LIMIT", PER_IP_DAILY_LIMIT)
    site = _int_env("GLOBAL_DAILY_LIMIT", GLOBAL_DAILY_LIMIT)

    used = limiter.hit(f"rh:ip:{visitor_id(ip)}:{day}", _TWO_DAYS)
    if used > per_ip:
        return Quota(False, 0, f"You've used all {per_ip} questions for today. Come back tomorrow (UTC).")
    site_used = limiter.hit(f"rh:global:{day}", _TWO_DAYS)
    if site_used > site:
        return Quota(False, 0, "The demo has reached its daily question limit. Please try again tomorrow (UTC).")
    return Quota(True, per_ip - used)
