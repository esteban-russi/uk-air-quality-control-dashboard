"""Shared caching, generation tracking, and freshness helpers."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone

import streamlit as st

from src.config import CACHE_TTL_SECONDS, TIME_RANGES
from src.graph.chain import analysis_chain

CacheKey = tuple[str, str]
REFRESH_COOLDOWN_SECONDS: int = 60


def _to_utc(dt: datetime) -> datetime:
    """Normalise a datetime to UTC (naive datetimes are treated as UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_generation(
    generations: dict[CacheKey, int],
    lock: threading.Lock,
    key: CacheKey,
) -> int:
    """Return the current cache generation for a (city, range_key) pair."""
    with lock:
        return generations.get(key, 0)


def can_refresh(
    fetched_at: datetime | None,
    now: datetime | None = None,
    cooldown_seconds: int = REFRESH_COOLDOWN_SECONDS,
) -> bool:
    """Return True if the entry is old enough (or missing) to allow a manual refresh."""
    if fetched_at is None:
        return True
    current = _to_utc(now) if now is not None else datetime.now(timezone.utc)
    age_seconds = (current - _to_utc(fetched_at)).total_seconds()
    return age_seconds >= cooldown_seconds


def bump_generation(
    generations: dict[CacheKey, int],
    lock: threading.Lock,
    key: CacheKey,
    fetched_at: datetime | None = None,
    now: datetime | None = None,
    cooldown_seconds: int = REFRESH_COOLDOWN_SECONDS,
) -> tuple[int, bool]:
    """Increment the cache generation for key if outside the refresh cooldown.

    Returns:
        A tuple of (generation, bumped), where bumped is False if the refresh was
        ignored because the existing entry is younger than cooldown_seconds.
    """
    with lock:
        current_gen = generations.get(key, 0)
        if not can_refresh(fetched_at, now=now, cooldown_seconds=cooldown_seconds):
            return current_gen, False
        new_gen = current_gen + 1
        generations[key] = new_gen
        return new_gen, True


def format_freshness(
    fetched_at: datetime,
    now: datetime | None = None,
    ttl_seconds: int = CACHE_TTL_SECONDS,
) -> str:
    """Format a human-readable freshness line for the dashboard info banner."""
    fetched_utc = _to_utc(fetched_at)
    current = _to_utc(now) if now is not None else datetime.now(timezone.utc)
    elapsed_seconds = max(0, int((current - fetched_utc).total_seconds()))

    if elapsed_seconds < 60:
        relative = "just now"
    elif elapsed_seconds < 3600:
        relative = f"{elapsed_seconds // 60} min ago"
    else:
        relative = f"{elapsed_seconds // 3600} hr ago"

    clock_utc = fetched_utc.strftime("%H:%M UTC")
    ttl_minutes = max(1, ttl_seconds // 60)
    return (
        f"Last updated {relative} ({clock_utc}). "
        f"Data is shared and refreshed at most every {ttl_minutes} minutes."
    )


@st.cache_resource
def get_generation_store() -> tuple[dict[CacheKey, int], threading.Lock]:
    """Return the process-wide (generations dict, lock) shared across all sessions."""
    return {}, threading.Lock()


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_and_analyse_cached(city: str, range_key: str, generation: int) -> dict:
    """Fetch air quality data and generate LLM analysis, cached across sessions.

    Raises on fetch errors so failed responses are never cached.
    """
    _ = generation  # Participates in the Streamlit cache key for global invalidation.
    range_cfg = TIME_RANGES[range_key]
    result = asyncio.run(
        analysis_chain.ainvoke({
            "city": city,
            "hours": range_cfg["hours"],
            "granularity": range_cfg["granularity"],
            "range_label": range_key.lower(),
        })
    )
    if result.get("error"):
        raise RuntimeError(result["error"])
    data = result.get("measurements")
    if data is None:
        raise RuntimeError(f"No air quality data returned for {city}.")
    return {
        "data": data,
        "analysis": result.get("analysis", ""),
    }
