"""Tests for shared cache generation tracking, refresh cooldown, and freshness formatting."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from src.cache import (
    bump_generation,
    can_refresh,
    fetch_and_analyse_cached,
    format_freshness,
    get_generation,
)
from src.models.schemas import CityAirQuality


class TestGenerationStore:
    def test_default_generation_is_zero_and_bumps_per_key(self):
        generations: dict[tuple[str, str], int] = {}
        lock = threading.Lock()
        london = ("London", "Last 48 hours")
        bristol = ("Bristol", "Last 48 hours")

        assert get_generation(generations, lock, london) == 0
        assert get_generation(generations, lock, bristol) == 0

        new_gen, bumped = bump_generation(generations, lock, london)
        assert bumped is True
        assert new_gen == 1
        assert get_generation(generations, lock, london) == 1
        assert get_generation(generations, lock, bristol) == 0

        new_gen_2, bumped_2 = bump_generation(generations, lock, london)
        assert bumped_2 is True
        assert new_gen_2 == 2
        assert get_generation(generations, lock, london) == 2

    def test_refresh_ignored_when_entry_younger_than_60_seconds(self):
        generations: dict[tuple[str, str], int] = {("London", "Last 48 hours"): 3}
        lock = threading.Lock()
        now = datetime(2024, 6, 1, 14, 5, 30, tzinfo=timezone.utc)
        fetched_at = now - timedelta(seconds=59)

        assert can_refresh(fetched_at, now=now) is False
        gen, bumped = bump_generation(
            generations,
            lock,
            ("London", "Last 48 hours"),
            fetched_at=fetched_at,
            now=now,
        )
        assert bumped is False
        assert gen == 3
        assert generations[("London", "Last 48 hours")] == 3

    def test_refresh_allowed_at_or_after_60_seconds(self):
        generations: dict[tuple[str, str], int] = {("London", "Last 48 hours"): 3}
        lock = threading.Lock()
        now = datetime(2024, 6, 1, 14, 6, 0, tzinfo=timezone.utc)
        fetched_at = now - timedelta(seconds=60)

        assert can_refresh(fetched_at, now=now) is True
        gen, bumped = bump_generation(
            generations,
            lock,
            ("London", "Last 48 hours"),
            fetched_at=fetched_at,
            now=now,
        )
        assert bumped is True
        assert gen == 4
        assert generations[("London", "Last 48 hours")] == 4


class TestFormatFreshness:
    def test_minutes_ago_formatting(self):
        fetched_at = datetime(2024, 6, 1, 14, 5, 0, tzinfo=timezone.utc)
        now = datetime(2024, 6, 1, 14, 8, 12, tzinfo=timezone.utc)
        text = format_freshness(fetched_at, now=now, ttl_seconds=900)
        assert text == (
            "Last updated 3 min ago (14:05 UTC). "
            "Data is shared and refreshed at most every 15 minutes."
        )

    def test_just_now_formatting(self):
        fetched_at = datetime(2024, 6, 1, 14, 5, 0, tzinfo=timezone.utc)
        now = datetime(2024, 6, 1, 14, 5, 25, tzinfo=timezone.utc)
        text = format_freshness(fetched_at, now=now, ttl_seconds=900)
        assert text == (
            "Last updated just now (14:05 UTC). "
            "Data is shared and refreshed at most every 15 minutes."
        )

    def test_hours_ago_and_non_utc_timezone(self):
        bst = timezone(timedelta(hours=1))
        fetched_at = datetime(2024, 6, 1, 15, 5, 0, tzinfo=bst)  # 14:05 UTC
        now = datetime(2024, 6, 1, 16, 10, 0, tzinfo=timezone.utc)
        text = format_freshness(fetched_at, now=now, ttl_seconds=1800)
        assert text == (
            "Last updated 2 hr ago (14:05 UTC). "
            "Data is shared and refreshed at most every 30 minutes."
        )


class TestFetchAndAnalyseCached:
    def test_raises_on_chain_error_so_errors_are_not_cached(self):
        with patch(
            "src.cache.analysis_chain.ainvoke",
            new_callable=AsyncMock,
            return_value={"error": "OpenAQ rate limit exceeded", "measurements": None},
        ):
            with pytest.raises(RuntimeError, match="OpenAQ rate limit exceeded"):
                fetch_and_analyse_cached.__wrapped__("London", "Last 48 hours", 0)

    def test_returns_data_and_analysis_on_success(self):
        city_data = CityAirQuality(city="London")
        with patch(
            "src.cache.analysis_chain.ainvoke",
            new_callable=AsyncMock,
            return_value={"error": "", "measurements": city_data, "analysis": "Air is clean."},
        ):
            result = fetch_and_analyse_cached.__wrapped__("London", "Last 48 hours", 0)

        assert result == {"data": city_data, "analysis": "Air is clean."}
