"""Tests for OpenAQ client — mock API responses."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src.config import OPENAQ_MAX_RETRIES, OPENAQ_RETRY_MAX_WAIT_S
from src.data.cities import get_city
from src.data.openaq_client import (
    _extract_sensors,
    _fetch_locations,
    _get_with_retry,
    _parse_measurement,
    fetch_city_data,
)
from src.models.schemas import Pollutant


# --- Helpers ---


def _make_location(
    loc_id: int = 1,
    name: str = "Test Station",
    lat: float = 51.5,
    lon: float = -0.1,
    sensors: list[dict] | None = None,
) -> dict:
    if sensors is None:
        sensors = [
            {
                "id": 100,
                "name": "pm25 µg/m³",
                "parameter": {"id": 2, "name": "pm25", "units": "µg/m³", "displayName": "PM2.5"},
            }
        ]
    return {
        "id": loc_id,
        "name": name,
        "coordinates": {"latitude": lat, "longitude": lon},
        "sensors": sensors,
    }


def _make_hourly_result(value: float = 12.5) -> dict:
    return {
        "value": value,
        "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
        "period": {
            "label": "hour",
            "interval": "01:00:00",
            "datetimeFrom": {"utc": "2024-06-01T10:00:00Z", "local": "2024-06-01T11:00:00+01:00"},
            "datetimeTo": {"utc": "2024-06-01T11:00:00Z", "local": "2024-06-01T12:00:00+01:00"},
        },
        "coordinates": None,
        "summary": None,
        "coverage": {
            "expectedCount": 1,
            "observedCount": 1,
            "percentComplete": 100.0,
        },
    }


# --- _extract_sensors ---


class TestExtractSensors:
    def test_filters_tracked_pollutants(self):
        location = _make_location(sensors=[
            {"id": 1, "parameter": {"name": "pm25"}},
            {"id": 2, "parameter": {"name": "wind_speed"}},
            {"id": 3, "parameter": {"name": "no2"}},
        ])
        result = _extract_sensors(location)
        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[1]["id"] == 3

    def test_empty_sensors(self):
        location = _make_location(sensors=[])
        assert _extract_sensors(location) == []


# --- _parse_measurement ---


class TestParseMeasurement:
    def test_valid_parse(self):
        raw = _make_hourly_result(value=15.0)
        sensor = {"id": 100, "parameter": {"name": "pm25", "units": "µg/m³"}}
        m = _parse_measurement(raw, sensor, location_id=1, location_name="Station A")
        assert m is not None
        assert m.value == 15.0
        assert m.parameter == Pollutant.PM25
        assert m.sensor_id == 100

    def test_missing_datetime_returns_none(self):
        raw = {"value": 10.0, "period": {}}
        sensor = {"id": 1, "parameter": {"name": "pm25", "units": "µg/m³"}}
        assert _parse_measurement(raw, sensor, 1, "X") is None

    def test_unknown_parameter_returns_none(self):
        raw = _make_hourly_result()
        sensor = {"id": 1, "parameter": {"name": "wind_speed", "units": "m/s"}}
        assert _parse_measurement(raw, sensor, 1, "X") is None

    def test_converts_gas_ppm_to_canonical_unit(self):
        raw = _make_hourly_result(value=0.05)
        sensor = {"id": 201, "parameter": {"name": "no2", "units": "ppm"}}
        m = _parse_measurement(raw, sensor, location_id=1, location_name="Station A")
        assert m is not None
        assert m.parameter == Pollutant.NO2
        assert m.unit == "µg/m³"
        assert m.value == pytest.approx(0.05 * 1000.0 * 46.0055 / 24.45)

    def test_converts_co_ppm_to_mg_m3(self):
        raw = _make_hourly_result(value=2.0)
        sensor = {"id": 202, "parameter": {"name": "co", "units": "ppm"}}
        m = _parse_measurement(raw, sensor, location_id=1, location_name="Station A")
        assert m is not None
        assert m.parameter == Pollutant.CO
        assert m.unit == "mg/m³"
        assert m.value == pytest.approx(2.0 * 28.010 / 24.45)

    def test_unknown_unit_dropped(self):
        raw = _make_hourly_result(value=10.0)
        sensor = {"id": 203, "parameter": {"name": "pm25", "units": "ppm"}}
        assert _parse_measurement(raw, sensor, 1, "Station A") is None

    def test_negative_value_dropped(self):
        raw = _make_hourly_result(value=-999.0)
        sensor = {"id": 204, "parameter": {"name": "pm25", "units": "µg/m³"}}
        assert _parse_measurement(raw, sensor, 1, "Station A") is None


# --- fetch_city_data (integration with mocks) ---


class TestFetchCityData:
    async def test_returns_city_air_quality(self):
        location = _make_location()
        hourly = [_make_hourly_result(12.5), _make_hourly_result(15.0)]

        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        mock_responses = [
            httpx.Response(200, json={"results": [location]}, request=dummy_request),
            httpx.Response(200, json={"results": hourly}, request=dummy_request),
        ]

        async def mock_get(url, **kwargs):
            return mock_responses.pop(0)

        with patch("src.data.openaq_client.httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = mock_get
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await fetch_city_data("London")

        assert result.city == "London"
        assert len(result.stations) == 1
        assert len(result.stations[0].measurements) == 2

    async def test_no_locations_returns_empty(self):
        with patch("src.data.openaq_client.httpx.AsyncClient") as MockClient:
            instance = AsyncMock()

            dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")

            async def mock_get(url, **kwargs):
                return httpx.Response(200, json={"results": []}, request=dummy_request)

            instance.get = mock_get
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await fetch_city_data("London")

        assert result.city == "London"
        assert result.stations == []

    async def test_invalid_city_raises(self):
        with pytest.raises(KeyError):
            await fetch_city_data("NotACity")

    async def test_unknown_unit_logs_once_per_sensor(self, caplog):
        location = _make_location(
            sensors=[
                {
                    "id": 555,
                    "name": "pm25 bad_unit",
                    "parameter": {"id": 2, "name": "pm25", "units": "bogus"},
                }
            ]
        )
        hourly = [_make_hourly_result(10.0), _make_hourly_result(12.0), _make_hourly_result(14.0)]

        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        mock_responses = [
            httpx.Response(200, json={"results": [location]}, request=dummy_request),
            httpx.Response(200, json={"results": hourly}, request=dummy_request),
        ]

        async def mock_get(url, **kwargs):
            return mock_responses.pop(0)

        with (
            patch("src.data.openaq_client.httpx.AsyncClient") as MockClient,
            caplog.at_level(logging.WARNING, logger="src.data.openaq_client"),
        ):
            instance = AsyncMock()
            instance.get = mock_get
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await fetch_city_data("London")

        assert result.stations == []
        unit_warnings = [r for r in caplog.records if "unsupported unit" in r.message]
        assert len(unit_warnings) == 1

    async def test_sensor_failing_all_retries_counted_as_skipped(self):
        location = _make_location(
            sensors=[
                {
                    "id": 100,
                    "name": "pm25 µg/m³",
                    "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
                },
                {
                    "id": 101,
                    "name": "no2 µg/m³",
                    "parameter": {"id": 5, "name": "no2", "units": "µg/m³"},
                },
            ]
        )
        hourly = [_make_hourly_result(12.5)]
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")

        async def mock_get(url, **kwargs):
            if url.endswith("/locations"):
                return httpx.Response(200, json={"results": [location]}, request=dummy_request)
            if "/sensors/100/" in url:
                return httpx.Response(429, request=dummy_request)
            return httpx.Response(200, json={"results": hourly}, request=dummy_request)

        with (
            patch("src.data.openaq_client.httpx.AsyncClient") as MockClient,
            patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock),
        ):
            instance = AsyncMock()
            instance.get = mock_get
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await fetch_city_data("London")

        assert result.total_sensors == 2
        assert result.skipped_sensors == 1
        assert result.is_partial is True
        assert len(result.stations) == 1
        assert len(result.stations[0].measurements) == 1
        assert result.stations[0].measurements[0].sensor_id == 101


# --- _get_with_retry ---


class TestGetWithRetry:
    async def test_429_then_200_honours_retry_after(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        responses = [
            httpx.Response(429, headers={"Retry-After": "3"}, request=dummy_request),
            httpx.Response(200, json={"results": []}, request=dummy_request),
        ]
        client = AsyncMock()
        client.get = AsyncMock(side_effect=responses)

        with patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await _get_with_retry(client, "https://api.openaq.org/v3/test", {})

        assert resp.status_code == 200
        assert client.get.call_count == 2
        mock_sleep.assert_awaited_once_with(3.0)

    async def test_retry_after_is_capped(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        responses = [
            httpx.Response(429, headers={"Retry-After": "120"}, request=dummy_request),
            httpx.Response(200, json={"results": []}, request=dummy_request),
        ]
        client = AsyncMock()
        client.get = AsyncMock(side_effect=responses)

        with patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await _get_with_retry(client, "https://api.openaq.org/v3/test", {})

        assert resp.status_code == 200
        mock_sleep.assert_awaited_once_with(float(OPENAQ_RETRY_MAX_WAIT_S))

    async def test_5xx_retried_with_backoff(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        responses = [
            httpx.Response(503, request=dummy_request),
            httpx.Response(500, request=dummy_request),
            httpx.Response(200, json={"results": []}, request=dummy_request),
        ]
        client = AsyncMock()
        client.get = AsyncMock(side_effect=responses)

        with patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await _get_with_retry(client, "https://api.openaq.org/v3/test", {})

        assert resp.status_code == 200
        assert client.get.call_count == 3
        assert mock_sleep.await_count == 2
        first_wait = mock_sleep.await_args_list[0].args[0]
        second_wait = mock_sleep.await_args_list[1].args[0]
        assert 1.0 <= first_wait <= 1.25
        assert 2.0 <= second_wait <= 2.25

    async def test_timeout_and_transport_error_retried(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        client = AsyncMock()
        client.get = AsyncMock(
            side_effect=[
                httpx.ReadTimeout("timed out", request=dummy_request),
                httpx.ConnectError("connection reset", request=dummy_request),
                httpx.Response(200, json={"results": []}, request=dummy_request),
            ]
        )

        with patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resp = await _get_with_retry(client, "https://api.openaq.org/v3/test", {})

        assert resp.status_code == 200
        assert client.get.call_count == 3
        assert mock_sleep.await_count == 2

    async def test_404_not_retried(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        client = AsyncMock()
        client.get = AsyncMock(return_value=httpx.Response(404, request=dummy_request))

        with (
            patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            pytest.raises(httpx.HTTPStatusError) as exc_info,
        ):
            await _get_with_retry(client, "https://api.openaq.org/v3/test", {})

        assert exc_info.value.response.status_code == 404
        assert client.get.call_count == 1
        mock_sleep.assert_not_awaited()

    async def test_semaphore_released_while_sleeping(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/test")
        semaphore = asyncio.Semaphore(1)
        locked_during_sleep: list[bool] = []

        async def record_sleep(_seconds: float) -> None:
            locked_during_sleep.append(semaphore.locked())

        client = AsyncMock()
        client.get = AsyncMock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "1"}, request=dummy_request),
                httpx.Response(200, json={"results": []}, request=dummy_request),
            ]
        )

        with patch("src.data.openaq_client.asyncio.sleep", side_effect=record_sleep):
            resp = await _get_with_retry(
                client,
                "https://api.openaq.org/v3/test",
                {},
                semaphore=semaphore,
            )

        assert resp.status_code == 200
        assert locked_during_sleep == [False]
        assert not semaphore.locked()

    async def test_locations_final_429_raises_runtime_error(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/locations")
        client = AsyncMock()
        client.get = AsyncMock(return_value=httpx.Response(429, request=dummy_request))

        with (
            patch("src.data.openaq_client.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            pytest.raises(RuntimeError, match="OpenAQ rate limit exceeded"),
        ):
            await _fetch_locations(client, get_city("London"))

        assert client.get.call_count == OPENAQ_MAX_RETRIES + 1
        assert mock_sleep.await_count == OPENAQ_MAX_RETRIES


# --- _fetch_locations pagination ---


class TestFetchLocationsPagination:
    async def test_pagination_across_two_pages_and_deduplication(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/locations")
        page_1 = [_make_location(loc_id=i, name=f"Station {i}") for i in range(1, 1001)]
        # Duplicate loc_id=1000 plus one new location 1001
        page_2 = [
            _make_location(loc_id=1000, name="Station 1000"),
            _make_location(loc_id=1001, name="Station 1001"),
        ]
        seen_params: list[dict] = []

        async def mock_get(url, *, params=None, **kwargs):
            seen_params.append(dict(params or {}))
            if params["page"] == 1:
                return httpx.Response(200, json={"results": page_1}, request=dummy_request)
            return httpx.Response(200, json={"results": page_2}, request=dummy_request)

        client = AsyncMock()
        client.get = mock_get

        locations = await _fetch_locations(client, get_city("London"))

        assert len(seen_params) == 2
        assert seen_params[0]["limit"] == 1000
        assert seen_params[0]["page"] == 1
        assert seen_params[1]["limit"] == 1000
        assert seen_params[1]["page"] == 2
        assert len(locations) == 1001
        assert len({loc["id"] for loc in locations}) == 1001

    async def test_pagination_hard_capped_at_five_pages(self):
        dummy_request = httpx.Request("GET", "https://api.openaq.org/v3/locations")
        requested_pages: list[int] = []

        async def mock_get(url, *, params=None, **kwargs):
            page = params["page"]
            requested_pages.append(page)
            start = (page - 1) * 1000 + 1
            results = [_make_location(loc_id=i, name=f"S{i}") for i in range(start, start + 1000)]
            return httpx.Response(200, json={"results": results}, request=dummy_request)

        client = AsyncMock()
        client.get = mock_get

        locations = await _fetch_locations(client, get_city("London"))

        assert requested_pages == [1, 2, 3, 4, 5]
        assert len(locations) == 5000
