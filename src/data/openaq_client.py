"""Async client for the OpenAQ v3 API."""

from __future__ import annotations

import asyncio
import logging
import math
import random
from datetime import datetime, timedelta, timezone

import httpx

from src.config import (
    MEASUREMENT_WINDOW_HOURS,
    OPENAQ_API_KEY,
    OPENAQ_BASE_URL,
    OPENAQ_MAX_CONCURRENT,
    OPENAQ_MAX_RETRIES,
    OPENAQ_MEASUREMENTS_LIMIT,
    OPENAQ_RETRY_MAX_WAIT_S,
    OPENAQ_SEARCH_RADIUS_M,
    POLLUTANT_PARAMS,
)
from src.data.cities import CityCoordinates, get_city
from src.data.units import normalise
from src.models.schemas import (
    CityAirQuality,
    Measurement,
    Pollutant,
    StationData,
)

_VALID_GRANULARITIES: frozenset[str] = frozenset({"hours", "days"})
_LOCATIONS_PAGE_LIMIT: int = 1000
_LOCATIONS_MAX_PAGES: int = 5

logger = logging.getLogger(__name__)


def _headers() -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if OPENAQ_API_KEY:
        headers["X-API-Key"] = OPENAQ_API_KEY
    return headers


def _retry_wait_seconds(attempt: int, response: httpx.Response | None = None) -> float:
    """Compute wait time before retry: numeric Retry-After or capped exponential backoff."""
    if response is not None:
        raw_retry_after = response.headers.get("Retry-After")
        if raw_retry_after is not None:
            try:
                seconds = float(raw_retry_after.strip())
            except ValueError:
                seconds = -1.0
            if math.isfinite(seconds) and seconds >= 0:
                return min(seconds, float(OPENAQ_RETRY_MAX_WAIT_S))
    wait = float(2**attempt) + random.uniform(0.0, 0.25)
    return min(wait, float(OPENAQ_RETRY_MAX_WAIT_S))


async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    params: dict,
    semaphore: asyncio.Semaphore | None = None,
) -> httpx.Response:
    """Perform an HTTP GET with retry and backoff on 429, 5xx, timeout, and transport errors.

    If a semaphore is provided, it is only held during the HTTP request itself and
    released while sleeping between retry attempts.
    """
    for attempt in range(OPENAQ_MAX_RETRIES + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    resp = await client.get(url, params=params)
            else:
                resp = await client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt >= OPENAQ_MAX_RETRIES:
                raise
            wait_s = _retry_wait_seconds(attempt)
            logger.warning(
                "OpenAQ request error (%s) for %s; retrying in %.2fs (attempt %d/%d)",
                exc,
                url,
                wait_s,
                attempt + 1,
                OPENAQ_MAX_RETRIES,
            )
            await asyncio.sleep(wait_s)
            continue

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt < OPENAQ_MAX_RETRIES:
                wait_s = _retry_wait_seconds(attempt, resp)
                logger.warning(
                    "OpenAQ HTTP %d for %s; retrying in %.2fs (attempt %d/%d)",
                    resp.status_code,
                    url,
                    wait_s,
                    attempt + 1,
                    OPENAQ_MAX_RETRIES,
                )
                await asyncio.sleep(wait_s)
                continue
            resp.raise_for_status()

        resp.raise_for_status()
        return resp

    raise RuntimeError(f"OpenAQ request failed after {OPENAQ_MAX_RETRIES} retries: {url}")


async def _fetch_locations(
    client: httpx.AsyncClient,
    city: CityCoordinates,
) -> list[dict]:
    """Find monitoring locations near a city's coordinates with pagination and de-duplication."""
    locations: list[dict] = []
    seen_ids: set[int] = set()
    url = f"{OPENAQ_BASE_URL}/locations"

    for page in range(1, _LOCATIONS_MAX_PAGES + 1):
        params = {
            "coordinates": f"{city.latitude},{city.longitude}",
            "radius": OPENAQ_SEARCH_RADIUS_M,
            "limit": _LOCATIONS_PAGE_LIMIT,
            "page": page,
        }
        try:
            resp = await _get_with_retry(client, url, params)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise RuntimeError(
                    "OpenAQ rate limit exceeded. Please wait a minute and try again."
                ) from exc
            raise

        page_results = resp.json().get("results", [])
        for loc in page_results:
            loc_id = loc.get("id")
            if loc_id is not None:
                if loc_id in seen_ids:
                    continue
                seen_ids.add(loc_id)
            locations.append(loc)

        if len(page_results) < _LOCATIONS_PAGE_LIMIT:
            break

    return locations


def _extract_sensors(location: dict) -> list[dict]:
    """Return sensors from a location that measure tracked pollutants."""
    sensors = []
    for sensor in location.get("sensors", []):
        param = sensor.get("parameter", {})
        if param.get("name") in POLLUTANT_PARAMS:
            sensors.append(sensor)
    return sensors


async def _fetch_sensor_series(
    client: httpx.AsyncClient,
    sensor_id: int,
    date_from: datetime,
    date_to: datetime,
    granularity: str,
    semaphore: asyncio.Semaphore,
) -> list[dict]:
    """Fetch aggregated measurements for a single sensor.

    granularity must be 'hours' or 'days' — picks /sensors/{id}/hours or /days.
    semaphore caps simultaneous in-flight requests to protect rate limits.
    """
    params = {
        "datetime_from": date_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datetime_to": date_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": OPENAQ_MEASUREMENTS_LIMIT,
    }
    url = f"{OPENAQ_BASE_URL}/sensors/{sensor_id}/{granularity}"
    resp = await _get_with_retry(client, url, params, semaphore=semaphore)
    data = resp.json()
    return data.get("results", [])


def _parse_measurement(
    raw: dict,
    sensor: dict,
    location_id: int,
    location_name: str,
    warned_sensors: set[int] | None = None,
) -> Measurement | None:
    """Parse a single measurement result into a normalised Measurement model."""
    param = sensor.get("parameter", {})
    param_name = param.get("name")
    if param_name not in Pollutant.__members__.values():
        try:
            pollutant = Pollutant(param_name)
        except ValueError:
            return None
    else:
        pollutant = Pollutant(param_name)

    period = raw.get("period", {})
    dt_from = period.get("datetimeFrom", {}).get("utc")
    dt_to = period.get("datetimeTo", {}).get("utc")
    if not dt_from or not dt_to:
        return None

    raw_value = raw.get("value")
    if raw_value is None or raw_value < 0:
        return None

    raw_unit = param.get("units", "")
    normalised = normalise(raw_value, raw_unit, pollutant)
    if normalised is None:
        sensor_id = sensor.get("id")
        if warned_sensors is None or sensor_id not in warned_sensors:
            logger.warning(
                "Dropping measurements for sensor %s (%s): unsupported unit %r",
                sensor_id,
                pollutant.value,
                raw_unit,
            )
            if warned_sensors is not None and sensor_id is not None:
                warned_sensors.add(sensor_id)
        return None
    norm_value, norm_unit = normalised

    return Measurement(
        value=norm_value,
        parameter=pollutant,
        unit=norm_unit,
        datetime_from=datetime.fromisoformat(dt_from.replace("Z", "+00:00")),
        datetime_to=datetime.fromisoformat(dt_to.replace("Z", "+00:00")),
        location_id=location_id,
        sensor_id=sensor["id"],
        location_name=location_name,
    )


async def fetch_city_data(
    city_name: str,
    hours: int = MEASUREMENT_WINDOW_HOURS,
    granularity: str = "hours",
) -> CityAirQuality:
    """Fetch air quality data for a UK city over the requested window.

    Args:
        city_name: One of the supported UK city names (e.g. "London").
        hours: How far back to look. Default 48 h.
        granularity: 'hours' or 'days' — chooses the OpenAQ aggregation endpoint.
            Use 'days' for windows >72 h to keep payloads manageable.

    Returns:
        CityAirQuality with validated station and measurement data.
    """
    if granularity not in _VALID_GRANULARITIES:
        raise ValueError(
            f"granularity must be one of {sorted(_VALID_GRANULARITIES)}, got {granularity!r}"
        )

    city = get_city(city_name)
    now = datetime.now(timezone.utc)
    date_from = now - timedelta(hours=hours)

    stations: list[StationData] = []
    semaphore = asyncio.Semaphore(OPENAQ_MAX_CONCURRENT)

    async with httpx.AsyncClient(headers=_headers(), timeout=30.0) as client:
        locations = await _fetch_locations(client, city)

        # Build a flat list of (loc, sensor) pairs so we can fan out across all sensors at once
        loc_sensor_pairs: list[tuple[dict, dict]] = []
        for loc in locations:
            for sensor in _extract_sensors(loc):
                loc_sensor_pairs.append((loc, sensor))

        if not loc_sensor_pairs:
            return CityAirQuality(
                city=city_name,
                stations=[],
                total_sensors=0,
                skipped_sensors=0,
            )

        total_sensors = len(loc_sensor_pairs)
        skipped_sensors = 0

        results = await asyncio.gather(
            *[
                _fetch_sensor_series(client, sensor["id"], date_from, now, granularity, semaphore)
                for _, sensor in loc_sensor_pairs
            ],
            return_exceptions=True,
        )

        # Group measurements by location
        by_loc: dict[int, list[Measurement]] = {}
        loc_meta: dict[int, dict] = {}
        warned_sensors: set[int] = set()
        for (loc, sensor), raw_or_exc in zip(loc_sensor_pairs, results):
            loc_id: int = loc["id"]
            if isinstance(raw_or_exc, Exception):
                skipped_sensors += 1
                logger.warning("Failed to fetch sensor %s: %s", sensor["id"], raw_or_exc)
                continue
            loc_meta.setdefault(loc_id, loc)
            for raw in raw_or_exc:
                m = _parse_measurement(
                    raw,
                    sensor,
                    loc_id,
                    loc.get("name", ""),
                    warned_sensors=warned_sensors,
                )
                if m is not None:
                    by_loc.setdefault(loc_id, []).append(m)

        for loc_id, measurements in by_loc.items():
            if not measurements:
                continue
            loc = loc_meta[loc_id]
            coords = loc.get("coordinates", {})
            stations.append(
                StationData(
                    location_id=loc_id,
                    name=loc.get("name", ""),
                    latitude=coords.get("latitude", 0.0),
                    longitude=coords.get("longitude", 0.0),
                    measurements=measurements,
                )
            )

    return CityAirQuality(
        city=city_name,
        stations=stations,
        total_sensors=total_sensors,
        skipped_sensors=skipped_sensors,
    )
