"""WHO 2021 air quality guidelines, period-mean aggregation, and exceedance checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from src.data.units import CANONICAL_UNITS
from src.models.schemas import Measurement, Pollutant

_MIN_HOURS_FOR_24H: int = 18  # 75% coverage of a 24-hour UTC day
_O3_WINDOW_HOURS: int = 8
_MIN_HOURS_FOR_8H: int = 6  # 75% coverage of an 8-hour window
_DAILY_PERIOD_THRESHOLD: timedelta = timedelta(hours=23)


@dataclass(frozen=True)
class Guideline:
    """WHO 2021 short-term guideline value, canonical unit, and averaging period."""

    value: float
    unit: str
    averaging: Literal["24h", "8h"]


@dataclass(frozen=True)
class PeriodMean:
    """An evaluated guideline-period mean for one station and UTC calendar day."""

    station: str
    day: date
    value: float
    approximate: bool = False
    rolling: bool = False


@dataclass(frozen=True)
class ExceedanceSummary:
    """Summary of station-day period means evaluated against a WHO guideline."""

    evaluated: int
    above: int
    max_mean: PeriodMean | None
    approximate: bool
    rolling: bool = False


# Single source of truth for WHO 2021 short-term air quality guidelines.
WHO_GUIDELINES: dict[Pollutant, Guideline] = {
    Pollutant.PM25: Guideline(
        value=15.0, unit=CANONICAL_UNITS[Pollutant.PM25], averaging="24h"
    ),
    Pollutant.PM10: Guideline(
        value=45.0, unit=CANONICAL_UNITS[Pollutant.PM10], averaging="24h"
    ),
    Pollutant.NO2: Guideline(
        value=25.0, unit=CANONICAL_UNITS[Pollutant.NO2], averaging="24h"
    ),
    Pollutant.O3: Guideline(
        value=100.0, unit=CANONICAL_UNITS[Pollutant.O3], averaging="8h"
    ),
    Pollutant.SO2: Guideline(
        value=40.0, unit=CANONICAL_UNITS[Pollutant.SO2], averaging="24h"
    ),
    Pollutant.CO: Guideline(
        value=4.0, unit=CANONICAL_UNITS[Pollutant.CO], averaging="24h"
    ),
}


def _to_utc(dt: datetime) -> datetime:
    """Normalise a datetime to UTC (naive datetimes are treated as UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _station_label(m: Measurement) -> str:
    """Return a consistent station identifier for a measurement."""
    return m.location_name or f"Station {m.location_id}"


def _is_daily_measurement(m: Measurement) -> bool:
    """Return True if the measurement period is at least 23 hours."""
    return (_to_utc(m.datetime_to) - _to_utc(m.datetime_from)) >= _DAILY_PERIOD_THRESHOLD


def _hourly_buckets(measurements: list[Measurement]) -> dict[datetime, float]:
    """Collapse hourly measurements for one station into hour-start UTC means."""
    by_hour: dict[datetime, list[float]] = {}
    for m in measurements:
        hour_ts = _to_utc(m.datetime_from).replace(minute=0, second=0, microsecond=0)
        by_hour.setdefault(hour_ts, []).append(m.value)
    return {ts: sum(vals) / len(vals) for ts, vals in by_hour.items()}


def _daily_24h_means(station: str, measurements: list[Measurement]) -> list[PeriodMean]:
    """Compute UTC calendar-day means for a 24h-averaging pollutant at one station."""
    daily_ms = [m for m in measurements if _is_daily_measurement(m)]
    hourly_ms = [m for m in measurements if not _is_daily_measurement(m)]

    results: dict[date, PeriodMean] = {}

    if daily_ms:
        by_day: dict[date, list[float]] = {}
        for m in daily_ms:
            by_day.setdefault(_to_utc(m.datetime_from).date(), []).append(m.value)
        for day, vals in by_day.items():
            results[day] = PeriodMean(
                station=station,
                day=day,
                value=sum(vals) / len(vals),
                approximate=False,
            )

    if hourly_ms:
        hourly = _hourly_buckets(hourly_ms)
        by_day_hourly: dict[date, list[float]] = {}
        for ts, val in hourly.items():
            by_day_hourly.setdefault(ts.date(), []).append(val)
        for day, vals in by_day_hourly.items():
            if day not in results and len(vals) >= _MIN_HOURS_FOR_24H:
                results[day] = PeriodMean(
                    station=station,
                    day=day,
                    value=sum(vals) / len(vals),
                    approximate=False,
                )

        if not results:
            latest_hour = max(hourly)
            window_start = latest_hour - timedelta(hours=23)
            window_vals = [val for ts, val in hourly.items() if ts >= window_start]
            if len(window_vals) >= _MIN_HOURS_FOR_24H:
                end_day = latest_hour.date()
                results[end_day] = PeriodMean(
                    station=station,
                    day=end_day,
                    value=sum(window_vals) / len(window_vals),
                    approximate=False,
                    rolling=True,
                )

    return [results[d] for d in sorted(results)]


def _o3_8h_daily_max_means(station: str, measurements: list[Measurement]) -> list[PeriodMean]:
    """Compute daily maximum rolling 8-hour means for O3 at one station."""
    daily_ms = [m for m in measurements if _is_daily_measurement(m)]
    hourly_ms = [m for m in measurements if not _is_daily_measurement(m)]

    results: dict[date, PeriodMean] = {}

    if hourly_ms:
        hourly = _hourly_buckets(hourly_ms)
        min_hour = min(hourly)
        max_hour = max(hourly)
        daily_max: dict[date, float] = {}

        t = min_hour
        step = timedelta(hours=1)
        while t <= max_hour:
            window_ts = [
                ts
                for offset in range(_O3_WINDOW_HOURS)
                if (ts := t - timedelta(hours=offset)) in hourly
            ]
            if len(window_ts) >= _MIN_HOURS_FOR_8H and any(
                ts.date() == t.date() for ts in window_ts
            ):
                window_mean = sum(hourly[ts] for ts in window_ts) / len(window_ts)
                day = t.date()
                if day not in daily_max or window_mean > daily_max[day]:
                    daily_max[day] = window_mean
            t += step

        for day, val in daily_max.items():
            results[day] = PeriodMean(
                station=station,
                day=day,
                value=val,
                approximate=False,
            )

    if daily_ms:
        by_day: dict[date, list[float]] = {}
        for m in daily_ms:
            by_day.setdefault(_to_utc(m.datetime_from).date(), []).append(m.value)
        for day, vals in by_day.items():
            if day not in results:
                results[day] = PeriodMean(
                    station=station,
                    day=day,
                    value=sum(vals) / len(vals),
                    approximate=True,
                )

    return [results[d] for d in sorted(results)]


def period_means(
    measurements: list[Measurement],
    pollutant: Pollutant,
) -> list[PeriodMean]:
    """Compute guideline-aligned period means per station and UTC day."""
    filtered = [m for m in measurements if m.parameter == pollutant]
    if not filtered:
        return []

    by_station: dict[str, list[Measurement]] = {}
    for m in filtered:
        by_station.setdefault(_station_label(m), []).append(m)

    guideline = WHO_GUIDELINES.get(pollutant)
    use_8h = guideline is not None and guideline.averaging == "8h"

    means: list[PeriodMean] = []
    for station in sorted(by_station):
        station_ms = by_station[station]
        if use_8h:
            means.extend(_o3_8h_daily_max_means(station, station_ms))
        else:
            means.extend(_daily_24h_means(station, station_ms))

    return means


def exceedance_summary(
    means: list[PeriodMean],
    guideline: Guideline,
) -> ExceedanceSummary:
    """Summarise how many station-day period means exceed a WHO guideline."""
    if not means:
        return ExceedanceSummary(
            evaluated=0,
            above=0,
            max_mean=None,
            approximate=False,
            rolling=False,
        )

    ordered = sorted(means, key=lambda pm: (pm.day, pm.station))
    above = sum(1 for pm in ordered if pm.value > guideline.value)
    max_mean = max(ordered, key=lambda pm: pm.value)
    approximate = any(pm.approximate for pm in ordered)
    rolling = any(pm.rolling for pm in ordered)
    return ExceedanceSummary(
        evaluated=len(ordered),
        above=above,
        max_mean=max_mean,
        approximate=approximate,
        rolling=rolling,
    )
