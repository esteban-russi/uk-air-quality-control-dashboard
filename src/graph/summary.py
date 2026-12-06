"""Pure helper functions for summarising air quality measurements for the LLM."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from src.data.who import WHO_GUIDELINES, Guideline, exceedance_summary, period_means
from src.models.schemas import Measurement, Pollutant

MAX_SERIES_POINTS: int = 48


def _to_utc(dt: datetime) -> datetime:
    """Normalise a datetime to UTC (naive datetimes are treated as UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc(dt: datetime) -> str:
    """Format a datetime in UTC as 'YYYY-MM-DD HH:MM'."""
    return _to_utc(dt).strftime("%Y-%m-%d %H:%M")


def _fmt_num(value: float) -> str:
    """Format a float rounded to 1 decimal place, avoiding '-0.0'."""
    return f"{round(value, 1) + 0.0:.1f}"


def _station_label(m: Measurement) -> str:
    """Return a human-readable station label for a measurement."""
    return m.location_name or f"Station {m.location_id}"


def _format_step(step: timedelta) -> str:
    """Format a bucket step size concisely (e.g. '1h', '2h', '1d')."""
    total_seconds = int(step.total_seconds())
    if total_seconds > 0 and total_seconds % 86400 == 0:
        return f"{total_seconds // 86400}d"
    if total_seconds > 0 and total_seconds % 3600 == 0:
        return f"{total_seconds // 3600}h"
    minutes = max(1, total_seconds // 60)
    return f"{minutes}m"


def _group_by_pollutant_unit(
    measurements: list[Measurement],
) -> dict[tuple[Pollutant, str], list[Measurement]]:
    """Group measurements by (pollutant, unit) so distinct units are never mixed."""
    groups: dict[tuple[Pollutant, str], list[Measurement]] = {}
    for m in measurements:
        groups.setdefault((m.parameter, m.unit), []).append(m)
    return groups


def _detect_bucket_step(measurements: list[Measurement]) -> timedelta:
    """Infer native bucket duration (hourly or daily) from measurement periods."""
    positive_spans = [
        span
        for m in measurements
        if (span := _to_utc(m.datetime_to) - _to_utc(m.datetime_from)) > timedelta(0)
    ]
    if positive_spans:
        positive_spans.sort()
        median_span = positive_spans[len(positive_spans) // 2]
        return timedelta(days=1) if median_span >= timedelta(hours=23) else timedelta(hours=1)

    unique_ts = sorted({_to_utc(m.datetime_from) for m in measurements})
    if len(unique_ts) >= 2:
        min_diff = min(b - a for a, b in zip(unique_ts, unique_ts[1:]))
        if min_diff >= timedelta(hours=23):
            return timedelta(days=1)
    return timedelta(hours=1)


def _build_bucketed_series(
    measurements: list[Measurement],
    step: timedelta,
) -> tuple[datetime, list[float | None]]:
    """Compute cross-station mean per native bucket keyed on datetime_from.

    Missing buckets between the earliest and latest timestamps are filled with None.
    """
    pairs = [(_to_utc(m.datetime_from), m.value) for m in measurements]
    start_ts = min(ts for ts, _ in pairs)
    step_seconds = step.total_seconds()

    bucket_values: dict[int, list[float]] = {}
    for ts, value in pairs:
        idx = round((ts - start_ts).total_seconds() / step_seconds)
        bucket_values.setdefault(idx, []).append(value)

    total_buckets = max(bucket_values) + 1
    series: list[float | None] = [
        (sum(bucket_values[i]) / len(bucket_values[i])) if i in bucket_values else None
        for i in range(total_buckets)
    ]
    return start_ts, series


def _downsample_series(
    values: list[float | None],
    step: timedelta,
    max_points: int = MAX_SERIES_POINTS,
) -> tuple[list[float | None], timedelta]:
    """Downsample a series to at most max_points by averaging consecutive buckets."""
    if len(values) <= max_points:
        return list(values), step

    factor = math.ceil(len(values) / max_points)
    downsampled: list[float | None] = []
    for start in range(0, len(values), factor):
        chunk = [v for v in values[start : start + factor] if v is not None]
        downsampled.append((sum(chunk) / len(chunk)) if chunk else None)

    return downsampled, step * factor


def _compute_latest(measurements: list[Measurement]) -> tuple[datetime, float]:
    """Return (most_recent_timestamp_utc, cross_station_mean_at_that_timestamp)."""
    latest_ts = max(_to_utc(m.datetime_from) for m in measurements)
    latest_values = [m.value for m in measurements if _to_utc(m.datetime_from) == latest_ts]
    return latest_ts, sum(latest_values) / len(latest_values)


def _compute_peak(measurements: list[Measurement]) -> tuple[datetime, float, str]:
    """Return (timestamp_utc, peak_value, station_name) for the single highest reading."""
    ordered = sorted(
        measurements,
        key=lambda m: (_to_utc(m.datetime_from), _station_label(m), m.location_id),
    )
    peak = max(ordered, key=lambda m: m.value)
    return _to_utc(peak.datetime_from), peak.value, _station_label(peak)


def _compute_station_extremes(
    measurements: list[Measurement],
) -> tuple[tuple[str, float], tuple[str, float], int]:
    """Return (highest_mean_station, lowest_mean_station, station_count)."""
    by_station: dict[str, list[float]] = {}
    for m in measurements:
        by_station.setdefault(_station_label(m), []).append(m.value)

    station_avgs = [
        (name, sum(vals) / len(vals)) for name, vals in by_station.items()
    ]
    station_avgs.sort(key=lambda item: (item[1], item[0]))
    lowest = station_avgs[0]
    highest = station_avgs[-1]
    return highest, lowest, len(station_avgs)


def _format_series_line(
    start_ts: datetime,
    step: timedelta,
    values: list[float | None],
) -> str:
    """Render a time series as a single compact line with '-' for missing buckets."""
    formatted = ["-" if v is None else _fmt_num(v) for v in values]
    return (
        f"    series (from {_format_utc(start_ts)} UTC, step {_format_step(step)}): "
        f"{', '.join(formatted)}"
    )


def _format_who_line(measurements: list[Measurement], pollutant: Pollutant, guideline: Guideline) -> str:
    """Render the WHO guideline period-mean compliance line for one pollutant."""
    exc = exceedance_summary(period_means(measurements, pollutant), guideline)
    prefix = f"    WHO {guideline.averaging} guideline: {guideline.value:g} {guideline.unit}"
    if exc.evaluated == 0 or exc.max_mean is None:
        return f"{prefix}; no complete days"

    suffix = ""
    if exc.approximate:
        suffix += " (approximate)"
    if exc.rolling:
        suffix += " (rolling 24-h)"
    return (
        f"{prefix}; station-days above: {exc.above}/{exc.evaluated}; "
        f"highest {guideline.averaging} mean: {_fmt_num(exc.max_mean.value)} "
        f"at {exc.max_mean.station} on {exc.max_mean.day.isoformat()}{suffix}"
    )


def summarise_measurements(
    measurements: list[Measurement],
    *,
    skipped_sensors: int = 0,
    total_sensors: int = 0,
) -> str:
    """Build a compact text summary of measurements for the LLM context."""
    prefix_lines: list[str] = []
    if skipped_sensors > 0:
        prefix_lines.append(f"Sensors skipped: {skipped_sensors} of {total_sensors}")

    if not measurements:
        if prefix_lines:
            return "\n".join([*prefix_lines, "No measurements available."])
        return "No measurements available."

    groups = _group_by_pollutant_unit(measurements)

    lines: list[str] = list(prefix_lines)
    for (pollutant, unit), ms in sorted(groups.items(), key=lambda x: (x[0][0].value, x[0][1])):
        ms_sorted = sorted(ms, key=lambda m: _to_utc(m.datetime_from))
        values = [m.value for m in ms_sorted]
        stations = sorted({_station_label(m) for m in ms_sorted})
        avg = sum(values) / len(values)

        lines.append(
            f"  {pollutant.value.upper()} ({unit}): "
            f"{len(ms_sorted)} readings, "
            f"min={_fmt_num(min(values))}, max={_fmt_num(max(values))}, avg={_fmt_num(avg)}, "
            f"stations: {', '.join(stations)}"
        )

        latest_ts, latest_val = _compute_latest(ms_sorted)
        lines.append(f"    latest: {_fmt_num(latest_val)} at {_format_utc(latest_ts)} UTC")

        peak_ts, peak_val, peak_station = _compute_peak(ms_sorted)
        lines.append(
            f"    peak: {_fmt_num(peak_val)} at {_format_utc(peak_ts)} UTC ({peak_station})"
        )

        highest, lowest, station_count = _compute_station_extremes(ms_sorted)
        if station_count > 1:
            lines.append(
                f"    station means: highest={highest[0]} ({_fmt_num(highest[1])}), "
                f"lowest={lowest[0]} ({_fmt_num(lowest[1])})"
            )
        else:
            lines.append(
                f"    station means: highest={highest[0]} ({_fmt_num(highest[1])}), "
                f"lowest={lowest[0]} ({_fmt_num(lowest[1])}) (single station)"
            )

        native_step = _detect_bucket_step(ms_sorted)
        start_ts, raw_series = _build_bucketed_series(ms_sorted, native_step)
        series, effective_step = _downsample_series(raw_series, native_step)
        lines.append(_format_series_line(start_ts, effective_step, series))

        guideline = WHO_GUIDELINES.get(pollutant)
        if guideline is not None and unit == guideline.unit:
            lines.append(_format_who_line(ms_sorted, pollutant, guideline))

    return "\n".join(lines)
