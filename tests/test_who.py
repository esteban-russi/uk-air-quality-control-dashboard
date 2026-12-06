"""Tests for WHO guidelines, period-mean calculations, and exceedance summaries."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from src.data.who import (
    WHO_GUIDELINES,
    PeriodMean,
    exceedance_summary,
    period_means,
)
from src.graph.summary import summarise_measurements
from src.models.schemas import Measurement, Pollutant


def _make_hourly(
    values: list[float],
    *,
    pollutant: Pollutant = Pollutant.PM25,
    unit: str = "µg/m³",
    station: str = "Station A",
    location_id: int = 1,
    start: datetime = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
    hour_offsets: list[int] | None = None,
) -> list[Measurement]:
    offsets = hour_offsets if hour_offsets is not None else list(range(len(values)))
    ms: list[Measurement] = []
    for offset, val in zip(offsets, values):
        dt_from = start + timedelta(hours=offset)
        ms.append(
            Measurement(
                value=val,
                parameter=pollutant,
                unit=unit,
                datetime_from=dt_from,
                datetime_to=dt_from + timedelta(hours=1),
                location_id=location_id,
                sensor_id=100 + location_id,
                location_name=station,
            )
        )
    return ms


def _make_daily(
    day_values: list[tuple[date, float]],
    *,
    pollutant: Pollutant = Pollutant.PM25,
    unit: str = "µg/m³",
    station: str = "Station A",
    location_id: int = 1,
) -> list[Measurement]:
    ms: list[Measurement] = []
    for d, val in day_values:
        dt_from = datetime(d.year, d.month, d.day, 0, 0, tzinfo=timezone.utc)
        ms.append(
            Measurement(
                value=val,
                parameter=pollutant,
                unit=unit,
                datetime_from=dt_from,
                datetime_to=dt_from + timedelta(days=1),
                location_id=location_id,
                sensor_id=200 + location_id,
                location_name=station,
            )
        )
    return ms


class TestWhoGuidelinesTable:
    def test_all_pollutants_defined_with_expected_values(self):
        assert set(WHO_GUIDELINES.keys()) == set(Pollutant)
        assert WHO_GUIDELINES[Pollutant.PM25].value == 15.0
        assert WHO_GUIDELINES[Pollutant.PM25].averaging == "24h"
        assert WHO_GUIDELINES[Pollutant.PM10].value == 45.0
        assert WHO_GUIDELINES[Pollutant.NO2].value == 25.0
        assert WHO_GUIDELINES[Pollutant.SO2].value == 40.0
        assert WHO_GUIDELINES[Pollutant.CO].value == 4.0
        assert WHO_GUIDELINES[Pollutant.CO].unit == "mg/m³"
        assert WHO_GUIDELINES[Pollutant.O3].value == 100.0
        assert WHO_GUIDELINES[Pollutant.O3].averaging == "8h"


class TestDaily24hPeriodMeans:
    def test_18_hour_coverage_included_17_hour_excluded(self):
        day1 = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
        day2 = datetime(2024, 6, 2, 0, 0, tzinfo=timezone.utc)
        ms = _make_hourly([10.0] * 17, start=day1) + _make_hourly([20.0] * 18, start=day2)

        means = period_means(ms, Pollutant.PM25)
        assert len(means) == 1
        assert means[0] == PeriodMean(
            station="Station A",
            day=date(2024, 6, 2),
            value=pytest.approx(20.0),
            approximate=False,
        )

    def test_computed_independently_per_station(self):
        day1 = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
        ms = (
            _make_hourly([10.0] * 18, station="Alpha", location_id=1, start=day1)
            + _make_hourly([30.0] * 24, station="Beta", location_id=2, start=day1)
        )
        means = period_means(ms, Pollutant.PM25)
        assert len(means) == 2
        by_station = {pm.station: pm.value for pm in means}
        assert by_station["Alpha"] == pytest.approx(10.0)
        assert by_station["Beta"] == pytest.approx(30.0)

    def test_daily_granularity_passthrough(self):
        ms = _make_daily([(date(2024, 6, 1), 12.0), (date(2024, 6, 2), 18.5)])
        means = period_means(ms, Pollutant.PM25)
        assert means == [
            PeriodMean(station="Station A", day=date(2024, 6, 1), value=12.0, approximate=False),
            PeriodMean(station="Station A", day=date(2024, 6, 2), value=18.5, approximate=False),
        ]

    def test_rolling_24h_fallback_when_20_hours_span_two_utc_days(self):
        # 10 hours on June 1 (14:00..23:00) + 10 hours on June 2 (00:00..09:00) -> no complete day,
        # but 20 hours in the trailing 24-hour window ending 2024-06-02 09:00.
        start = datetime(2024, 6, 1, 14, 0, tzinfo=timezone.utc)
        ms = _make_hourly([10.0] * 10 + [30.0] * 10, start=start)
        means = period_means(ms, Pollutant.PM25)
        assert means == [
            PeriodMean(
                station="Station A",
                day=date(2024, 6, 2),
                value=pytest.approx(20.0),
                approximate=False,
                rolling=True,
            )
        ]

    def test_no_rolling_mean_added_when_complete_day_exists(self):
        # 18 hours on June 1 (complete day) + 6 hours on June 2 (partial day).
        day1 = datetime(2024, 6, 1, 6, 0, tzinfo=timezone.utc)
        day2 = datetime(2024, 6, 2, 0, 0, tzinfo=timezone.utc)
        ms = _make_hourly([12.0] * 18, start=day1) + _make_hourly([30.0] * 6, start=day2)
        means = period_means(ms, Pollutant.PM25)
        assert len(means) == 1
        assert means[0] == PeriodMean(
            station="Station A",
            day=date(2024, 6, 1),
            value=pytest.approx(12.0),
            approximate=False,
            rolling=False,
        )

    def test_rolling_24h_fallback_excludes_17_hours(self):
        # 17 hours spanning two UTC days -> below the 18-hour threshold.
        start = datetime(2024, 6, 1, 15, 0, tzinfo=timezone.utc)
        ms = _make_hourly([25.0] * 17, start=start)
        assert period_means(ms, Pollutant.PM25) == []


class TestOzone8hPeriodMeans:
    def test_fewer_than_6_hours_in_window_excluded(self):
        # Only 5 consecutive hours -> never reaches 6 of 8.
        ms = _make_hourly([120.0] * 5, pollutant=Pollutant.O3)
        assert period_means(ms, Pollutant.O3) == []

    def test_6_of_8_hours_included_with_gaps(self):
        # 6 readings spread across hours 0..7 (hours 3 and 6 missing) -> 6 of 8 valid.
        ms = _make_hourly(
            [80.0, 90.0, 100.0, 110.0, 120.0, 130.0],
            pollutant=Pollutant.O3,
            hour_offsets=[0, 1, 2, 4, 5, 7],
        )
        means = period_means(ms, Pollutant.O3)
        assert len(means) == 1
        assert means[0].day == date(2024, 6, 1)
        assert means[0].value == pytest.approx(105.0)
        assert means[0].approximate is False

    def test_daily_max_rolling_8h_mean(self):
        # 24 hourly readings: quiet morning/evening (40), afternoon peak hours 10..17 (120).
        vals = [40.0] * 10 + [120.0] * 8 + [40.0] * 6
        ms = _make_hourly(vals, pollutant=Pollutant.O3)
        means = period_means(ms, Pollutant.O3)
        assert len(means) == 1
        assert means[0].day == date(2024, 6, 1)
        assert means[0].value == pytest.approx(120.0)
        assert means[0].approximate is False

    def test_daily_granularity_o3_marked_approximate(self):
        ms = _make_daily(
            [(date(2024, 6, 1), 95.0), (date(2024, 6, 2), 110.0)],
            pollutant=Pollutant.O3,
        )
        means = period_means(ms, Pollutant.O3)
        assert len(means) == 2
        assert all(pm.approximate for pm in means)
        assert [pm.value for pm in means] == [95.0, 110.0]


class TestExceedanceSummary:
    def test_empty_means(self):
        summary = exceedance_summary([], WHO_GUIDELINES[Pollutant.PM25])
        assert summary.evaluated == 0
        assert summary.above == 0
        assert summary.max_mean is None
        assert summary.approximate is False

    def test_counts_and_max(self):
        means = [
            PeriodMean(station="Alpha", day=date(2024, 6, 1), value=15.0, approximate=False),
            PeriodMean(station="Alpha", day=date(2024, 6, 2), value=22.5, approximate=False),
            PeriodMean(station="Beta", day=date(2024, 6, 1), value=18.0, approximate=False),
        ]
        summary = exceedance_summary(means, WHO_GUIDELINES[Pollutant.PM25])
        # 15.0 is not strictly above 15.0; 22.5 and 18.0 are above.
        assert summary.evaluated == 3
        assert summary.above == 2
        assert summary.max_mean == PeriodMean(
            station="Alpha", day=date(2024, 6, 2), value=22.5, approximate=False
        )
        assert summary.approximate is False

    def test_approximate_flag_propagates(self):
        means = [
            PeriodMean(station="Alpha", day=date(2024, 6, 1), value=80.0, approximate=True),
        ]
        summary = exceedance_summary(means, WHO_GUIDELINES[Pollutant.O3])
        assert summary.approximate is True
        assert summary.rolling is False

    def test_rolling_flag_propagates(self):
        means = [
            PeriodMean(station="Alpha", day=date(2024, 6, 2), value=18.0, rolling=True),
        ]
        summary = exceedance_summary(means, WHO_GUIDELINES[Pollutant.PM25])
        assert summary.rolling is True
        assert summary.above == 1
        assert summary.evaluated == 1


class TestSummaryWhoLineRendering:
    def test_complete_days_line(self):
        ms = (
            _make_hourly([10.0] * 24, station="Alpha", location_id=1)
            + _make_hourly([20.0] * 24, station="Beta", location_id=2)
        )
        text = summarise_measurements(ms)
        assert (
            "WHO 24h guideline: 15 µg/m³; station-days above: 1/2; "
            "highest 24h mean: 20.0 at Beta on 2024-06-01"
        ) in text

    def test_no_complete_days_line(self):
        ms = _make_hourly([50.0] * 10, station="Alpha", location_id=1)
        text = summarise_measurements(ms)
        assert "WHO 24h guideline: 15 µg/m³; no complete days" in text

    def test_approximate_o3_daily_line(self):
        ms = _make_daily(
            [(date(2024, 6, 1), 112.4)],
            pollutant=Pollutant.O3,
            station="Gamma",
            location_id=3,
        )
        text = summarise_measurements(ms)
        assert (
            "WHO 8h guideline: 100 µg/m³; station-days above: 1/1; "
            "highest 8h mean: 112.4 at Gamma on 2024-06-01 (approximate)"
        ) in text

    def test_rolling_24h_summary_line(self):
        start = datetime(2024, 6, 1, 14, 0, tzinfo=timezone.utc)
        ms = _make_hourly([18.0] * 20, station="Delta", location_id=4, start=start)
        text = summarise_measurements(ms)
        assert (
            "WHO 24h guideline: 15 µg/m³; station-days above: 1/1; "
            "highest 24h mean: 18.0 at Delta on 2024-06-02 (rolling 24-h)"
        ) in text
