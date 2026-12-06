"""Tests for the LangGraph chain — mock Gemini, verify flow & grounding."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

from src.graph.chain import build_analysis_chain, build_chat_chain, _should_respond
from src.graph.nodes import _summarise_measurements
from src.graph.summary import (
    _build_bucketed_series,
    _detect_bucket_step,
    _downsample_series,
)
from src.models.schemas import (
    ChatMessage,
    CityAirQuality,
    Measurement,
    Pollutant,
    StationData,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_measurement(
    value: float = 12.0,
    parameter: Pollutant = Pollutant.PM25,
    unit: str = "µg/m³",
    location_id: int = 1,
    sensor_id: int = 100,
    location_name: str = "Station A",
    datetime_from: datetime | None = None,
    datetime_to: datetime | None = None,
) -> Measurement:
    dt_from = datetime_from or datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
    dt_to = datetime_to or (dt_from + timedelta(hours=1))
    return Measurement(
        value=value,
        parameter=parameter,
        unit=unit,
        datetime_from=dt_from,
        datetime_to=dt_to,
        location_id=location_id,
        sensor_id=sensor_id,
        location_name=location_name,
    )


def _make_city_data(city: str = "London") -> CityAirQuality:
    return CityAirQuality(
        city=city,
        stations=[
            StationData(
                location_id=1,
                name="Station A",
                latitude=51.5,
                longitude=-0.1,
                measurements=[
                    _make_measurement(value=12.0, parameter=Pollutant.PM25),
                    _make_measurement(value=30.0, parameter=Pollutant.PM10),
                    _make_measurement(value=18.0, parameter=Pollutant.NO2),
                ],
            ),
            StationData(
                location_id=2,
                name="Station B",
                latitude=51.51,
                longitude=-0.12,
                measurements=[
                    _make_measurement(
                        value=20.0,
                        parameter=Pollutant.PM25,
                        location_id=2,
                        sensor_id=200,
                        location_name="Station B",
                    ),
                ],
            ),
        ],
    )


def _fake_llm_response(content: str) -> AsyncMock:
    """Build a mock LLM that returns the given content."""
    mock_response = AsyncMock()
    mock_response.content = content
    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)
    return mock_llm


# ---------------------------------------------------------------------------
# _should_respond routing
# ---------------------------------------------------------------------------

class TestShouldRespond:
    def test_routes_to_respond_when_question_present(self):
        state = {"user_question": "Is PM2.5 safe?"}
        assert _should_respond(state) == "respond"

    def test_routes_to_end_when_no_question(self):
        from langgraph.graph import END
        assert _should_respond({}) == END
        assert _should_respond({"user_question": ""}) == END


# ---------------------------------------------------------------------------
# _summarise_measurements
# ---------------------------------------------------------------------------

class TestSummariseMeasurements:
    def test_empty_measurements(self):
        assert _summarise_measurements([]) == "No measurements available."

    def test_summary_contains_pollutant_stats(self):
        ms = [
            _make_measurement(value=10.0, parameter=Pollutant.PM25),
            _make_measurement(value=20.0, parameter=Pollutant.PM25),
        ]
        result = _summarise_measurements(ms)
        assert "PM25" in result
        assert "min=10.0" in result
        assert "max=20.0" in result
        assert "avg=15.0" in result
        assert "2 readings" in result

    def test_summary_lists_station_names(self):
        ms = [
            _make_measurement(value=5.0, location_name="Alpha"),
            _make_measurement(value=8.0, location_name="Beta"),
        ]
        result = _summarise_measurements(ms)
        assert "Alpha" in result
        assert "Beta" in result

    def test_bucketing_and_cross_station_averaging_hourly(self):
        base = datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
        ms = [
            _make_measurement(value=10.0, location_id=1, location_name="Alpha", datetime_from=base),
            _make_measurement(value=20.0, location_id=2, location_name="Beta", datetime_from=base),
            _make_measurement(
                value=14.0,
                location_id=1,
                location_name="Alpha",
                datetime_from=base + timedelta(hours=1),
            ),
            _make_measurement(
                value=18.0,
                location_id=2,
                location_name="Beta",
                datetime_from=base + timedelta(hours=1),
            ),
            _make_measurement(
                value=30.0,
                location_id=1,
                location_name="Alpha",
                datetime_from=base + timedelta(hours=2),
            ),
        ]
        result = _summarise_measurements(ms)
        assert "series (from 2024-06-01 10:00 UTC, step 1h): 15.0, 16.0, 30.0" in result

    def test_bucketing_daily_native_step(self):
        base = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
        ms = [
            _make_measurement(
                value=10.0,
                location_id=1,
                location_name="Alpha",
                datetime_from=base + timedelta(days=d),
                datetime_to=base + timedelta(days=d + 1),
            )
            for d in (0, 1, 3)
        ]
        ms.append(
            _make_measurement(
                value=20.0,
                location_id=2,
                location_name="Beta",
                datetime_from=base,
                datetime_to=base + timedelta(days=1),
            )
        )
        assert _detect_bucket_step(ms) == timedelta(days=1)
        result = _summarise_measurements(ms)
        assert "series (from 2024-06-01 00:00 UTC, step 1d): 15.0, 10.0, -, 10.0" in result

    def test_missing_buckets_rendered_as_dash(self):
        base = datetime(2024, 6, 1, 8, 0, tzinfo=timezone.utc)
        ms = [
            _make_measurement(value=10.0, datetime_from=base),
            _make_measurement(value=20.0, datetime_from=base + timedelta(hours=1)),
            # hour 2 and hour 3 missing
            _make_measurement(value=40.0, datetime_from=base + timedelta(hours=4)),
        ]
        result = _summarise_measurements(ms)
        assert "series (from 2024-06-01 08:00 UTC, step 1h): 10.0, 20.0, -, -, 40.0" in result

    def test_downsampling_720_hourly_points_to_at_most_48(self):
        base = datetime(2024, 5, 1, 0, 0, tzinfo=timezone.utc)
        ms = [
            _make_measurement(
                value=float(i),
                datetime_from=base + timedelta(hours=i),
            )
            for i in range(720)
        ]
        result = _summarise_measurements(ms)
        series_line = next(
            line for line in result.splitlines() if "series (" in line
        )
        assert "from 2024-05-01 00:00 UTC, step 15h" in series_line
        values_part = series_line.split("): ", 1)[1]
        points = values_part.split(", ")
        assert len(points) <= 48
        assert len(points) == 48
        # First chunk averages 0..14 -> 7.0; last chunk averages 705..719 -> 712.0
        assert points[0] == "7.0"
        assert points[-1] == "712.0"

    def test_downsampling_boundary_48_vs_49_and_missing_chunk(self):
        # 48 points stay untouched at 1h
        vals_48: list[float | None] = [float(i) for i in range(48)]
        ds_48, step_48 = _downsample_series(vals_48, timedelta(hours=1))
        assert len(ds_48) == 48
        assert step_48 == timedelta(hours=1)

        # 49 points downsample by factor 2 -> 25 points at 2h
        vals_49: list[float | None] = [10.0] * 49
        vals_49[4] = None
        vals_49[5] = None  # whole chunk [4:6] missing -> stays None
        vals_49[6] = 20.0
        vals_49[7] = None  # partial chunk -> averages present values (20.0)
        ds_49, step_49 = _downsample_series(vals_49, timedelta(hours=1))
        assert len(ds_49) == 25
        assert step_49 == timedelta(hours=2)
        assert ds_49[2] is None
        assert ds_49[3] == 20.0

    def test_peak_latest_and_station_extremes(self):
        base = datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
        ms = [
            # Station A: readings 5.0, 50.0 (peak!), 5.0 -> mean 20.0
            _make_measurement(value=5.0, location_id=1, location_name="Alpha", datetime_from=base),
            _make_measurement(
                value=50.0,
                location_id=1,
                location_name="Alpha",
                datetime_from=base + timedelta(hours=1),
            ),
            _make_measurement(
                value=5.0,
                location_id=1,
                location_name="Alpha",
                datetime_from=base + timedelta(hours=2),
            ),
            # Station B: readings 30.0, 30.0, 30.0 -> mean 30.0 (highest mean)
            _make_measurement(value=30.0, location_id=2, location_name="Beta", datetime_from=base),
            _make_measurement(
                value=30.0,
                location_id=2,
                location_name="Beta",
                datetime_from=base + timedelta(hours=1),
            ),
            _make_measurement(
                value=30.0,
                location_id=2,
                location_name="Beta",
                datetime_from=base + timedelta(hours=2),
            ),
            # Station C: readings 10.0, 10.0 -> mean 10.0 (lowest mean, stops early)
            _make_measurement(value=10.0, location_id=3, location_name="Gamma", datetime_from=base),
            _make_measurement(
                value=10.0,
                location_id=3,
                location_name="Gamma",
                datetime_from=base + timedelta(hours=1),
            ),
        ]
        result = _summarise_measurements(ms)
        # Latest timestamp is 12:00 UTC with Alpha=5.0 and Beta=30.0 -> mean 17.5
        assert "latest: 17.5 at 2024-06-01 12:00 UTC" in result
        # Peak is Alpha=50.0 at 11:00 UTC
        assert "peak: 50.0 at 2024-06-01 11:00 UTC (Alpha)" in result
        # Station extremes by mean: Beta (30.0) highest, Gamma (10.0) lowest
        assert "highest=Beta (30.0), lowest=Gamma (10.0)" in result

    def test_mixed_units_kept_separate(self):
        base = datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
        ms = [
            _make_measurement(
                value=40.0,
                parameter=Pollutant.NO2,
                unit="µg/m³",
                location_id=1,
                location_name="Alpha",
                datetime_from=base,
            ),
            _make_measurement(
                value=60.0,
                parameter=Pollutant.NO2,
                unit="µg/m³",
                location_id=2,
                location_name="Beta",
                datetime_from=base,
            ),
            _make_measurement(
                value=0.02,
                parameter=Pollutant.NO2,
                unit="ppm",
                location_id=3,
                sensor_id=300,
                location_name="Gamma",
                datetime_from=base,
            ),
        ]
        result = _summarise_measurements(ms)
        assert "NO2 (µg/m³): 2 readings, min=40.0, max=60.0, avg=50.0" in result
        assert "NO2 (ppm): 1 readings, min=0.0, max=0.0, avg=0.0" in result
        # Confirm bucketed series did not mix units
        assert "series (from 2024-06-01 10:00 UTC, step 1h): 50.0" in result
        assert "series (from 2024-06-01 10:00 UTC, step 1h): 0.0" in result

    def test_build_bucketed_series_normalises_non_utc_timestamps(self):
        bst = timezone(timedelta(hours=1))
        ms = [
            _make_measurement(
                value=10.0,
                datetime_from=datetime(2024, 6, 1, 11, 0, tzinfo=bst),
                datetime_to=datetime(2024, 6, 1, 12, 0, tzinfo=bst),
            ),
            _make_measurement(
                value=20.0,
                datetime_from=datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc),
                datetime_to=datetime(2024, 6, 1, 11, 0, tzinfo=timezone.utc),
            ),
        ]
        start_ts, series = _build_bucketed_series(ms, timedelta(hours=1))
        assert start_ts == datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
        assert series == [15.0]

    def test_summary_includes_sensors_skipped_only_when_partial(self):
        ms = [_make_measurement(value=10.0, parameter=Pollutant.PM25)]
        complete = _summarise_measurements(ms, skipped_sensors=0, total_sensors=3)
        assert "Sensors skipped" not in complete

        partial = _summarise_measurements(ms, skipped_sensors=2, total_sensors=5)
        assert "Sensors skipped: 2 of 5" in partial


# ---------------------------------------------------------------------------
# Analysis chain (retrieve → analyze → END)
# ---------------------------------------------------------------------------

class TestAnalysisChain:
    async def test_analysis_chain_produces_analysis(self):
        """Full chain: mock OpenAQ + mock LLM → state contains analysis."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Air quality in London is moderate.")

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            result = await chain.ainvoke({"city": "London"})

        assert result["measurements"] == city_data
        assert result["analysis"] == "Air quality in London is moderate."
        assert result["error"] == ""

    async def test_analysis_chain_handles_fetch_error(self):
        """Retrieve failure → empty analysis, error message populated."""
        with patch(
            "src.graph.nodes.fetch_city_data",
            new_callable=AsyncMock,
            side_effect=RuntimeError("API down"),
        ):
            chain = build_analysis_chain()
            result = await chain.ainvoke({"city": "London"})

        assert result["measurements"] is None
        assert result["analysis"] == ""
        assert "API down" in result["error"]

    async def test_analysis_chain_handles_llm_error(self):
        """LLM failure → analysis contains error message."""
        city_data = _make_city_data()
        mock_llm = AsyncMock()
        mock_llm.ainvoke = AsyncMock(side_effect=RuntimeError("LLM timeout"))

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            result = await chain.ainvoke({"city": "London"})

        assert "Analysis unavailable" in result["analysis"]

    async def test_analysis_sends_data_to_llm(self):
        """Verify the LLM receives the measurement summary in its prompt."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Analysis text.")

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            await chain.ainvoke({"city": "London"})

        call_args = mock_llm.ainvoke.call_args[0][0]
        # The human message should contain station/measurement data
        human_msg = call_args[-1][1]
        assert "London" in human_msg
        assert "PM25" in human_msg
        assert "Station A" in human_msg
        assert "Sensors skipped" not in human_msg

    async def test_analysis_includes_sensors_skipped_when_partial(self):
        """Partial CityAirQuality includes 'Sensors skipped: X of Y' in the LLM prompt."""
        city_data = _make_city_data().model_copy(
            update={"total_sensors": 6, "skipped_sensors": 2}
        )
        mock_llm = _fake_llm_response("Partial data analysis.")

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            await chain.ainvoke({"city": "London"})

        call_args = mock_llm.ainvoke.call_args[0][0]
        system_msg = call_args[0][1]
        human_msg = call_args[-1][1]
        assert "Sensors skipped: 2 of 6" in human_msg
        assert "incomplete" in system_msg.lower()


# ---------------------------------------------------------------------------
# Chat chain (conditional → respond → END)
# ---------------------------------------------------------------------------

class TestChatChain:
    async def test_chat_chain_responds_to_question(self):
        """Follow-up question → respond node produces answer."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("PM2.5 is at 12 µg/m³, below WHO guideline.")

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            chain = build_chat_chain()
            result = await chain.ainvoke({
                "measurements": city_data,
                "analysis": "Previous analysis.",
                "user_question": "What is PM2.5?",
                "chat_history": [],
            })

        assert result["user_question"] == ""
        assert len(result["chat_history"]) == 2
        assert result["chat_history"][0].role == "user"
        assert result["chat_history"][0].content == "What is PM2.5?"
        assert result["chat_history"][1].role == "assistant"
        assert "12 µg/m³" in result["chat_history"][1].content

    async def test_chat_chain_skips_when_no_question(self):
        """No user_question → chain ends immediately, state unchanged."""
        chain = build_chat_chain()
        result = await chain.ainvoke({
            "measurements": _make_city_data(),
            "analysis": "Some analysis.",
            "user_question": "",
            "chat_history": [],
        })

        assert result.get("chat_history") == []

    async def test_chat_chain_preserves_history(self):
        """Existing chat history is preserved and extended."""
        city_data = _make_city_data()
        existing = [
            ChatMessage(role="user", content="First question"),
            ChatMessage(role="assistant", content="First answer"),
        ]
        mock_llm = _fake_llm_response("Follow-up answer.")

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            chain = build_chat_chain()
            result = await chain.ainvoke({
                "measurements": city_data,
                "analysis": "Analysis.",
                "user_question": "Second question",
                "chat_history": existing,
            })

        assert len(result["chat_history"]) == 4
        assert result["chat_history"][2].content == "Second question"
        assert result["chat_history"][3].content == "Follow-up answer."

    async def test_chat_chain_passes_history_to_llm(self):
        """Verify the LLM receives chat history as context."""
        city_data = _make_city_data()
        existing = [
            ChatMessage(role="user", content="Previous Q"),
            ChatMessage(role="assistant", content="Previous A"),
        ]
        mock_llm = _fake_llm_response("New answer.")

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            chain = build_chat_chain()
            await chain.ainvoke({
                "measurements": city_data,
                "analysis": "Analysis.",
                "user_question": "New question",
                "chat_history": existing,
            })

        call_args = mock_llm.ainvoke.call_args[0][0]
        # Should contain the history messages + the new question
        msg_contents = [msg[1] for msg in call_args]
        assert "Previous Q" in msg_contents
        assert "Previous A" in msg_contents
        assert "New question" in msg_contents


# ---------------------------------------------------------------------------
# Grounding tests — model should only use provided data
# ---------------------------------------------------------------------------

class TestGrounding:
    async def test_analysis_prompt_contains_who_guidelines(self):
        """System prompt sent to LLM includes WHO guideline values."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Analysis.")

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            await chain.ainvoke({"city": "London"})

        call_args = mock_llm.ainvoke.call_args[0][0]
        system_msg = call_args[0][1]
        assert "15 µg/m³" in system_msg  # PM2.5 guideline
        assert "45 µg/m³" in system_msg  # PM10 guideline
        assert "100 µg/m³ (8h mean)" in system_msg  # O3 8h guideline
        assert "4 mg/m³ (24h mean)" in system_msg  # CO 24h guideline
        assert "ONLY use the data provided" in system_msg
        assert "station-day exceedance" in system_msg

    async def test_respond_prompt_enforces_grounding(self):
        """Respond system prompt instructs LLM to stick to provided data."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Answer.")

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            chain = build_chat_chain()
            await chain.ainvoke({
                "measurements": city_data,
                "analysis": "Analysis.",
                "user_question": "Tell me about weather",
                "chat_history": [],
            })

        call_args = mock_llm.ainvoke.call_args[0][0]
        system_msg = call_args[0][1]
        assert "ONLY" in system_msg
        assert "Do NOT" in system_msg

    async def test_respond_includes_data_context(self):
        """Respond node passes the measurement data as context to the LLM."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Answer.")

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            chain = build_chat_chain()
            await chain.ainvoke({
                "measurements": city_data,
                "analysis": "Prior analysis text.",
                "user_question": "Is PM2.5 safe?",
                "chat_history": [],
            })

        call_args = mock_llm.ainvoke.call_args[0][0]
        all_text = " ".join(msg[1] for msg in call_args)
        assert "London" in all_text
        assert "PM25" in all_text
        assert "Prior analysis text." in all_text
        assert "latest:" in all_text
        assert "peak:" in all_text
        assert "series (" in all_text

    async def test_analysis_prompt_uses_selected_range_label(self):
        """Analysis system prompt reflects the selected range label, not hardcoded 48h."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Analysis.")

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            await chain.ainvoke({
                "city": "London",
                "hours": 168,
                "granularity": "days",
                "range_label": "last 7 days",
            })

        call_args = mock_llm.ainvoke.call_args[0][0]
        system_msg = call_args[0][1]
        assert "last 7 days" in system_msg
        assert "48 hours" not in system_msg
        assert "time series" in system_msg
        assert "fewer than 3" in system_msg

    async def test_analysis_prompt_falls_back_to_hours_when_range_label_missing(self):
        """When range_label is omitted, system prompt falls back to 'last {hours} hours'."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Analysis.")

        with (
            patch(
                "src.graph.nodes.fetch_city_data",
                new_callable=AsyncMock,
                return_value=city_data,
            ),
            patch("src.graph.nodes._get_llm", return_value=mock_llm),
        ):
            chain = build_analysis_chain()
            await chain.ainvoke({"city": "London", "hours": 24})

        call_args = mock_llm.ainvoke.call_args[0][0]
        system_msg = call_args[0][1]
        assert "last 24 hours" in system_msg
        assert "48 hours" not in system_msg

    async def test_respond_prompt_mentions_time_series_and_timestamps(self):
        """Respond system prompt guides the LLM to cite timestamps from the context."""
        city_data = _make_city_data()
        mock_llm = _fake_llm_response("Answer.")

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            chain = build_chat_chain()
            await chain.ainvoke({
                "measurements": city_data,
                "analysis": "Analysis.",
                "user_question": "When was PM2.5 worst?",
                "chat_history": [],
            })

        call_args = mock_llm.ainvoke.call_args[0][0]
        system_msg = call_args[0][1]
        assert "time series" in system_msg
        assert "timestamp" in system_msg
