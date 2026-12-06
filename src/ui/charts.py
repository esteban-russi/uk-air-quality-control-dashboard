"""Plotly chart builders for air quality data."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.data.units import CANONICAL_UNITS
from src.data.who import WHO_GUIDELINES, Guideline, exceedance_summary, period_means
from src.models.schemas import CityAirQuality, Pollutant

# Map band thresholds expressed as multiples of the WHO guideline.
# Values <= GOOD_RATIO are green, <= MODERATE_RATIO amber, above is red.
_GOOD_RATIO = 0.5
_MODERATE_RATIO = 1.0

_BAND_COLORS: dict[str, str] = {
    "good": "#27ae60",
    "moderate": "#f39c12",
    "poor": "#c0392b",
    "unknown": "#7f8c8d",
}
_BAND_ORDER: tuple[str, ...] = ("good", "moderate", "poor", "unknown")
_BAND_LABELS: dict[str, str] = {
    "good": "≤ ½ WHO guideline",
    "moderate": "≤ WHO guideline",
    "poor": "> WHO guideline",
    "unknown": "no complete period",
}

# Display names, colours and descriptions per pollutant
POLLUTANT_META: dict[Pollutant, dict] = {
    Pollutant.PM25: {
        "label": "PM2.5", "name": "Fine Particulate Matter",
        "color": "#e74c3c", "unit": CANONICAL_UNITS[Pollutant.PM25],
        "description": (
            "Tiny airborne particles smaller than 2.5 µm, produced by combustion, "
            "vehicle exhaust, and industrial processes. High levels are harmful — they "
            "penetrate deep into the lungs and bloodstream, increasing risks of heart "
            "and respiratory disease."
        ),
    },
    Pollutant.PM10: {
        "label": "PM10", "name": "Coarse Particulate Matter",
        "color": "#e67e22", "unit": CANONICAL_UNITS[Pollutant.PM10],
        "description": (
            "Inhalable particles up to 10 µm in diameter from dust, construction, "
            "and road traffic. High levels irritate the airways and can worsen asthma "
            "and other lung conditions."
        ),
    },
    Pollutant.NO2: {
        "label": "NO₂", "name": "Nitrogen Dioxide",
        "color": "#8e44ad", "unit": CANONICAL_UNITS[Pollutant.NO2],
        "description": (
            "A reddish-brown gas mainly emitted by road vehicles and power plants. "
            "High levels inflame the airways, reduce lung function, and contribute "
            "to smog and acid rain."
        ),
    },
    Pollutant.O3: {
        "label": "O₃", "name": "Ozone",
        "color": "#2980b9", "unit": CANONICAL_UNITS[Pollutant.O3],
        "description": (
            "A reactive gas formed when sunlight hits vehicle and industrial emissions. "
            "While the ozone layer is protective, ground-level ozone is harmful — high "
            "levels trigger breathing problems and aggravate lung diseases."
        ),
    },
    Pollutant.SO2: {
        "label": "SO₂", "name": "Sulphur Dioxide",
        "color": "#27ae60", "unit": CANONICAL_UNITS[Pollutant.SO2],
        "description": (
            "A sharp-smelling gas released by burning fossil fuels, especially coal and oil. "
            "High levels constrict airways, worsen asthma, and contribute to acid rain and "
            "particulate pollution."
        ),
    },
    Pollutant.CO: {
        "label": "CO", "name": "Carbon Monoxide",
        "color": "#95a5a6", "unit": CANONICAL_UNITS[Pollutant.CO],
        "description": (
            "A colourless, odourless gas produced by incomplete combustion in vehicles and "
            "heating systems. High levels reduce the blood's ability to carry oxygen, causing "
            "headaches, dizziness, and at extreme concentrations, can be fatal."
        ),
    },
}


def _averaging_label(guideline: Guideline) -> str:
    """Format a guideline averaging period for chart labels (e.g. '24h' -> '24-h')."""
    if guideline.averaging.endswith("h"):
        return f"{guideline.averaging[:-1]}-h"
    return guideline.averaging


def _coverage_help(guideline: Guideline) -> str:
    """Explain the coverage requirement for the WHO station-day KPI tooltip."""
    if guideline.averaging == "8h":
        return (
            "Station-days whose daily maximum rolling 8-hour mean exceeds the WHO "
            "guideline (requires ≥6 of 8 hourly readings per rolling window)."
        )
    return (
        "Station-days whose 24-hour UTC mean exceeds the WHO guideline "
        "(requires ≥18 hourly readings per UTC day, or daily-aggregated data)."
    )


def _build_pollutant_chart(
    data: CityAirQuality,
    pollutant: Pollutant,
    range_label: str = "Last 48 hours",
) -> go.Figure | None:
    """Build a time-series chart for a single pollutant across all stations."""
    meta = POLLUTANT_META[pollutant]
    fig = go.Figure()
    traces_added = False

    for station in data.stations:
        measurements = [m for m in station.measurements if m.parameter == pollutant]
        if not measurements:
            continue

        measurements.sort(key=lambda m: m.datetime_from)
        times = [m.datetime_from for m in measurements]
        values = [m.value for m in measurements]

        fig.add_trace(go.Scatter(
            x=times,
            y=values,
            mode="lines+markers",
            name=station.name,
            marker=dict(size=4),
            line=dict(width=2),
        ))
        traces_added = True

    if not traces_added:
        return None

    # Add WHO guideline threshold line if available
    guideline = WHO_GUIDELINES.get(pollutant)
    if guideline is not None:
        fig.add_hline(
            y=guideline.value,
            line_dash="dash",
            line_color="red",
            opacity=0.6,
            annotation_text=(
                f"WHO {_averaging_label(guideline)} mean guideline "
                f"({guideline.value:g} {guideline.unit})"
            ),
            annotation_position="top left",
            annotation_font_size=10,
            annotation_font_color="red",
        )

    fig.update_layout(
        title=f"{meta['label']} ({meta['unit']}) — {range_label}",
        xaxis_title="Time (UTC)",
        yaxis_title=meta["unit"],
        height=500,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )

    return fig


def _classify_band(value: float | None, guideline: float | None) -> str:
    if value is None:
        return "unknown"
    if guideline is None:
        return "moderate"  # neutral colour when no WHO threshold exists (e.g. CO)
    ratio = value / guideline
    if ratio <= _GOOD_RATIO:
        return "good"
    if ratio <= _MODERATE_RATIO:
        return "moderate"
    return "poor"


def _scale_marker_size(count: int, min_count: int, max_count: int) -> float:
    """Linearly scale a measurement count to a marker size between 10 and 22."""
    if max_count == min_count:
        return 14.0
    return 10.0 + (count - min_count) / (max_count - min_count) * 12.0


def _build_station_map(data: CityAirQuality, pollutant: Pollutant) -> go.Figure | None:
    """Build a station map coloured by most recent complete period mean vs WHO guideline.

    One Plotly trace per band so the legend doubles as a key.
    """
    if not data.stations:
        return None

    meta = POLLUTANT_META[pollutant]
    guideline = WHO_GUIDELINES.get(pollutant)
    guideline_val = guideline.value if guideline is not None else None
    period_desc = f"{_averaging_label(guideline)} mean" if guideline is not None else "period mean"

    # Marker sizing baseline — based on total measurements per station, not just this pollutant.
    counts = [len(s.measurements) for s in data.stations]
    min_count, max_count = min(counts), max(counts)

    # Group stations by band to drive the legend.
    bands: dict[str, dict[str, list]] = {
        b: {"lats": [], "lons": [], "names": [], "hover": [], "sizes": []}
        for b in _BAND_ORDER
    }

    for station in data.stations:
        station_means = period_means(station.measurements, pollutant)
        latest_pm = max(station_means, key=lambda pm: pm.day) if station_means else None
        latest_value = latest_pm.value if latest_pm is not None else None
        band = _classify_band(latest_value, guideline_val)

        if latest_pm is not None and latest_value is not None:
            ratio_str = (
                f"{latest_value / guideline_val * 100:.0f}% of WHO"
                if guideline_val
                else "no WHO threshold"
            )
            approx_note = " (approximate)" if latest_pm.approximate else ""
            station_period_desc = "rolling 24-h mean" if latest_pm.rolling else period_desc
            hover = (
                f"<b>{station.name}</b><br>"
                f"{meta['label']} {station_period_desc}: {latest_value:.1f} {meta['unit']} "
                f"({ratio_str}){approx_note}<br>"
                f"day: {latest_pm.day.isoformat()}<br>"
                f"{len(station.measurements)} total measurements"
            )
        else:
            hover = (
                f"<b>{station.name}</b><br>"
                f"No complete {meta['label']} period in window<br>"
                f"{len(station.measurements)} total measurements"
            )

        bands[band]["lats"].append(station.latitude)
        bands[band]["lons"].append(station.longitude)
        bands[band]["names"].append(station.name)
        bands[band]["hover"].append(hover)
        bands[band]["sizes"].append(
            _scale_marker_size(len(station.measurements), min_count, max_count)
        )

    fig = go.Figure()
    any_added = False
    for band in _BAND_ORDER:
        bucket = bands[band]
        if not bucket["lats"]:
            continue
        fig.add_trace(go.Scattermapbox(
            lat=bucket["lats"],
            lon=bucket["lons"],
            mode="markers",
            name=f"{_BAND_LABELS[band]} ({len(bucket['lats'])})",
            marker=dict(size=bucket["sizes"], color=_BAND_COLORS[band], opacity=0.85),
            hovertext=bucket["hover"],
            hoverinfo="text",
        ))
        any_added = True

    if not any_added:
        return None

    all_lats = [s.latitude for s in data.stations]
    all_lons = [s.longitude for s in data.stations]
    fig.update_layout(
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=sum(all_lats) / len(all_lats), lon=sum(all_lons) / len(all_lons)),
            zoom=10,
        ),
        height=480,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.6)",
        ),
    )

    return fig


def render_charts(
    data: CityAirQuality,
    pollutant: Pollutant | None = None,
    range_label: str = "Last 48 hours",
) -> None:
    """Render KPIs, a line chart, and a coloured station map for one pollutant."""
    if pollutant is None:
        pollutant = Pollutant.PM25

    meta = POLLUTANT_META[pollutant]

    # --- KPIs ---
    guideline = WHO_GUIDELINES.get(pollutant)
    all_values = [
        m.value
        for s in data.stations
        for m in s.measurements
        if m.parameter == pollutant
    ]
    if all_values:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean", f"{sum(all_values) / len(all_values):.1f} {meta['unit']}")
        col2.metric("Max", f"{max(all_values):.1f} {meta['unit']}")
        col3.metric("Min", f"{min(all_values):.1f} {meta['unit']}")
        if guideline is not None:
            exc = exceedance_summary(period_means(data.all_measurements, pollutant), guideline)
            kpi_value = f"{exc.above} / {exc.evaluated}" if exc.evaluated > 0 else "n/a"
            col4.metric(
                "Station-days above WHO",
                kpi_value,
                help=_coverage_help(guideline),
            )
        else:
            col4.metric("Readings", f"{len(all_values)}")

    # --- Line chart ---
    st.subheader("Time Series")
    line_fig = _build_pollutant_chart(data, pollutant, range_label=range_label)
    if line_fig is not None:
        st.plotly_chart(
            line_fig,
            use_container_width=True,
            config={
                "displayModeBar": True,
                "toImageButtonOptions": {
                    "format": "png",
                    "filename": f"{data.city}_{pollutant.value}",
                },
            },
        )
    else:
        st.warning(f"No data available for {meta['label']}.")
        return

    # --- Station map ---
    st.subheader("Monitoring Stations")
    period_desc = (
        f"{_averaging_label(guideline)} mean"
        if guideline is not None
        else "period mean"
    )
    st.caption(
        f"Stations are coloured by their most recent complete {meta['label']} {period_desc} "
        "vs the WHO guideline (grey when no complete period is available). "
        "Marker size reflects how many measurements the station reported in the selected window."
    )
    map_fig = _build_station_map(data, pollutant)
    if map_fig is not None:
        st.plotly_chart(map_fig, use_container_width=True)
