"""Streamlit entry point for the UK Air Quality Dashboard."""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from src.cache import (
    bump_generation,
    fetch_and_analyse_cached,
    format_freshness,
    get_generation,
    get_generation_store,
)
from src.config import CITIES, DEFAULT_RANGE_KEY, TIME_RANGES
from src.models.schemas import Pollutant
from src.ui.charts import POLLUTANT_META, render_charts
from src.ui.chat import render_chat

# --- Page config ---
st.set_page_config(
    page_title="UK Air Quality Dashboard",
    page_icon="🌬️",
    layout="wide",
)

# --- Pollutant lookup tables ---
_ALL_POLLUTANT_OPTIONS: list[str] = [
    f"{meta['name']} ({meta['label']})" for meta in POLLUTANT_META.values()
]
_OPTION_TO_POLLUTANT: dict[str, Pollutant] = {
    f"{meta['name']} ({meta['label']})": p for p, meta in POLLUTANT_META.items()
}

# --- Session state init ---
if "selected_city" not in st.session_state:
    st.session_state.selected_city = CITIES[0]
if "selected_range_key" not in st.session_state:
    st.session_state.selected_range_key = DEFAULT_RANGE_KEY


# --- Title ---
st.title("Real-time air quality monitoring for UK cities")

# --- Description ---
("Monitor air pollution levels across major UK cities using live data from "
 "the OpenAQ network. Select a city, explore pollutant concentrations over "
 "the last 48 hours, compare readings against WHO guidelines, and locate "
 "nearby monitoring stations on an interactive map.")


# --- City + range + refresh (top row) ---
st.caption(
    "Select a city and time range, then click 'Refresh data' to fetch the latest measurements. "
    "Cached results are reused when you switch back."
)
col_city, col_range, col_btn = st.columns([3, 2, 1])
with col_city:
    selected_city = st.selectbox(
        "City",
        options=CITIES,
        index=CITIES.index(st.session_state.selected_city),
        label_visibility="collapsed",
    )
with col_range:
    range_options = list(TIME_RANGES.keys())
    selected_range_key = st.selectbox(
        "Range",
        options=range_options,
        index=range_options.index(st.session_state.selected_range_key),
        label_visibility="collapsed",
    )
with col_btn:
    refresh = st.button("Refresh data", use_container_width=True)


# --- Resolve fetch via shared expiring cache ---
selection_changed = (
    selected_city != st.session_state.selected_city
    or selected_range_key != st.session_state.selected_range_key
)
st.session_state.selected_city = selected_city
st.session_state.selected_range_key = selected_range_key

if selection_changed:
    st.session_state.chat_history = []

generations, gen_lock = get_generation_store()
cache_key = (selected_city, selected_range_key)
generation = get_generation(generations, gen_lock, cache_key)

fetch_error: str | None = None
entry: dict | None = None

try:
    call_started_at = datetime.now(timezone.utc)
    with st.spinner(
        f"Fetching {selected_range_key.lower()} for {selected_city} and generating analysis..."
    ):
        entry = fetch_and_analyse_cached(selected_city, selected_range_key, generation)

    if refresh:
        data_fetched_at = entry["data"].fetched_at
        if data_fetched_at >= call_started_at:
            # Cache had expired or was empty; fresh data was just fetched above.
            st.session_state.chat_history = []
        else:
            new_generation, bumped = bump_generation(
                generations,
                gen_lock,
                cache_key,
                fetched_at=data_fetched_at,
                now=call_started_at,
            )
            if bumped:
                st.session_state.chat_history = []
                with st.spinner(f"Refreshing {selected_city}..."):
                    entry = fetch_and_analyse_cached(
                        selected_city, selected_range_key, new_generation
                    )
            else:
                st.toast("Data was just updated — please wait a minute before refreshing again.")
except Exception as exc:
    fetch_error = str(exc)

# --- Main content ---
if fetch_error:
    error_msg = fetch_error
    if "rate limit" in error_msg.lower() or "429" in error_msg:
        st.warning("⏳ API rate limit reached. Please wait a moment and try again.")
    elif "401" in error_msg or "unauthorized" in error_msg.lower():
        st.error("🔑 API authentication failed. Check your `OPENAQ_API_KEY` in `.env`.")
    elif "timeout" in error_msg.lower():
        st.warning("⏱️ Request timed out. The API may be slow — try again shortly.")
    else:
        st.error(f"Failed to fetch data: {error_msg}")
else:
    if entry is None or entry["data"] is None:
        st.info("Loading...")
    else:
        data = entry["data"]
        analysis = entry["analysis"]
        partial_warning = (
            f"Data incomplete: {data.skipped_sensors} of {data.total_sensors} sensors "
            "could not be fetched (rate limit or API errors). "
            "Figures below may under-represent some stations."
        )
        if not data.stations:
            if data.is_partial:
                st.warning(partial_warning)
            st.warning(
                f"No monitoring stations with data found near {data.city} "
                f"for {selected_range_key.lower()}. Try another city or a different range."
            )
        else:
            freshness = format_freshness(data.fetched_at)
            st.info(
                f"Found **{len(data.stations)}** station(s) with "
                f"**{len(data.all_measurements)}** measurements over **{selected_range_key.lower()}**. "
                f"{freshness}"
            )
            if data.is_partial:
                st.warning(partial_warning)
            st.divider()
            st.caption("Select a pollutant below to view charts and station map.")
            # --- Pollutant selector (below info) ---
            selected_label = st.selectbox(
                "Pollutant",
                options=_ALL_POLLUTANT_OPTIONS,
                index=0,
                label_visibility="collapsed",
            )
            selected_pollutant = _OPTION_TO_POLLUTANT[selected_label]
            st.markdown(POLLUTANT_META[selected_pollutant]["description"])

            render_charts(data, selected_pollutant, range_label=selected_range_key)

            # --- LLM Analysis ---
            if analysis:
                st.divider()
                st.subheader("AI Analysis")
                st.markdown(analysis)

            # --- Chat interface ---
            render_chat(data, analysis)
