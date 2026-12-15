"""Streamlit view for precomputed stroke events."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

STROKES_DIRECTORY = Path(__file__).resolve().parents[2] / "data"
DISPLAY_COLUMNS = (
    "timestamp_sec",
    "stroke",
    "conf",
    "start_frame",
    "end_frame",
)


@st.cache_data(show_spinner=False)
def load_strokes(
    video_path: str | Path | None,
    uploaded_name: str | None = None,
) -> list[dict[str, object]]:
    """Load stroke events for a clip, reporting unavailable or invalid data."""
    if video_path is None or not str(video_path).strip():
        st.info("Load a video clip to view its stroke events.")
        return []

    video_stem = Path(str(video_path)).stem
    strokes_path = STROKES_DIRECTORY / f"{video_stem}_strokes.json"
    if not strokes_path.is_file() and uploaded_name:
        uploaded_stem = Path(uploaded_name).stem
        uploaded_strokes_path = STROKES_DIRECTORY / f"{uploaded_stem}_strokes.json"
        if uploaded_strokes_path.is_file():
            video_stem = uploaded_stem
            strokes_path = uploaded_strokes_path

    try:
        contents = strokes_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        st.info(f"Stroke data is not available for '{video_stem}'.")
        return []
    except (OSError, UnicodeDecodeError) as error:
        st.info(f"Could not read stroke data for '{video_stem}': {error}")
        return []

    if not contents.strip():
        st.info(f"Stroke data for '{video_stem}' is empty.")
        return []

    try:
        strokes = json.loads(contents)
    except json.JSONDecodeError as error:
        st.info(f"Could not parse stroke data for '{video_stem}': {error}")
        return []

    if not isinstance(strokes, list) or any(
        not isinstance(stroke, dict) for stroke in strokes
    ):
        st.info(
            f"Stroke data for '{video_stem}' is invalid; "
            "expected a JSON list of stroke objects."
        )
        return []
    if not strokes:
        st.info(f"No stroke events were found for '{video_stem}'.")
    return strokes


def render_stroke_dashboard(video_path: str | Path | None) -> None:
    """Render stroke totals, class counts, and the event table."""
    upload_signature = st.session_state.get("upload_signature")
    uploaded_name = (
        upload_signature[1]
        if isinstance(upload_signature, (tuple, list))
        and len(upload_signature) > 1
        and isinstance(upload_signature[1], str)
        else None
    )
    strokes = load_strokes(video_path, uploaded_name)
    counts = {"forehand": 0, "backhand": 0, "serve": 0}
    for event in strokes:
        stroke = event.get("stroke")
        if isinstance(stroke, str):
            stroke_name = stroke.strip().lower()
            if stroke_name in counts:
                counts[stroke_name] += 1

    st.subheader("Stroke summary")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Total Detected Strokes", len(strokes))
    metric_columns[1].metric("Forehand", counts["forehand"])
    metric_columns[2].metric("Backhand", counts["backhand"])
    metric_columns[3].metric("Serve", counts["serve"])

    chart_data = pd.DataFrame(
        {
            "Count": [
                counts["forehand"],
                counts["backhand"],
                counts["serve"],
            ]
        },
        index=("Forehand", "Backhand", "Serve"),
    )
    st.bar_chart(chart_data)

    table_data = pd.DataFrame(
        [
            {column: event.get(column, "") for column in DISPLAY_COLUMNS}
            for event in strokes
        ],
        columns=DISPLAY_COLUMNS,
    )
    st.dataframe(table_data, use_container_width=True)
