"""Streamlit view for mapping ball bounce candidates onto the court."""

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from courtvision.analysis import HEATMAP_MARGIN_X_FT, HEATMAP_MARGIN_Y_FT
from courtvision.ball_tracking import (
    bounces_to_court,
    clean_ball_track,
    detect_bounces,
)
from courtvision.calibration import draw_top_down_court


_REQUIRED_COLUMNS = {
    "frame_index",
    "time_sec",
    "detected",
    "center_x_px",
    "center_y_px",
}
_RESULT_SIGNATURE_KEY = "bounce_result_signature"


def _result_signature(upload, homography: np.ndarray) -> tuple[str, str, str]:
    csv_digest = hashlib.sha256(upload.getvalue()).hexdigest()
    matrix = np.asarray(homography, dtype=np.float64)
    homography_digest = hashlib.sha256(matrix.tobytes()).hexdigest()
    return upload.name, csv_digest, homography_digest


def render_bounce_map() -> None:
    """Render uploaded bounce candidates in the calibrated court view."""
    st.subheader("Bounce map")
    homography = st.session_state.get("calibration_homography")
    if homography is None:
        st.info("Calibrate the court before loading ball detections.")
        return

    uploaded_file = st.file_uploader(
        "Load ball detections CSV",
        type=["csv"],
        key="load_ball_csv",
    )
    if uploaded_file is None:
        st.session_state.pop("bounce_result", None)
        st.session_state.pop(_RESULT_SIGNATURE_KEY, None)
        return

    signature = _result_signature(uploaded_file, homography)
    if st.session_state.get(_RESULT_SIGNATURE_KEY) != signature:
        st.session_state.pop("bounce_result", None)
        st.session_state.pop(_RESULT_SIGNATURE_KEY, None)
        try:
            uploaded_file.seek(0)
            detections = pd.read_csv(uploaded_file)
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as error:
            st.error(f"Could not read ball detections CSV: {error}")
            return

        missing_columns = _REQUIRED_COLUMNS.difference(detections.columns)
        if missing_columns:
            st.error(
                "Ball detections CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
            return

        frame_indices = pd.to_numeric(
            detections["frame_index"],
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan)
        times = pd.to_numeric(
            detections["time_sec"],
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan)
        valid_fps_rows = np.isfinite(frame_indices) & np.isfinite(times) & (times > 0)
        fps_values = frame_indices[valid_fps_rows] / times[valid_fps_rows]
        fps_values = fps_values[np.isfinite(fps_values) & (fps_values > 0)]
        fps = float(np.median(fps_values)) if fps_values.size else 60.0

        try:
            cleaned = clean_ball_track(detections, fps=fps)
            candidates = detect_bounces(cleaned)
            result = bounces_to_court(candidates, homography)
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not map ball bounces: {error}")
            return

        st.session_state["bounce_result"] = result
        st.session_state[_RESULT_SIGNATURE_KEY] = signature

    bounces = st.session_state.get("bounce_result")
    if bounces is None:
        return

    show_offcourt = st.checkbox(
        "Show off-court candidates",
        value=False,
        key="show_offcourt_bounces",
    )
    if show_offcourt:
        within_diagram = (
            (bounces["court_x_ft"] >= -HEATMAP_MARGIN_X_FT)
            & (bounces["court_x_ft"] <= 36.0 + HEATMAP_MARGIN_X_FT)
            & (bounces["court_y_ft"] >= -HEATMAP_MARGIN_Y_FT)
            & (bounces["court_y_ft"] <= 78.0 + HEATMAP_MARGIN_Y_FT)
        )
        plotted_bounces = bounces.loc[within_diagram]
    else:
        plotted_bounces = bounces.loc[bounces["on_court"]]

    points = plotted_bounces[["court_x_ft", "court_y_ft"]].to_numpy(dtype=float)
    court_image = draw_top_down_court(
        points,
        margin_x_ft=HEATMAP_MARGIN_X_FT,
        margin_y_ft=HEATMAP_MARGIN_Y_FT,
    )
    st.image(court_image, use_container_width=True)

    total_candidates = len(bounces)
    on_court_count = int(bounces["on_court"].sum())
    metric_columns = st.columns(3)
    metric_columns[0].metric("Total candidates", f"{total_candidates:,}")
    metric_columns[1].metric("On court", f"{on_court_count:,}")
    metric_columns[2].metric(
        "Off court",
        f"{total_candidates - on_court_count:,}",
    )

    bounce_table = bounces[
        ["time_sec", "court_x_ft", "court_y_ft", "on_court"]
    ].rename(
        columns={
            "time_sec": "Time (s)",
            "court_x_ft": "Court x (ft)",
            "court_y_ft": "Court y (ft)",
            "on_court": "On court",
        }
    )
    st.dataframe(bounce_table, use_container_width=True)
    st.caption(
        "Bounces near the baseline lines are not yet classified in or out; "
        "accuracy is a few inches at best."
    )
