"""Streamlit view for mapping ball bounce candidates onto the court."""

import hashlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from courtvision.analysis import HEATMAP_MARGIN_X_FT, HEATMAP_MARGIN_Y_FT
from courtvision.ball_tracking import (
    bounces_to_court,
    clean_ball_track,
    detect_bounces,
    estimate_speeds,
)
from courtvision.calibration import court_to_diagram, draw_top_down_court

_REQUIRED_COLUMNS = {
    "frame_index",
    "time_sec",
    "detected",
    "center_x_px",
    "center_y_px",
}
_RESULT_SIGNATURE_KEY = "bounce_result_signature"
_CANDIDATES_KEY = "bounce_candidates"
_RESULT_SETTINGS_KEY = "bounce_result_settings"


def _result_signature(upload, homography: np.ndarray) -> tuple[str, str, str]:
    csv_digest = hashlib.sha256(upload.getvalue()).hexdigest()
    matrix = np.asarray(homography, dtype=np.float64)
    homography_digest = hashlib.sha256(matrix.tobytes()).hexdigest()
    return upload.name, csv_digest, homography_digest


def _prepare_bounce_data(
    detections: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_columns = _REQUIRED_COLUMNS.difference(detections.columns)
    if missing_columns:
        raise ValueError(
            "Ball detections CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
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
    cleaned = clean_ball_track(detections, fps=fps)
    return cleaned, detect_bounces(cleaned)


def _detect_bounce_candidates(detections: pd.DataFrame) -> pd.DataFrame:
    _, candidates = _prepare_bounce_data(detections)
    return candidates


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
        st.session_state.pop(_CANDIDATES_KEY, None)
        st.session_state.pop(_RESULT_SIGNATURE_KEY, None)
        st.session_state.pop(_RESULT_SETTINGS_KEY, None)
        return

    court_type_label = st.selectbox(
        "Court type",
        ("Singles", "Doubles"),
        key="bounce_court_type",
    )
    court_type = court_type_label.lower()
    band_ft = st.slider(
        "Close-call band (ft)",
        min_value=0.25,
        max_value=3.0,
        value=1.0,
        step=0.25,
        key="bounce_band_ft",
    )

    signature = _result_signature(uploaded_file, homography)
    if st.session_state.get(_RESULT_SIGNATURE_KEY) != signature:
        st.session_state.pop(_CANDIDATES_KEY, None)
        st.session_state.pop("bounce_result", None)
        st.session_state.pop(_RESULT_SETTINGS_KEY, None)
        st.session_state.pop(_RESULT_SIGNATURE_KEY, None)

    if _CANDIDATES_KEY not in st.session_state:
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

        try:
            candidates = _detect_bounce_candidates(detections)
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not detect ball bounces: {error}")
            return

        st.session_state[_CANDIDATES_KEY] = candidates
        st.session_state[_RESULT_SIGNATURE_KEY] = signature

    candidates = st.session_state[_CANDIDATES_KEY]
    result_settings = (court_type, band_ft)
    if (
        "bounce_result" not in st.session_state
        or st.session_state.get(_RESULT_SETTINGS_KEY) != result_settings
    ):
        try:
            result = bounces_to_court(
                candidates,
                homography,
                court_type=court_type,
                band_ft=band_ft,
            )
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not map ball bounces: {error}")
            return
        st.session_state["bounce_result"] = result
        st.session_state[_RESULT_SETTINGS_KEY] = result_settings

    bounces = st.session_state.get("bounce_result")
    if bounces is None:
        return

    _render_bounce_results(bounces)


def _render_bounce_results(
    bounces: pd.DataFrame,
    *,
    key_prefix: str = "",
) -> None:
    show_offcourt = st.checkbox(
        "Show off-court candidates",
        value=False,
        key=f"{key_prefix}show_offcourt_bounces",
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
    calls = plotted_bounces["call"].to_numpy()
    court_image = draw_top_down_court(
        None,
        margin_x_ft=HEATMAP_MARGIN_X_FT,
        margin_y_ft=HEATMAP_MARGIN_Y_FT,
    )
    diagram_points = court_to_diagram(
        points,
        margin_x_ft=HEATMAP_MARGIN_X_FT,
        margin_y_ft=HEATMAP_MARGIN_Y_FT,
    )
    call_colors = {
        "in": (0, 255, 0),
        "close": (255, 220, 20),
        "out": (255, 0, 0),
    }
    for (court_x, court_y), diagram_point, call in zip(
        points,
        diagram_points,
        calls,
    ):
        if not np.isfinite((court_x, court_y)).all() or not (
            -HEATMAP_MARGIN_X_FT <= court_x <= 36.0 + HEATMAP_MARGIN_X_FT
            and -HEATMAP_MARGIN_Y_FT <= court_y <= 78.0
        ):
            continue
        center = tuple(round(float(value)) for value in diagram_point)
        cv2.circle(court_image, center, 8, (12, 19, 21), thickness=cv2.FILLED)
        cv2.circle(
            court_image,
            center,
            5,
            call_colors[call],
            thickness=cv2.FILLED,
        )
    st.image(court_image, use_container_width=True)

    total_candidates = len(bounces)
    on_court_count = int(bounces["on_court"].sum())
    summary_columns = st.columns(3)
    summary_columns[0].metric("Total candidates", f"{total_candidates:,}")
    summary_columns[1].metric("On court", f"{on_court_count:,}")
    summary_columns[2].metric(
        "Off court",
        f"{total_candidates - on_court_count:,}",
    )
    call_columns = st.columns(3)
    call_columns[0].metric("In", f"{int((bounces['call'] == 'in').sum()):,}")
    call_columns[1].metric("Close", f"{int((bounces['call'] == 'close').sum()):,}")
    call_columns[2].metric("Out", f"{int((bounces['call'] == 'out').sum()):,}")

    bounce_table = bounces[
        [
            "time_sec",
            "court_x_ft",
            "court_y_ft",
            "on_court",
            "call",
            "distance_to_line_ft",
        ]
    ].rename(
        columns={
            "time_sec": "Time (s)",
            "court_x_ft": "Court x (ft)",
            "court_y_ft": "Court y (ft)",
            "on_court": "On court",
            "call": "Call",
            "distance_to_line_ft": "Distance to line (ft)",
        }
    )
    st.dataframe(bounce_table, use_container_width=True)
    st.caption(
        "Calls are estimates: calibration error is a few inches near the camera "
        "and larger on the far side. Treat close calls as undecided."
    )

    st.subheader("Speed estimates")
    cross_net_only = st.checkbox(
        "Only cross-net shots",
        value=True,
        key=f"{key_prefix}speed_cross_net_only",
    )
    minimum_distance_ft = st.number_input(
        "Minimum distance (ft)",
        min_value=0.0,
        value=20.0,
        step=1.0,
        key=f"{key_prefix}speed_min_distance_ft",
    )
    speed_estimates = estimate_speeds(
        bounces,
        require_opposite_sides=cross_net_only,
        min_distance_ft=minimum_distance_ft,
    )
    pair_counts = speed_estimates.attrs["pair_counts"]
    st.caption(
        f"{pair_counts['excluded']} of {pair_counts['total']} pairs excluded "
        f"(same side: {pair_counts['same_side']}, "
        f"too short: {pair_counts['too_short']}, "
        f"too long in time: {pair_counts['too_long_in_time']}, "
        f"off court: {pair_counts['off_court']})."
    )
    if speed_estimates.empty:
        st.info("No pairs match the current filters.")
    else:
        speed_metrics = st.columns(2)
        speed_metrics[0].metric(
            "Median speed",
            f"{speed_estimates['speed_mph'].median():.1f} mph",
        )
        speed_metrics[1].metric(
            "Max speed",
            f"{speed_estimates['speed_mph'].max():.1f} mph",
        )
    st.dataframe(
        speed_estimates,
        use_container_width=True,
        key=f"{key_prefix}bounce_speed_estimates",
    )
    st.caption(
        "Estimated from the horizontal distance between consecutive bounces. "
        "This ignores the ball's height and slows down after each bounce, so "
        "true speeds are higher."
    )
