"""CourtVision AI Streamlit entry point.

Future responsibility: launch the web UI, accept a tennis match clip,
and orchestrate calibration, detection, tracking, bounce, speed, line
calling, and heatmap modules into a single interactive workflow.
"""

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from courtvision.analysis import (
    HEATMAP_MARGIN_X_FT,
    HEATMAP_MARGIN_Y_FT,
    build_heatmap,
    clean_positions,
    render_heatmap,
)
from courtvision.calibration import (
    draw_top_down_court,
    pixel_to_court,
)
from courtvision.detection import process_video
from courtvision.ui.ball_ui import render_ball_test
from courtvision.ui.calibration_ui import render_calibration
from courtvision.ui.detection_ui import (
    _cached_player_detector,
    render_detection_test,
)
from courtvision.ui.upload_ui import render_upload_and_scrubber
from courtvision.ui.bounce_ui import render_bounce_map
from courtvision.video_io import VideoReadError


st.set_page_config(
    page_title="CourtVision AI",
    layout="wide",
)

with st.sidebar:
    st.title("CourtVision AI")
    st.caption("Tennis video analysis")

st.title("CourtVision AI")
video_path, metadata, frame_index, frame_bgr, uploaded_clip = (
    render_upload_and_scrubber()
)
if frame_bgr is not None:
    homography = render_calibration(
        video_path, frame_index, frame_bgr, uploaded_clip
    )

    if homography is not None:
        st.subheader(
            "Click test: where does a point land on the court?"
        )
        test_points = st.session_state.setdefault(
            "click_test_points", []
        )
        if st.button("Clear test points", key="clear_test_points"):
            test_points.clear()

        test_frame_column, court_column = st.columns(2)
        test_height, test_width = frame_bgr.shape[:2]
        test_display_width = min(test_width, 800)
        test_scale = test_display_width / test_width
        test_display_height = max(1, round(test_height * test_scale))
        if test_display_width == test_width:
            test_display_frame = frame_bgr.copy()
        else:
            test_display_frame = cv2.resize(
                frame_bgr,
                (test_display_width, test_display_height),
                interpolation=cv2.INTER_AREA,
            )

        with test_frame_column:
            test_click = streamlit_image_coordinates(
                cv2.cvtColor(test_display_frame, cv2.COLOR_BGR2RGB),
                width=test_display_width,
                height=test_display_height,
                key="click_test_image",
                cursor="crosshair",
            )
        if isinstance(test_click, dict) and all(
            key in test_click for key in ("x", "y", "unix_time")
        ):
            test_signature = (
                test_click["unix_time"],
                test_click["x"],
                test_click["y"],
            )
            if test_signature != st.session_state.get(
                "click_test_last_click"
            ):
                st.session_state["click_test_last_click"] = test_signature
                original_pixel = (
                    float(test_click["x"]) / test_scale,
                    float(test_click["y"]) / test_scale,
                )
                try:
                    court_point = pixel_to_court(
                        st.session_state["calibration_homography"],
                        original_pixel,
                    )
                except ValueError as error:
                    st.error(str(error))
                else:
                    test_points.append(
                        (float(court_point[0]), float(court_point[1]))
                    )
                    del test_points[:-5]

        with court_column:
            st.image(
                draw_top_down_court(
                    test_points,
                    margin_x_ft=HEATMAP_MARGIN_X_FT,
                    margin_y_ft=HEATMAP_MARGIN_Y_FT,
                ),
                use_container_width=True,
            )
            if test_points:
                point_descriptions = []
                for point_number, (court_x, court_y) in enumerate(
                    test_points,
                    start=1,
                ):
                    description = (
                        f"Point {point_number}: "
                        f"({court_x:.1f}, {court_y:.1f}) ft"
                    )
                    if not (
                        0.0 <= court_x <= 36.0
                        and 0.0 <= court_y <= 78.0
                    ):
                        description += " — off court"
                    point_descriptions.append(description)
                st.caption("\n\n".join(point_descriptions))

        render_detection_test(
            frame_bgr,
            frame_index,
            st.session_state.get("calibration_homography"),
        )
    render_ball_test(frame_bgr, frame_index)

    if homography is not None:
        st.subheader("Analyze full clip")
        frame_step = st.selectbox(
            "Frame step",
            options=(2, 3, 5, 10),
            index=2,
            key="full_clip_frame_step",
        )
        match_type = st.radio(
            "Match type",
            ("Singles", "Doubles"),
            key="full_clip_match_type",
        )
        if st.button("Analyze clip", key="analyze_full_clip"):
            st.session_state.pop("detections_df", None)
            st.session_state.pop("detections_frames_processed", None)
            progress_bar = st.progress(0.0)
            progress_state = {"done": 0}

            def update_progress(done: int, total: int) -> None:
                progress_state["done"] = done
                progress_bar.progress(
                    done / total if total else 0.0
                )

            try:
                with st.spinner("Analyzing full clip..."):
                    st.session_state["detections_df"] = process_video(
                        video_path,
                        st.session_state["calibration_homography"],
                        _cached_player_detector(),
                        step=frame_step,
                        max_players=2 if match_type == "Singles" else 4,
                        progress_callback=update_progress,
                    )
                st.session_state["detections_frames_processed"] = (
                    progress_state["done"]
                )
            except (VideoReadError, RuntimeError, ValueError) as error:
                st.error(f"Full clip analysis failed: {error}")

        detections_df = st.session_state.get("detections_df")
        if detections_df is not None:
            detected_sides = detections_df.groupby("frame_index")[
                "side"
            ].nunique()
            frames_with_both_players = int(
                (detected_sides == 2).sum()
            )
            st.caption(
                f"{len(detections_df):,} detections across "
                f"{st.session_state.get('detections_frames_processed', 0):,} "
                f"frames processed; both players detected in "
                f"{frames_with_both_players:,} frames."
            )
            st.download_button(
                "Download detections (CSV)",
                data=detections_df.to_csv(index=False),
                file_name="courtvision_detections.csv",
                mime="text/csv",
                key="download_detections_csv",
            )

if uploaded_clip is not None:
    uploaded_clip.seek(0)
    st.video(uploaded_clip)

st.subheader("Heatmap")
detections_df = st.session_state.get("detections_df")
if detections_df is None:
    detections_upload = st.file_uploader(
        "Load detections CSV",
        type=["csv"],
        key="load_detections_csv",
    )
    if detections_upload is not None:
        expected_columns = {
            "frame_index",
            "time_sec",
            "side",
            "confidence",
            "foot_x_px",
            "foot_y_px",
            "court_x_ft",
            "court_y_ft",
        }
        try:
            detections_df = pd.read_csv(detections_upload)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read detections CSV: {error}")
            detections_df = None
        if detections_df is not None:
            missing_columns = expected_columns.difference(detections_df.columns)
            if missing_columns:
                st.error(
                    "Detections CSV is missing expected columns: "
                    + ", ".join(sorted(missing_columns))
                )
                detections_df = None

if detections_df is not None:
    side_selection = st.radio(
        "Heatmap side",
        ("Near", "Far", "Both"),
        horizontal=True,
        key="heatmap_side",
    )
    clean_enabled = st.checkbox(
        "Clean outliers and fill short gaps",
        value=True,
        key="heatmap_clean_positions",
    )
    blur_ft = st.slider(
        "Blur (ft)",
        min_value=1,
        max_value=6,
        value=2,
        key="heatmap_blur_ft",
    )
    side_names = {
        "Near": ("near",),
        "Far": ("far",),
        "Both": ("near", "far"),
    }[side_selection]

    video_metadata = st.session_state.get("video_metadata")
    frame_height = getattr(video_metadata, "height", None)
    fps = getattr(video_metadata, "fps", None)
    frame_indices = pd.to_numeric(
        detections_df["frame_index"], errors="coerce"
    ).dropna()
    time_values = pd.to_numeric(
        detections_df["time_sec"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    index_values = pd.to_numeric(
        detections_df["frame_index"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    valid_time = (
        np.isfinite(time_values)
        & (time_values > 0)
        & np.isfinite(index_values)
        & (index_values > 0)
    )
    if fps is None and np.any(valid_time):
        fps = float(np.median(index_values[valid_time] / time_values[valid_time]))
    if fps is None or not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    unique_indices = np.sort(frame_indices.unique())
    frame_differences = np.diff(unique_indices)
    frame_differences = frame_differences[frame_differences > 0]
    frame_step = int(st.session_state.get("full_clip_frame_step", 1))
    if frame_differences.size:
        frame_step = int(np.min(frame_differences))

    rows_removed_as_outliers = 0
    rows_interpolated = 0
    positions_for_heatmap = detections_df
    try:
        if clean_enabled:
            for side_name in side_names:
                side_rows = detections_df.loc[
                    detections_df["side"] == side_name
                ].sort_values("frame_index", kind="stable")
                x_values = pd.to_numeric(side_rows["court_x_ft"], errors="coerce")
                y_values = pd.to_numeric(side_rows["court_y_ft"], errors="coerce")
                median_x = x_values.rolling(7, center=True, min_periods=1).median()
                median_y = y_values.rolling(7, center=True, min_periods=1).median()
                outliers = (
                    ((x_values - median_x).abs() > 12.0)
                    | ((y_values - median_y).abs() > 12.0)
                )
                rows_removed_as_outliers += int(outliers.sum())
            positions_for_heatmap = clean_positions(
                detections_df,
                frame_step=frame_step,
                fps=fps,
                frame_height=frame_height,
            )
            rows_interpolated = int(
                positions_for_heatmap.loc[
                    positions_for_heatmap["side"].isin(side_names),
                    "interpolated",
                ].sum()
            )
        heatmap_data = build_heatmap(
            positions_for_heatmap,
            sides=side_names,
            blur_ft=blur_ft,
        )
        heatmap_image = render_heatmap(
            heatmap_data,
            margin_x_ft=HEATMAP_MARGIN_X_FT,
            margin_y_ft=HEATMAP_MARGIN_Y_FT,
        )
    except (TypeError, ValueError) as error:
        st.error(f"Could not generate heatmap: {error}")
    else:
        selected_positions = positions_for_heatmap.loc[
            positions_for_heatmap["side"].isin(side_names)
        ]
        finite_positions = np.isfinite(
            pd.to_numeric(selected_positions["court_x_ft"], errors="coerce")
        ) & np.isfinite(
            pd.to_numeric(selected_positions["court_y_ft"], errors="coerce")
        )
        rows_used = int(finite_positions.sum())
        heatmap_column, metrics_column = st.columns([3, 1])
        heatmap_column.image(heatmap_image, use_container_width=True)
        metrics_column.metric("Rows used", f"{rows_used:,}")
        metrics_column.metric(
            "Rows removed as outliers",
            f"{rows_removed_as_outliers:,}",
        )
        metrics_column.metric("Rows interpolated", f"{rows_interpolated:,}")
        st.caption("Far-side positions are less precise than near-side ones.")


render_bounce_map()
