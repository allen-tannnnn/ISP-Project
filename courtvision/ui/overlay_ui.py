"""Streamlit controls for rendering annotated overlay videos."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from courtvision.ball_tracking import (
    bounces_to_court,
    detect_bounces,
    validated_ball_track,
)
from courtvision.overlay import render_overlay, validate_pose_df, validate_strokes
from courtvision.video_io import VideoReadError, open_video

_BALL_COLUMNS = {
    "frame_index",
    "time_sec",
    "detected",
    "center_x_px",
    "center_y_px",
}
_OVERLAY_OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "overlay.mp4"


def _read_ball_detections(uploaded_file) -> tuple[pd.DataFrame, str]:
    content = uploaded_file.getvalue()
    signature = hashlib.sha256(content).hexdigest()
    cached_detections = st.session_state.get("overlay_ball_detections")
    if (
        cached_detections is not None
        and st.session_state.get("overlay_ball_detections_signature") == signature
    ):
        return cached_detections, signature

    try:
        detections = pd.read_csv(io.BytesIO(content))
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as error:
        raise ValueError(f"Could not read ball detections CSV: {error}") from error

    missing_columns = _BALL_COLUMNS.difference(detections.columns)
    if missing_columns:
        raise ValueError(
            "Ball detections CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    st.session_state["overlay_ball_detections"] = detections
    st.session_state["overlay_ball_detections_signature"] = signature
    return detections, signature


def _read_pose_detections(
    content: bytes,
    signature: str,
) -> pd.DataFrame:
    if st.session_state.get("overlay_pose_csv_signature") == signature:
        cached_error = st.session_state.get("overlay_pose_csv_error")
        if cached_error is not None:
            raise ValueError(cached_error)
        cached_pose_df = st.session_state.get("overlay_pose_df")
        if cached_pose_df is not None:
            return cached_pose_df

    try:
        pose_df = pd.read_csv(io.BytesIO(content))
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as error:
        message = f"Could not read pose CSV: {error}"
        st.session_state.pop("overlay_pose_df", None)
        st.session_state["overlay_pose_csv_signature"] = signature
        st.session_state["overlay_pose_csv_error"] = message
        raise ValueError(message) from error

    try:
        validate_pose_df(pose_df)
    except ValueError as error:
        st.session_state.pop("overlay_pose_df", None)
        st.session_state["overlay_pose_csv_signature"] = signature
        st.session_state["overlay_pose_csv_error"] = str(error)
        raise

    st.session_state["overlay_pose_df"] = pose_df
    st.session_state["overlay_pose_csv_signature"] = signature
    st.session_state.pop("overlay_pose_csv_error", None)
    return pose_df


def _read_strokes(uploaded_file) -> tuple[list[dict[str, object]] | None, str | None]:
    content = uploaded_file.getvalue()
    signature = hashlib.sha256(content).hexdigest()
    if st.session_state.get("overlay_strokes_signature") == signature:
        return (
            st.session_state.get("overlay_strokes"),
            st.session_state.get("overlay_strokes_error"),
        )

    try:
        strokes = validate_strokes(json.loads(content.decode("utf-8-sig")))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        st.session_state.pop("overlay_strokes", None)
        st.session_state["overlay_strokes_error"] = str(error)
    else:
        st.session_state["overlay_strokes"] = strokes
        st.session_state.pop("overlay_strokes_error", None)
    st.session_state["overlay_strokes_signature"] = signature
    return (
        st.session_state.get("overlay_strokes"),
        st.session_state.get("overlay_strokes_error"),
    )


def _get_video_fps(video_path: str) -> tuple[float, float]:
    metadata = st.session_state.get("video_metadata")
    if metadata is not None:
        return float(metadata.fps), float(metadata.duration_sec)

    capture, metadata = open_video(video_path)
    capture.release()
    return float(metadata.fps), float(metadata.duration_sec)


def render_overlay_section(video_path, homography) -> None:
    """Render a configurable annotated clip in the Ball tab."""
    st.subheader("Annotated overlay")
    strokes_file = st.file_uploader(
        "Stroke events JSON", type=["json"], key="overlay_strokes_json"
    )
    st.session_state.setdefault("overlay_show_strokes", False)
    show_strokes = st.checkbox("Show stroke labels", key="overlay_show_strokes")
    strokes = None
    strokes_signature = None
    if strokes_file is not None:
        st.caption(f"Loaded stroke JSON: {strokes_file.name}")
        strokes, strokes_error = _read_strokes(strokes_file)
        strokes_signature = st.session_state.get("overlay_strokes_signature")
        if strokes_error is not None:
            st.error(f"Could not read stroke JSON: {strokes_error}")
    elif show_strokes:
        st.info("Show stroke labels is on, but no stroke JSON is loaded.")

    uploaded_pose_file = st.file_uploader(
        "Pose detections CSV",
        type=["csv"],
        key="overlay_pose_csv",
    )
    pose_content = (
        uploaded_pose_file.getvalue() if uploaded_pose_file is not None else None
    )
    pose_signature = (
        hashlib.sha256(pose_content).hexdigest() if pose_content is not None else None
    )
    previous_pose_signature = st.session_state.get("overlay_pose_widget_signature")
    if pose_signature != previous_pose_signature:
        if pose_signature is not None:
            st.session_state["overlay_show_pose"] = True
        st.session_state["overlay_pose_widget_signature"] = pose_signature
    if "overlay_show_pose" not in st.session_state:
        st.session_state["overlay_show_pose"] = False
    show_pose = st.checkbox(
        "Show pose",
        key="overlay_show_pose",
    )

    pose_df = None
    if pose_content is not None:
        try:
            pose_df = _read_pose_detections(pose_content, pose_signature)
        except ValueError as error:
            st.error(f"Could not prepare pose data: {error}")
    elif show_pose:
        st.info("Show pose is on, but no pose CSV is loaded.")

    uploaded_file = st.session_state.get("load_ball_csv")
    missing_input = False
    if uploaded_file is None:
        st.info("Load a ball detections CSV in the Bounce map to render an overlay.")
        missing_input = True
    if homography is None:
        st.info("Load a court homography before rendering an overlay.")
        missing_input = True
    if video_path is None:
        st.info("Load a video before rendering an overlay.")
        missing_input = True
    if missing_input:
        return

    try:
        fps, duration_s = _get_video_fps(str(video_path))
        detections, csv_signature = _read_ball_detections(uploaded_file)
    except (OSError, RuntimeError, TypeError, ValueError, VideoReadError) as error:
        st.error(f"Could not prepare overlay data: {error}")
        return

    track_signature = (csv_signature, fps)
    ball_track = st.session_state.get("overlay_ball_track")
    if (
        ball_track is None
        or st.session_state.get("overlay_ball_track_signature") != track_signature
    ):
        try:
            ball_track = validated_ball_track(
                detections,
                fps=fps,
            )
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not clean ball track: {error}")
            return
        st.session_state["overlay_ball_track"] = ball_track
        st.session_state["overlay_ball_track_signature"] = track_signature

    bounces = st.session_state.get("bounce_result")
    if bounces is None:
        candidates = st.session_state.get("bounce_candidates")
        if candidates is None:
            try:
                candidates = detect_bounces(ball_track)
            except (KeyError, TypeError, ValueError) as error:
                st.error(f"Could not detect bounces: {error}")
                return
            st.session_state["bounce_candidates"] = candidates
        try:
            bounces = bounces_to_court(candidates, homography)
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not map bounces to the court: {error}")
            return
        st.session_state["bounce_result"] = bounces

    if duration_s <= 0:
        st.error("The loaded video has no valid duration.")
        return
    video_signature = (
        str(Path(video_path).resolve()),
        csv_signature,
        hashlib.sha256(np.asarray(homography, dtype=np.float64).tobytes()).hexdigest(),
    )
    if st.session_state.get("overlay_video_signature") != video_signature:
        for key in ("overlay_start_s", "overlay_end_s", "overlay_result"):
            st.session_state.pop(key, None)
        st.session_state["overlay_video_signature"] = video_signature

    default_end = min(20.0, duration_s)
    start_column, end_column = st.columns(2)
    start_s = start_column.number_input(
        "Start time (seconds)",
        min_value=0.0,
        max_value=duration_s,
        value=0.0,
        step=0.1,
        key="overlay_start_s",
    )
    end_s = end_column.number_input(
        "End time (seconds)",
        min_value=0.0,
        max_value=duration_s,
        value=default_end,
        step=0.1,
        key="overlay_end_s",
    )

    invalid_range = end_s <= start_s
    too_long = end_s - start_s > 60.0
    if invalid_range:
        st.error("End time must be greater than start time.")
    if too_long:
        st.error("Overlay ranges cannot exceed 60 seconds.")

    request_signature = hashlib.sha256(
        f"{video_signature}|{start_s:.6f}|{end_s:.6f}|"
        f"{pose_signature if show_pose else ''}|"
        f"{strokes_signature if show_strokes else ''}".encode("utf-8")
    ).hexdigest()
    if st.button(
        "Render overlay",
        key="overlay_render_button",
        disabled=invalid_range or too_long,
    ):
        progress_bar = st.progress(0.0)

        def update_progress(done: int, total: int) -> None:
            progress_bar.progress(done / total if total else 0.0)

        try:
            result = render_overlay(
                video_path,
                _OVERLAY_OUTPUT_PATH,
                ball_df=ball_track,
                players_df=st.session_state.get("detections_df"),
                bounces_df=bounces,
                start_s=start_s,
                end_s=end_s,
                pose_df=pose_df if show_pose else None,
                strokes=strokes if show_strokes else None,
                progress_callback=update_progress,
                raw_detections_df=detections,
                homography=homography,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            st.session_state.pop("overlay_result", None)
            st.error(f"Could not render overlay: {error}")
            return

        st.session_state["overlay_result"] = result["out_path"]
        st.session_state["overlay_result_signature"] = request_signature
        if result["warning"]:
            st.warning(result["warning"])

    overlay_path = st.session_state.get("overlay_result")
    if overlay_path is not None and Path(overlay_path).is_file():
        st.video(overlay_path)
        st.download_button(
            "Download overlay video",
            data=Path(overlay_path).read_bytes(),
            file_name="courtvision_overlay.mp4",
            mime="video/mp4",
            key="overlay_download_button",
        )
