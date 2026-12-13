"""Streamlit view for uploading and scrubbing a tennis clip."""

import math
from pathlib import Path

import cv2
import streamlit as st

from courtvision.video_io import VideoReadError, get_frame, open_video, save_upload

MAX_CLIP_MB = 50
RECOMMENDED_CLIP_MB = 40
MAX_CLIP_SECONDS = 30


def clamp_frame(value, frame_count: int) -> int:
    """Clamp a frame value into the current clip's valid frame range."""
    if frame_count <= 1:
        return 0
    try:
        frame = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return min(max(frame, 0), frame_count - 1)


def time_to_frame(seconds, fps: float, frame_count: int) -> int:
    """Convert seconds to the nearest valid frame, clamping to the clip."""
    if frame_count <= 1:
        return 0
    try:
        time_value = float(seconds)
        frame_rate = float(fps)
    except (TypeError, ValueError, OverflowError):
        return 0
    if (
        not math.isfinite(time_value)
        or not math.isfinite(frame_rate)
        or frame_rate <= 0
    ):
        return 0

    frame_value = time_value * frame_rate
    if not math.isfinite(frame_value):
        return 0 if frame_value < 0 else frame_count - 1
    nearest_frame = math.floor(frame_value + 0.5 + 1e-12)
    return clamp_frame(nearest_frame, frame_count)


def _frame_time(frame_index: int, fps: float) -> float:
    try:
        frame_rate = float(fps)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        return 0.0
    return round(frame_index / frame_rate, 2)


def _sync_frame_widgets(frame_index, frame_count: int, fps: float) -> None:
    frame_index = clamp_frame(frame_index, frame_count)
    st.session_state["frame_scrubber"] = frame_index
    st.session_state["frame_jump"] = frame_index
    st.session_state["time_jump"] = _frame_time(frame_index, fps)


def _on_scrubber_change(frame_count: int, fps: float) -> None:
    frame_index = clamp_frame(
        st.session_state["frame_scrubber"],
        frame_count,
    )
    st.session_state["frame_jump"] = frame_index
    st.session_state["time_jump"] = _frame_time(frame_index, fps)


def _on_frame_jump(frame_count: int, fps: float) -> None:
    _sync_frame_widgets(
        st.session_state["frame_jump"],
        frame_count,
        fps,
    )


def _on_time_jump(frame_count: int, fps: float) -> None:
    frame_index = time_to_frame(
        st.session_state["time_jump"],
        fps,
        frame_count,
    )
    _sync_frame_widgets(frame_index, frame_count, fps)


def _step_frame(delta: int, frame_count: int, fps: float) -> None:
    current_frame = clamp_frame(
        st.session_state["frame_scrubber"],
        frame_count,
    )
    _sync_frame_widgets(current_frame + delta, frame_count, fps)


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_get_frame(path: str, frame_index: int):
    return get_frame(path, frame_index)


def render_upload_and_scrubber():
    """Render the clip uploader, metadata, and selected frame."""
    st.markdown(
        f"Upload a **short** `.mp4` clip (**{RECOMMENDED_CLIP_MB} MB or less recommended**, "
        f"with a {MAX_CLIP_MB} MB upload limit) "
        "from a tennis rally. Longer or heavier files may fail to upload."
    )

    uploaded_clip = st.file_uploader(
        "Tennis clip",
        type=["mp4"],
        help=(
            f"MP4 only. Keep clips under {RECOMMENDED_CLIP_MB} MB for best results. "
            f"The upload limit is {MAX_CLIP_MB} MB."
        ),
    )

    if uploaded_clip is None:
        st.info("No clip yet. Use the uploader above to add an `.mp4` file.")
        saved_path = st.session_state.pop("video_path", None)
        if saved_path:
            Path(saved_path).unlink(missing_ok=True)
        st.session_state.pop("video_metadata", None)
        st.session_state.pop("upload_signature", None)
        st.session_state.pop("detections_df", None)
        st.session_state.pop("detections_frames_processed", None)
        return None, None, None, None, None

    size_mb = uploaded_clip.size / (1024 * 1024)
    st.success(f"Loaded **{uploaded_clip.name}** ({size_mb:.1f} MB).")

    upload_signature = (
        getattr(uploaded_clip, "file_id", None),
        uploaded_clip.name,
        uploaded_clip.size,
    )
    if st.session_state.get("upload_signature") != upload_signature:
        saved_path = st.session_state.pop("video_path", None)
        if saved_path:
            Path(saved_path).unlink(missing_ok=True)
        st.session_state.pop("video_metadata", None)
        st.session_state.pop("upload_signature", None)
        st.session_state.pop("frame_scrubber", None)
        st.session_state.pop("frame_jump", None)
        st.session_state.pop("time_jump", None)
        st.session_state.pop("detections_df", None)
        st.session_state.pop("detections_frames_processed", None)

        try:
            with save_upload(uploaded_clip, delete_on_exit=False) as clip_path:
                capture, metadata = open_video(clip_path)
                capture.release()
        except VideoReadError as error:
            st.error(str(error))
        else:
            st.session_state["video_path"] = str(clip_path)
            st.session_state["video_metadata"] = metadata
            st.session_state["upload_signature"] = upload_signature

    video_path = st.session_state.get("video_path")
    metadata = st.session_state.get("video_metadata")
    if video_path is None or metadata is None:
        return video_path, metadata, None, None, uploaded_clip

    st.subheader("Video details")
    fps_column, resolution_column, duration_column, frames_column = st.columns(4)
    fps_column.metric("Frame rate", f"{metadata.fps:.2f} fps")
    resolution_column.metric("Resolution", f"{metadata.width} × {metadata.height}")
    duration_column.metric("Duration", f"{metadata.duration_sec:.2f} sec")
    frames_column.metric("Total frames", f"{metadata.frame_count:,}")

    if metadata.duration_sec > MAX_CLIP_SECONDS:
        st.warning(
            f"This clip is longer than {MAX_CLIP_SECONDS} seconds. "
            "Longer clips may take more time and memory to process."
        )
    if size_mb > RECOMMENDED_CLIP_MB:
        st.warning(
            f"This file is larger than the recommended {RECOMMENDED_CLIP_MB} MB "
            "for Streamlit Community Cloud and may use more memory."
        )
    if metadata.fps < 30:
        st.info(
            "This clip is below 30 fps. Fast ball movement may be harder to analyze."
        )

    last_frame = metadata.frame_count - 1
    if "frame_scrubber" not in st.session_state:
        st.session_state["frame_scrubber"] = 0
    if "frame_jump" not in st.session_state:
        st.session_state["frame_jump"] = clamp_frame(
            st.session_state["frame_scrubber"],
            metadata.frame_count,
        )
    if "time_jump" not in st.session_state:
        st.session_state["time_jump"] = _frame_time(
            st.session_state["frame_scrubber"],
            metadata.fps,
        )

    jump_columns = st.columns([1, 1, 2.5, 1.4, 1, 1, 2.5])
    jump_columns[0].button(
        "-10",
        key="frame_prev10",
        on_click=_step_frame,
        args=(-10, metadata.frame_count, metadata.fps),
    )
    jump_columns[1].button(
        "-1",
        key="frame_prev1",
        on_click=_step_frame,
        args=(-1, metadata.frame_count, metadata.fps),
    )
    jump_columns[2].number_input(
        "Go to frame",
        min_value=0,
        max_value=last_frame,
        step=1,
        key="frame_jump",
        on_change=_on_frame_jump,
        args=(metadata.frame_count, metadata.fps),
    )
    jump_columns[3].caption(
        f"{_frame_time(st.session_state['frame_scrubber'], metadata.fps):.2f} sec"
    )
    jump_columns[4].button(
        "+1",
        key="frame_next1",
        on_click=_step_frame,
        args=(1, metadata.frame_count, metadata.fps),
    )
    jump_columns[5].button(
        "+10",
        key="frame_next10",
        on_click=_step_frame,
        args=(10, metadata.frame_count, metadata.fps),
    )
    jump_columns[6].number_input(
        "Go to time (s)",
        step=0.1,
        key="time_jump",
        on_change=_on_time_jump,
        args=(metadata.frame_count, metadata.fps),
    )

    st.slider(
        "Frame number",
        min_value=0,
        max_value=last_frame,
        key="frame_scrubber",
        on_change=_on_scrubber_change,
        args=(metadata.frame_count, metadata.fps),
    )
    frame_index = st.session_state["frame_scrubber"]
    try:
        frame_bgr = _cached_get_frame(video_path, frame_index)
    except VideoReadError as error:
        st.error(str(error))
        return video_path, metadata, frame_index, None, uploaded_clip

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_column, details_column = st.columns([3, 1])
    frame_column.image(frame_rgb, use_container_width=True)
    details_column.metric("Frame", f"{frame_index:,}")
    details_column.metric("Timestamp", f"{frame_index / metadata.fps:.2f} sec")

    return video_path, metadata, frame_index, frame_bgr, uploaded_clip
