"""Streamlit view for analyzing a full uploaded clip."""

import streamlit as st

from courtvision.detection import process_pose_video
from courtvision.ui.pose_ui import _cached_pose_detector
from courtvision.video_io import VideoReadError


def render_analyze_clip(video_path, homography):
    """Render full-clip analysis controls and results."""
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
                st.session_state["detections_df"] = process_pose_video(
                    video_path,
                    homography,
                    _cached_pose_detector("yolov8n-pose.pt"),
                    step=frame_step,
                    max_per_side=1 if match_type == "Singles" else 2,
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
