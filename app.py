"""CourtVision AI Streamlit entry point.

Future responsibility: launch the web UI, accept a tennis match clip,
and orchestrate calibration, detection, tracking, bounce, speed, line
calling, and heatmap modules into a single interactive workflow.
"""

import streamlit as st

from courtvision.ui.analysis_ui import render_analyze_clip
from courtvision.ui.ball_ui import render_ball_test
from courtvision.ui.bounce_ui import render_bounce_map
from courtvision.ui.calibration_ui import render_calibration
from courtvision.ui.click_test import render_click_test
from courtvision.ui.detection_ui import (
    render_detection_test,
)
from courtvision.ui.heatmap_ui import render_heatmap_section
from courtvision.ui.overlay_ui import render_overlay_section
from courtvision.ui.pipeline_ui import render_pipeline_ui
from courtvision.ui.pose_ui import render_pose_test
from courtvision.ui.stroke_ui import render_stroke_dashboard
from courtvision.ui.upload_ui import render_upload_and_scrubber

st.set_page_config(
    page_title="CourtVision AI",
    layout="wide",
)

with st.sidebar:
    st.title("CourtVision AI")
    st.caption("Tennis video analysis")

st.title("CourtVision AI")
st.caption(
    "Workflow: upload video, calibrate the court, click Process, then view results."
)

video_path = metadata = frame_index = frame_bgr = uploaded_clip = None
homography = None

upload_tab, calibrate_tab, process_tab, advanced_tab, developer_tools_tab = st.tabs(
    [
        "1. Upload video",
        "2. Calibrate court",
        "3. Process & results",
        "Advanced analysis",
        "Developer tools",
    ]
)

with upload_tab:
    video_path, metadata, frame_index, frame_bgr, uploaded_clip = (
        render_upload_and_scrubber()
    )
    if uploaded_clip is not None:
        uploaded_clip.seek(0)
        st.video(uploaded_clip)

with calibrate_tab:
    if frame_bgr is not None:
        homography = render_calibration(
            video_path, frame_index, frame_bgr, uploaded_clip
        )
    else:
        st.info("Upload a clip first")

with process_tab:
    render_pipeline_ui(
        video_path,
        homography,
        metadata,
        uploaded_clip.name if uploaded_clip is not None else None,
    )

with advanced_tab:
    st.caption(
        "These tools run separately. Use Process for the one-button saved-job workflow."
    )
    if homography is not None:
        render_analyze_clip(video_path, homography)
    else:
        st.info("Calibrate first")
    render_heatmap_section()

    if frame_bgr is not None:
        render_ball_test(frame_bgr, frame_index)
    else:
        st.info("Upload a clip first")
    render_bounce_map()
    render_overlay_section(video_path, homography)
    render_stroke_dashboard(video_path)

with developer_tools_tab:
    if homography is not None:
        render_click_test(frame_bgr, homography)
        render_detection_test(
            frame_bgr,
            frame_index,
            st.session_state.get("calibration_homography"),
        )
    else:
        st.info("Calibrate first")

    if frame_bgr is not None:
        upload_signature = st.session_state.get("upload_signature")
        if st.session_state.get("pose_clip_signature") != upload_signature:
            st.session_state.pop("pose_result", None)
            st.session_state["pose_clip_signature"] = upload_signature
        render_pose_test(frame_bgr, frame_index)
