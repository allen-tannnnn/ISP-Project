"""CourtVision AI Streamlit entry point.

Future responsibility: launch the web UI, accept a tennis match clip,
and orchestrate calibration, detection, tracking, bounce, speed, line
calling, and heatmap modules into a single interactive workflow.
"""

import streamlit as st

from courtvision.ui.ball_ui import render_ball_test
from courtvision.ui.calibration_ui import render_calibration
from courtvision.ui.click_test import render_click_test
from courtvision.ui.detection_ui import (
    render_detection_test,
)
from courtvision.ui.analysis_ui import render_analyze_clip
from courtvision.ui.upload_ui import render_upload_and_scrubber
from courtvision.ui.bounce_ui import render_bounce_map
from courtvision.ui.heatmap_ui import render_heatmap_section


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
        render_click_test(frame_bgr, homography)

        render_detection_test(
            frame_bgr,
            frame_index,
            st.session_state.get("calibration_homography"),
        )
    render_ball_test(frame_bgr, frame_index)

    if homography is not None:
        render_analyze_clip(video_path, homography)

if uploaded_clip is not None:
    uploaded_clip.seek(0)
    st.video(uploaded_clip)

render_heatmap_section()


render_bounce_map()
