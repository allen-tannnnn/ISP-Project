"""Ball detection test UI."""

from pathlib import Path

import cv2
import streamlit as st

from courtvision.detection import BallDetector

_BALL_MODEL_PATH = "models/best.pt"


@st.cache_resource(show_spinner=False)
def _cached_ball_detector(model_path: str) -> BallDetector:
    return BallDetector(model_path=model_path)


def render_ball_test(frame_bgr, frame_index: int) -> None:
    """Render the ball detection test and its result for one frame."""
    st.subheader("Ball detection test")
    confidence = st.slider(
        "Confidence",
        min_value=0.05,
        max_value=0.7,
        value=0.15,
        step=0.05,
        key="ball_test_confidence",
    )
    image_size = st.slider(
        "Image size",
        min_value=640,
        max_value=1280,
        value=1280,
        step=320,
        key="ball_test_imgsz",
    )

    model_path = _BALL_MODEL_PATH
    if not Path(model_path).is_file():
        st.warning(
            "Ball model not found at models/best.pt. "
            "Ball detection runs locally."
        )
        return

    if st.button(
        "Detect ball on this frame",
        key="detect_ball_on_frame",
    ):
        st.session_state.pop("ball_detection_result", None)
        try:
            with st.spinner("Running ball detection..."):
                detection = _cached_ball_detector(model_path).detect_ball(
                    frame_bgr,
                    conf=confidence,
                    imgsz=image_size,
                )
        except RuntimeError as error:
            if not Path(model_path).is_file():
                st.warning(
                    "Ball model not found at models/best.pt. "
                    "Ball detection runs locally."
                )
            else:
                st.error(f"Ball detection failed: {error}")
            return

        detection_frame = frame_bgr.copy()
        if detection is not None:
            x1, y1, x2, y2 = (round(value) for value in detection["bbox"])
            cv2.rectangle(
                detection_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                detection_frame,
                f"{detection['confidence']:.2f}",
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        st.session_state["ball_detection_result"] = {
            "detection": detection,
            "detection_frame": detection_frame,
            "frame_index": frame_index,
        }

    result = st.session_state.get("ball_detection_result")
    if result is None or result["frame_index"] != frame_index:
        return
    if result["detection"] is None:
        st.write("No ball found")
    st.image(
        cv2.cvtColor(result["detection_frame"], cv2.COLOR_BGR2RGB),
        use_container_width=True,
    )
