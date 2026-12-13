"""Pose detection test UI."""

import cv2
import streamlit as st

from courtvision.detection import (
    POSE_KEYPOINT_NAMES,
    POSE_SKELETON_EDGES,
    PoseDetector,
    classify_pose_players,
)

_POSE_MODEL_NAME = "yolov8n-pose.pt"
_PERSON_COLORS = (
    (255, 80, 40),
    (40, 220, 255),
    (80, 220, 80),
    (220, 80, 220),
    (40, 150, 255),
    (255, 220, 60),
)


@st.cache_resource(show_spinner=False)
def _cached_pose_detector(model_name: str) -> PoseDetector:
    return PoseDetector(model_name=model_name)


def _draw_poses(frame_bgr, people: list[dict]):
    drawn_frame = frame_bgr.copy()
    for person_index, person in enumerate(people):
        color = _PERSON_COLORS[person_index % len(_PERSON_COLORS)]
        keypoints = person["keypoints"]
        for start_name, end_name in POSE_SKELETON_EDGES:
            start = keypoints[start_name]
            end = keypoints[end_name]
            if start[2] > 0.3 and end[2] > 0.3:
                cv2.line(
                    drawn_frame,
                    (round(start[0]), round(start[1])),
                    (round(end[0]), round(end[1])),
                    color,
                    2,
                )
        for name in POSE_KEYPOINT_NAMES:
            x, y, confidence = keypoints[name]
            if confidence > 0.3:
                cv2.circle(
                    drawn_frame,
                    (round(x), round(y)),
                    4,
                    color,
                    -1,
                )
    return drawn_frame


def render_pose_test(frame_bgr, frame_index: int) -> None:
    """Render pose detection results for the selected frame."""
    st.subheader("Pose detection test")
    confidence = st.slider(
        "Confidence",
        min_value=0.1,
        max_value=0.7,
        value=0.3,
        step=0.1,
        key="pose_confidence",
    )

    if st.button(
        "Detect poses on this frame",
        key="pose_detect_on_frame",
    ):
        st.session_state.pop("pose_result", None)
        try:
            with st.spinner("Loading pose model..."):
                detector = _cached_pose_detector(_POSE_MODEL_NAME)
        except RuntimeError as error:
            st.warning(f"Could not load the pose model: {error}")
            return

        try:
            with st.spinner("Running pose detection..."):
                people = detector.detect_poses(frame_bgr, conf=confidence)
        except Exception as error:
            st.error(f"Pose detection failed: {error}")
            return

        st.session_state["pose_result"] = {
            "people": people,
            "detection_frame": _draw_poses(frame_bgr, people),
            "frame_index": frame_index,
        }

    result = st.session_state.get("pose_result")
    if result is None or result["frame_index"] != frame_index:
        return

    people = result["people"]
    st.caption(f"Detected {len(people)} people.")
    st.image(
        cv2.cvtColor(result["detection_frame"], cv2.COLOR_BGR2RGB),
        use_container_width=True,
    )
    confidence_table = []
    for person_index, person in enumerate(people, start=1):
        keypoints = person["keypoints"]
        confidence_table.append(
            {
                "Person": person_index,
                "Left wrist": keypoints["left_wrist"][2],
                "Right wrist": keypoints["right_wrist"][2],
                "Left ankle": keypoints["left_ankle"][2],
                "Right ankle": keypoints["right_ankle"][2],
            }
        )
    st.table(confidence_table)

    homography = st.session_state.get("calibration_homography")
    if homography is not None:
        kept, excluded, skipped = classify_pose_players(people, homography)
        court_rows = []
        for person_index, person in enumerate(kept, start=1):
            court_rows.append(
                {
                    "Person": f"Kept {person_index}",
                    "Status": "Kept",
                    "Side": person["side"],
                    "Confidence": person["confidence"],
                    "Foot source": person["foot_source"],
                    "Court x (ft)": person["court_x_ft"],
                    "Court y (ft)": person["court_y_ft"],
                    "Reason": "",
                }
            )
        for person_index, person in enumerate(excluded, start=1):
            court_rows.append(
                {
                    "Person": f"Excluded {person_index}",
                    "Status": "Excluded",
                    "Side": person.get("side", ""),
                    "Confidence": person["confidence"],
                    "Foot source": person["foot_source"],
                    "Court x (ft)": person.get("court_x_ft", ""),
                    "Court y (ft)": person.get("court_y_ft", ""),
                    "Reason": person["reason"],
                }
            )
        for person_index, person in enumerate(skipped, start=1):
            court_rows.append(
                {
                    "Person": f"Unmapped {person_index}",
                    "Status": "Excluded",
                    "Side": "",
                    "Confidence": person["confidence"],
                    "Foot source": person["foot_source"],
                    "Court x (ft)": "",
                    "Court y (ft)": "",
                    "Reason": person["reason"],
                }
            )
        st.subheader("Court filtering")
        st.table(court_rows)
