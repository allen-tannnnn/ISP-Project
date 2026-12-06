"""Streamlit view for configuring and checking court calibration."""

import json

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from courtvision.calibration import (
    DEFAULT_REFERENCE_PRESET,
    REFERENCE_POINT_PRESETS,
    calibration_from_dict,
    calibration_to_dict,
    compute_homography,
    draw_court_overlay,
    get_reference_points,
    reprojection_error,
)


def render_calibration(video_path, frame_index, frame_bgr, uploaded_clip):
    """Render calibration controls and return the current homography."""
    st.subheader("Calibration")
    st.caption(
        "A saved calibration is only valid if the camera has not moved "
        "and the video resolution is the same."
    )
    calibration_upload = st.file_uploader(
        "Load saved calibration (JSON)",
        type=["json"],
        key="calibration_upload",
    )
    if calibration_upload is None:
        st.session_state.pop("calibration_load_signature", None)
        st.session_state.pop("calibration_load_feedback", None)
    else:
        load_signature = (
            calibration_upload.name,
            calibration_upload.size,
        )
        if load_signature != st.session_state.get(
            "calibration_load_signature"
        ):
            st.session_state["calibration_load_signature"] = load_signature
            try:
                saved_data = calibration_from_dict(
                    json.loads(calibration_upload.getvalue())
                )
            except json.JSONDecodeError as error:
                st.session_state["calibration_load_feedback"] = (
                    "error",
                    f"Could not parse calibration JSON: {error}",
                )
            except ValueError as error:
                st.session_state["calibration_load_feedback"] = (
                    "error",
                    str(error),
                )
            else:
                saved_preset = saved_data["preset"]
                if saved_preset not in REFERENCE_POINT_PRESETS:
                    st.session_state["calibration_load_feedback"] = (
                        "error",
                        f"Unknown calibration preset: {saved_preset}.",
                    )
                elif (
                    saved_data["frame_width"] != frame_bgr.shape[1]
                    or saved_data["frame_height"] != frame_bgr.shape[0]
                ):
                    st.session_state["calibration_load_feedback"] = (
                        "warning",
                        "This calibration was made for a different frame "
                        "resolution and may be wrong. It was not loaded.",
                    )
                else:
                    st.session_state["calibration_points"] = (
                        saved_data["pixel_points"]
                    )
                    st.session_state["calibration_court_points"] = (
                        saved_data["court_points"]
                    )
                    st.session_state["calibration_homography"] = (
                        saved_data["H"]
                    )
                    st.session_state["calibration_preset"] = saved_preset
                    st.session_state["calibration_context"] = (
                        video_path,
                        saved_preset,
                    )
                    st.session_state["click_test_points"] = []
                    st.session_state["calibration_load_feedback"] = (
                        "success",
                        f"Loaded calibration from {calibration_upload.name}.",
                    )

        feedback = st.session_state.get("calibration_load_feedback")
        if feedback is not None:
            level, message = feedback
            if level == "success":
                st.success(message)
            elif level == "warning":
                st.warning(message)
            else:
                st.error(message)

    preset_names = list(REFERENCE_POINT_PRESETS)
    selected_preset = st.selectbox(
        "Reference-point preset",
        options=preset_names,
        index=preset_names.index(DEFAULT_REFERENCE_PRESET),
        format_func=lambda name: name.replace("_", " "),
        key="calibration_preset",
    )
    calibration_context = (video_path, selected_preset)
    if st.session_state.get("calibration_context") != calibration_context:
        st.session_state["calibration_context"] = calibration_context
        st.session_state["calibration_points"] = []
        st.session_state.pop("calibration_court_points", None)
        st.session_state.pop("calibration_homography", None)
        st.session_state.pop("player_detection_result", None)
        st.session_state.pop("detections_df", None)
        st.session_state.pop("detections_frames_processed", None)
        st.session_state.pop("calibration_frame_index", None)
        st.session_state.pop("calibration_error", None)
        st.session_state["click_test_points"] = []
        feedback = st.session_state.get("calibration_load_feedback")
        if feedback is not None and feedback[0] == "success":
            st.session_state.pop("calibration_load_feedback", None)

    calibration_points = st.session_state.setdefault(
        "calibration_points", []
    )
    reset_column, instruction_column = st.columns([1, 4])
    if reset_column.button("Reset calibration", key="reset_calibration"):
        calibration_points.clear()
        st.session_state.pop("calibration_court_points", None)
        st.session_state.pop("calibration_homography", None)
        st.session_state.pop("player_detection_result", None)
        st.session_state.pop("detections_df", None)
        st.session_state.pop("detections_frames_processed", None)
        st.session_state.pop("calibration_frame_index", None)
        st.session_state.pop("calibration_error", None)
        st.session_state["click_test_points"] = []
        feedback = st.session_state.get("calibration_load_feedback")
        if feedback is not None and feedback[0] == "success":
            st.session_state.pop("calibration_load_feedback", None)

    corner_order = ("near-left", "near-right", "far-right", "far-left")
    if len(calibration_points) < len(corner_order):
        next_corner = corner_order[len(calibration_points)]
        instruction_column.info(
            f"Click the {next_corner} corner for the "
            f"{selected_preset.replace('_', ' ')} preset."
        )
    else:
        instruction_column.success("All four court corners are selected.")

    calibration_frame_index = st.session_state.get(
        "calibration_frame_index"
    )
    if calibration_frame_index is not None:
        st.caption(f"Calibration frame: {calibration_frame_index}")

    original_height, original_width = frame_bgr.shape[:2]
    displayed_width = min(original_width, 800)
    scale = displayed_width / original_width
    displayed_height = max(1, round(original_height * scale))
    if displayed_width == original_width:
        displayed_frame = frame_bgr.copy()
    else:
        displayed_frame = cv2.resize(
            frame_bgr,
            (displayed_width, displayed_height),
            interpolation=cv2.INTER_AREA,
        )

    for point_number, (pixel_x, pixel_y) in enumerate(
        calibration_points, start=1
    ):
        marker_x = round(pixel_x * scale)
        marker_y = round(pixel_y * scale)
        cv2.circle(
            displayed_frame,
            (marker_x, marker_y),
            12,
            (0, 0, 255),
            thickness=2,
        )
        cv2.putText(
            displayed_frame,
            str(point_number),
            (marker_x + 14, marker_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    click = streamlit_image_coordinates(
        cv2.cvtColor(displayed_frame, cv2.COLOR_BGR2RGB),
        width=displayed_width,
        height=displayed_height,
        key="calibration_image",
        cursor="crosshair",
    )
    if isinstance(click, dict) and all(
        key in click for key in ("x", "y", "unix_time")
    ):
        click_signature = (click["unix_time"], click["x"], click["y"])
        if click_signature != st.session_state.get(
            "calibration_last_click"
        ):
            st.session_state["calibration_last_click"] = click_signature
            if len(calibration_points) < len(corner_order):
                if not calibration_points:
                    st.session_state["calibration_frame_index"] = frame_index
                calibration_points.append(
                    (
                        float(click["x"]) / scale,
                        float(click["y"]) / scale,
                    )
                )
                st.rerun()

    if len(calibration_points) >= len(corner_order):
        court_points = st.session_state.get("calibration_court_points")
        if court_points is None:
            court_points = get_reference_points(selected_preset)
        try:
            homography = compute_homography(
                calibration_points[: len(corner_order)],
                court_points[: len(corner_order)],
            )
        except ValueError as error:
            st.session_state.pop("calibration_homography", None)
            st.session_state.pop("detections_df", None)
            st.session_state.pop("detections_frames_processed", None)
            st.session_state["calibration_error"] = str(error)
            st.error(str(error))
        else:
            st.session_state["calibration_court_points"] = court_points
            st.session_state["calibration_homography"] = homography
            st.session_state.pop("calibration_error", None)
            mean_error, max_error = reprojection_error(
                homography,
                calibration_points,
                court_points,
            )
            with st.expander("Homography matrix"):
                st.code(np.array2string(homography, precision=6))
            mean_column, max_column = st.columns(2)
            mean_column.metric(
                "Mean reprojection error",
                f"{mean_error:.2f} px",
            )
            max_column.metric(
                "Maximum reprojection error",
                f"{max_error:.2f} px",
            )
            calibration_document = calibration_to_dict(
                calibration_points,
                court_points,
                homography,
                selected_preset,
                (frame_bgr.shape[1], frame_bgr.shape[0]),
                video_name=uploaded_clip.name,
            )
            st.download_button(
                "Download calibration (JSON)",
                data=json.dumps(calibration_document, indent=2),
                file_name="courtvision_calibration.json",
                mime="application/json",
                key="download_calibration",
            )
            st.subheader("Calibration check")
            show_line_labels = st.checkbox(
                "Show line labels",
                value=False,
                key="show_calibration_line_labels",
            )
            overlay_bgr = draw_court_overlay(
                frame_bgr,
                st.session_state["calibration_homography"],
                show_labels=show_line_labels,
            )
            st.image(
                cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )
            st.caption(
                "The lines should sit on the real court lines, including "
                "the net, service lines, and doubles sidelines, which you "
                "did NOT click. If they drift or look twisted, press Reset "
                "and re-click, in order: near-left, near-right, far-right, "
                "far-left."
            )
            match_status = st.radio(
                "Do the lines match the real court?",
                ("Not checked", "Yes", "No"),
                key="calibration_match_status",
            )
            if match_status == "Yes":
                st.success("The calibration lines match the real court.")
            elif match_status == "No":
                st.warning(
                    "Likely causes: wrong click order, imprecise clicks "
                    "(zoom in), or camera lens distortion."
                )

    return st.session_state.get("calibration_homography")
