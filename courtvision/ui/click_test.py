"""Streamlit view for testing court-coordinate clicks."""

import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from courtvision.calibration import draw_top_down_court, pixel_to_court


def render_click_test(frame_bgr, homography):
    """Render a point-click test against the calibrated court."""
    st.subheader(
        "Click test: where does a point land on the court?"
    )
    click_test_points = st.session_state.setdefault(
        "click_test_points", []
    )
    if st.button("Clear test points", key="clear_test_points"):
        click_test_points.clear()

    click_frame_column, click_court_column = st.columns(2)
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

    with click_frame_column:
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
                court_point = pixel_to_court(homography, original_pixel)
            except ValueError as error:
                st.error(str(error))
            else:
                click_test_points.append(
                    (float(court_point[0]), float(court_point[1]))
                )
                del click_test_points[:-5]

    with click_court_column:
        st.image(
            draw_top_down_court(click_test_points),
            use_container_width=True,
        )
        if click_test_points:
            point_descriptions = []
            for point_number, (court_x, court_y) in enumerate(
                click_test_points,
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
