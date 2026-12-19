from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from courtvision.detection import POSE_KEYPOINT_NAMES
from courtvision.overlay import render_overlay


@pytest.fixture
def synthetic_video(tmp_path):
    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    if not writer.isOpened():
        pytest.fail("OpenCV could not create the synthetic MP4 video.")
    try:
        for _ in range(10):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    finally:
        writer.release()
    return video_path


def _read_frames(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        pytest.fail("Could not open rendered overlay.")
    try:
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        return frames
    finally:
        capture.release()


def _pose_df(samples):
    rows = []
    for time_s, side, points in samples:
        row = {
            "frame_index": round(time_s * 10),
            "time_sec": time_s,
            "side": side,
        }
        for name in POSE_KEYPOINT_NAMES:
            x, y, confidence = points.get(name, (np.nan, np.nan, np.nan))
            row[f"{name}_x"] = x
            row[f"{name}_y"] = y
            row[f"{name}_c"] = confidence
        rows.append(row)
    return pd.DataFrame(rows)


def test_overlay_writes_expected_frames_and_scaled_size(
    synthetic_video,
    tmp_path,
):
    progress = []
    output_path = tmp_path / "scaled.mp4"

    result = render_overlay(
        synthetic_video,
        output_path,
        start_s=0.1,
        end_s=0.6,
        max_height=24,
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    frames = _read_frames(output_path)
    assert result["frames_written"] == 5
    assert len(frames) == 5
    assert frames[0].shape == (24, 32, 3)
    assert progress[-1] == (5, 5)


def test_stroke_labels_use_original_frame_ranges_and_scale(
    tmp_path,
    monkeypatch,
):
    video_path = tmp_path / "gray_frames.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    if not writer.isOpened():
        pytest.fail("OpenCV could not create the synthetic MP4 video.")
    try:
        for value in range(20, 220, 20):
            writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()

    events = [
        {"stroke": "forehand", "start_frame": 3, "end_frame": 4, "conf": 0.6},
        {"stroke": "serve", "start_frame": 2, "end_frame": 3, "conf": 0.8},
        {"stroke": "backhand", "start_frame": 3, "end_frame": 4, "conf": 0.7},
    ]
    original_events = [event.copy() for event in events]
    labels = []
    rectangles = []
    original_put_text = cv2.putText
    original_rectangle = cv2.rectangle

    def record_text(frame, text, origin, font, font_scale, color, thickness, line):
        labels.append((text, int(frame[-1, -1, 0]), font_scale, thickness, origin))
        return original_put_text(
            frame, text, origin, font, font_scale, color, thickness, line
        )

    def record_rectangle(frame, start, end, color, **kwargs):
        rectangles.append((start, end, frame.shape[:2]))
        return original_rectangle(frame, start, end, color, **kwargs)

    monkeypatch.setattr("courtvision.overlay.cv2.putText", record_text)
    monkeypatch.setattr("courtvision.overlay.cv2.rectangle", record_rectangle)
    render_overlay(
        video_path,
        tmp_path / "stroke_labels.mp4",
        strokes=events,
        start_s=0.2,
        end_s=0.6,
        max_height=24,
    )

    source_gray_by_frame = {20 + frame * 20: frame for frame in range(10)}
    labels_by_source_frame = {}
    for label in labels:
        source_frame = min(
            source_gray_by_frame,
            key=lambda gray: abs(label[1] - gray),
        )
        labels_by_source_frame.setdefault(
            source_gray_by_frame[source_frame], []
        ).append(label)
    assert [item[0] for item in labels_by_source_frame[2]] == ["serve 0.80"]
    assert [item[0] for item in labels_by_source_frame[3]] == [
        "serve 0.80",
        "backhand 0.70",
        "forehand 0.60",
    ]
    assert [item[0] for item in labels_by_source_frame[4]] == [
        "backhand 0.70",
        "forehand 0.60",
    ]
    assert set(labels_by_source_frame) == {2, 3, 4}
    assert all(0 < item[2] < 0.3 for item in labels)
    assert all(item[3] == 1 for item in labels)
    assert all(
        0 <= start[0] <= end[0] < width and 0 <= start[1] <= end[1] < height
        for start, end, (height, width) in rectangles
    )
    assert events == original_events


def test_none_and_empty_strokes_produce_identical_video_bytes(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr("courtvision.overlay.shutil.which", lambda _name: None)
    without_strokes = tmp_path / "without_strokes.mp4"
    empty_strokes = tmp_path / "empty_strokes.mp4"

    render_overlay(synthetic_video, without_strokes, strokes=None)
    render_overlay(synthetic_video, empty_strokes, strokes=[])

    assert without_strokes.read_bytes() == empty_strokes.read_bytes()


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (
            {"stroke": "forehand", "start_frame": True, "end_frame": 2, "conf": 0.8},
            "Stroke item 0 key 'start_frame'",
        ),
        (
            {"stroke": "forehand", "start_frame": 1.5, "end_frame": 2, "conf": 0.8},
            "Stroke item 0 key 'start_frame'",
        ),
        (
            {"stroke": "forehand", "start_frame": 3, "end_frame": 2, "conf": 0.8},
            "Stroke item 0 key 'end_frame'",
        ),
        (
            {"stroke": "forehand", "start_frame": 1, "end_frame": 2, "conf": "0.8"},
            "Stroke item 0 key 'conf'",
        ),
        (
            {"stroke": "forehand", "start_frame": 1, "end_frame": 2},
            "Stroke item 0.*conf",
        ),
    ],
)
def test_overlay_rejects_invalid_stroke_events(
    synthetic_video, tmp_path, event, message
):
    with pytest.raises(ValueError, match=message):
        render_overlay(
            synthetic_video,
            tmp_path / "invalid_strokes.mp4",
            strokes=[event],
        )


def test_overlay_draws_interpolated_ball_at_scaled_position(
    synthetic_video,
    tmp_path,
):
    ball_df = pd.DataFrame(
        {
            "frame_index": [2, 0],
            "time_sec": [0.2, 0.0],
            "x": [40.0, 20.0],
            "y": [20.0, 20.0],
            "status": ["detected", "detected"],
        }
    )
    output_path = tmp_path / "interpolated.mp4"

    render_overlay(
        synthetic_video,
        output_path,
        ball_df=ball_df,
        max_height=24,
    )

    frame = _read_frames(output_path)[1]
    assert np.max(frame[8:13, 13:18]) > 100


def test_overlay_does_not_interpolate_across_long_ball_gaps(
    synthetic_video,
    tmp_path,
):
    ball_df = pd.DataFrame(
        {
            "frame_index": [0, 3],
            "time_sec": [0.0, 0.3],
            "x": [20.0, 40.0],
            "y": [20.0, 20.0],
            "status": ["detected", "detected"],
        }
    )
    output_path = tmp_path / "long_gap.mp4"

    render_overlay(synthetic_video, output_path, ball_df=ball_df)

    assert _read_frames(output_path)[1].max() < 10


def test_overlay_does_not_draw_missing_ball_samples(
    synthetic_video,
    tmp_path,
):
    ball_df = pd.DataFrame(
        {
            "frame_index": [0, 1, 2],
            "time_sec": [0.0, 0.1, 0.2],
            "x": [20.0, np.nan, 40.0],
            "y": [20.0, np.nan, 20.0],
            "status": ["detected", "missing", "detected"],
        }
    )
    output_path = tmp_path / "missing_ball.mp4"

    render_overlay(
        synthetic_video,
        output_path,
        ball_df=ball_df,
        trail_s=0.3,
    )

    assert _read_frames(output_path)[1].max() < 10


def test_bounce_dot_holds_for_requested_duration(
    synthetic_video,
    tmp_path,
):
    bounces_df = pd.DataFrame(
        {
            "frame_index": [1],
            "x_px": [30.0],
            "y_px": [20.0],
            "call": ["in"],
        }
    )
    output_path = tmp_path / "bounce.mp4"

    render_overlay(
        synthetic_video,
        output_path,
        bounces_df=bounces_df,
        bounce_hold_s=0.2,
    )

    frames = _read_frames(output_path)
    assert frames[1][20, 30, 1] > 100
    assert frames[2][20, 30, 1] > 100
    assert frames[3][20, 30].max() < 80


def test_none_layers_leave_copy_undrawn(synthetic_video, tmp_path):
    output_path = tmp_path / "overlay.mp4"

    result = render_overlay(
        synthetic_video,
        output_path,
        ball_df=None,
        players_df=None,
        bounces_df=None,
    )

    frames = _read_frames(output_path)
    assert result["frames_written"] == 10
    assert len(frames) == 10
    assert all(int(frame.max()) < 10 for frame in frames)
    assert not list(tmp_path.glob(".overlay_*"))


def test_missing_ffmpeg_returns_a_warning(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr("courtvision.overlay.shutil.which", lambda _name: None)

    result = render_overlay(synthetic_video, tmp_path / "no_ffmpeg.mp4")

    assert "ffmpeg was not found" in result["warning"]


def test_overlay_rejects_invalid_time_range(synthetic_video, tmp_path):
    with pytest.raises(ValueError, match="Invalid time range"):
        render_overlay(
            synthetic_video,
            tmp_path / "invalid.mp4",
            start_s=0.5,
            end_s=0.2,
        )


def test_pipeline_duration_opt_in_renders_clips_over_sixty_seconds(
    tmp_path,
    monkeypatch,
):
    video_path = tmp_path / "long.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        1.0,
        (16, 16),
    )
    if not writer.isOpened():
        pytest.fail("OpenCV could not create the long synthetic MP4 video.")
    try:
        for _ in range(61):
            writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    finally:
        writer.release()
    monkeypatch.setattr("courtvision.overlay.shutil.which", lambda _name: None)

    with pytest.raises(ValueError, match="cannot exceed 60 seconds"):
        render_overlay(video_path, tmp_path / "limited.mp4")

    result = render_overlay(
        video_path,
        tmp_path / "full.mp4",
        max_duration_s=None,
        ffmpeg_timeout_s=None,
    )

    assert result["frames_written"] == 61


def test_overlay_reports_encoding_phase_and_uses_configured_timeout(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    phases = []
    timeouts = []
    monkeypatch.setattr("courtvision.overlay.shutil.which", lambda _name: "ffmpeg")

    def fake_ffmpeg(command, **kwargs):
        Path(command[-1]).write_bytes(b"encoded")
        timeouts.append(kwargs["timeout"])
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("courtvision.overlay.subprocess.run", fake_ffmpeg)
    render_overlay(
        synthetic_video,
        tmp_path / "phases.mp4",
        phase_callback=lambda phase, done, total: phases.append((phase, done, total)),
        ffmpeg_timeout_s=17,
    )
    render_overlay(synthetic_video, tmp_path / "default_timeout.mp4")

    assert phases[0] == ("rendering", 0, 10)
    assert any(phase == "encoding" for phase, _, _ in phases)
    assert phases[-1] == ("complete", 10, 10)
    assert timeouts == [17, 120]


def test_pose_interpolation_draws_at_expected_pixel_and_interpolates_confidence(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    circles = []
    original_circle = cv2.circle

    def record_circle(frame, center, radius, color, *args, **kwargs):
        circles.append((center, color))
        return original_circle(frame, center, radius, color, *args, **kwargs)

    monkeypatch.setattr("courtvision.overlay.cv2.circle", record_circle)
    pose_df = _pose_df(
        [
            (0.0, "near", {"nose": (20.0, 20.0, 0.2)}),
            (0.2, "near", {"nose": (40.0, 20.0, 0.4)}),
        ]
    )

    render_overlay(
        synthetic_video,
        tmp_path / "pose_interpolated.mp4",
        pose_df=pose_df,
    )

    assert ((30, 20), (255, 0, 0)) in circles


def test_pose_gap_over_point_three_seconds_is_not_drawn(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    circles = []
    original_circle = cv2.circle

    def record_circle(frame, center, radius, color, *args, **kwargs):
        circles.append(center)
        return original_circle(frame, center, radius, color, *args, **kwargs)

    monkeypatch.setattr("courtvision.overlay.cv2.circle", record_circle)
    pose_df = _pose_df(
        [
            (0.0, "near", {"nose": (20.0, 20.0, 0.9)}),
            (0.4, "near", {"nose": (40.0, 20.0, 0.9)}),
        ]
    )

    render_overlay(
        synthetic_video,
        tmp_path / "pose_long_gap.mp4",
        pose_df=pose_df,
    )

    assert set(circles) == {(20, 20), (40, 20)}


def test_pose_low_confidence_keypoint_and_limb_are_skipped(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    circles = []
    lines = []
    original_circle = cv2.circle
    original_line = cv2.line

    def record_circle(frame, center, radius, color, *args, **kwargs):
        circles.append(center)
        return original_circle(frame, center, radius, color, *args, **kwargs)

    def record_line(frame, start, end, color, *args, **kwargs):
        lines.append((start, end))
        return original_line(frame, start, end, color, *args, **kwargs)

    monkeypatch.setattr("courtvision.overlay.cv2.circle", record_circle)
    monkeypatch.setattr("courtvision.overlay.cv2.line", record_line)
    pose_df = _pose_df(
        [
            (
                0.0,
                "near",
                {
                    "nose": (20.0, 20.0, 0.29),
                    "left_eye": (25.0, 20.0, 0.9),
                },
            )
        ]
    )

    render_overlay(
        synthetic_video,
        tmp_path / "pose_low_confidence.mp4",
        pose_df=pose_df,
    )

    assert circles == [(25, 20)]
    assert not lines


def test_pose_coordinates_use_frame_downscale_factor(
    synthetic_video,
    tmp_path,
    monkeypatch,
):
    circles = []
    original_circle = cv2.circle

    def record_circle(frame, center, radius, color, *args, **kwargs):
        circles.append((center, color))
        return original_circle(frame, center, radius, color, *args, **kwargs)

    monkeypatch.setattr("courtvision.overlay.cv2.circle", record_circle)
    pose_df = _pose_df([(0.0, "far", {"nose": (40.0, 20.0, 0.9)})])

    render_overlay(
        synthetic_video,
        tmp_path / "pose_scaled.mp4",
        max_height=24,
        pose_df=pose_df,
    )

    assert circles == [((20, 10), (0, 0, 255))]


def test_none_and_empty_pose_data_preserve_output(
    synthetic_video,
    tmp_path,
):
    without_pose = tmp_path / "without_pose.mp4"
    empty_pose = tmp_path / "empty_pose.mp4"
    render_overlay(synthetic_video, without_pose, pose_df=None)
    render_overlay(
        synthetic_video,
        empty_pose,
        pose_df=pd.DataFrame(),
    )

    without_frames = _read_frames(without_pose)
    empty_frames = _read_frames(empty_pose)
    assert len(without_frames) == len(empty_frames)
    assert all(
        np.array_equal(without, empty)
        for without, empty in zip(without_frames, empty_frames)
    )


def test_pose_csv_validation_names_missing_columns():
    from courtvision.overlay import validate_pose_df

    with pytest.raises(ValueError, match="left_ankle_x"):
        validate_pose_df(pd.DataFrame([{"frame_index": 0}]))
