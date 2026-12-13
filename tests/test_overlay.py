import cv2
import numpy as np
import pandas as pd
import pytest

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

