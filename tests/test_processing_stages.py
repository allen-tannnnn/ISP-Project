import argparse
import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from courtvision.calibration import calibration_to_dict
from courtvision.stages import ball as ball_stage
from courtvision.stages import pose as pose_stage
from courtvision.stages import strokes as strokes_stage
from scripts import extract_strokes, process_ball


@pytest.fixture
def tiny_video(tmp_path):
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
        for frame_index in range(30):
            writer.write(np.full((48, 64, 3), frame_index * 5, dtype=np.uint8))
    finally:
        writer.release()
    return video_path


def _write_calibration(path):
    homography = np.array(
        [
            [0.1, 0.0, -10.0],
            [0.0, 0.1, -20.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    document = calibration_to_dict(
        [[100, 200], [460, 200], [460, 980], [100, 980]],
        [[0, 0], [36, 0], [36, 78], [0, 78]],
        homography,
        "doubles_corners",
        (1000, 1000),
    )
    path.write_text(json.dumps(document), encoding="utf-8")


def test_run_ball_preserves_source_indices_with_time_window(
    tiny_video,
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "unused.pt"
    output_path = tmp_path / "ball.csv"
    model_path.touch()

    class Detector:
        def __init__(self, **_kwargs):
            pass

        def detect_ball(self, _frame):
            return {
                "bbox": (1.0, 2.0, 5.0, 8.0),
                "center": (3.0, 5.0),
                "confidence": 0.9,
            }

    monkeypatch.setattr(ball_stage, "BallDetector", Detector)
    progress = []

    result = ball_stage.run_ball(
        tiny_video,
        output_path,
        2,
        0.15,
        1280,
        model_path,
        start_s=0.25,
        end_s=0.75,
        progress_callback=lambda done, total, message: progress.append(
            (done, total, message)
        ),
    )

    with output_path.open(newline="", encoding="utf-8") as output_file:
        reader = csv.DictReader(output_file)
        rows = list(reader)
    assert reader.fieldnames == ball_stage.RESULT_COLUMNS
    assert [int(row["frame_index"]) for row in rows] == [4, 6]
    assert [float(row["time_sec"]) for row in rows] == [0.4, 0.6]
    assert [row["detected"] for row in rows] == ["1", "1"]
    assert result["rows_written"] == 2
    assert result["output_path"] == output_path
    assert progress[-1][:2] == (2, 2)
    assert "Processed 2 frames." in progress[-1][2]


def test_run_pose_flushes_rows_and_reports_progress(
    tiny_video,
    tmp_path,
    monkeypatch,
):
    calibration_path = tmp_path / "calibration.json"
    output_path = tmp_path / "poses.csv"
    _write_calibration(calibration_path)
    pose = {
        "bbox": (275.0, 390.0, 285.0, 400.0),
        "confidence": 0.9,
        "keypoints": {"nose": (22.5, 33.5, 0.9)},
    }

    class Detector:
        def __init__(self, **_kwargs):
            pass

        def detect_poses(self, _frame):
            return [pose]

    monkeypatch.setattr(pose_stage, "PoseDetector", Detector)
    progress = []

    def report_progress(done, total, message):
        progress.append((done, total, message))
        if done == 25:
            assert len(output_path.read_text(encoding="utf-8").splitlines()) == 26

    result = pose_stage.run_pose(
        tiny_video,
        calibration_path,
        output_path,
        1,
        0.3,
        960,
        progress_callback=report_progress,
    )

    with output_path.open(newline="", encoding="utf-8") as output_file:
        reader = csv.DictReader(output_file)
        rows = list(reader)
    assert reader.fieldnames == pose_stage.RESULT_COLUMNS
    assert [int(row["frame_index"]) for row in rows] == list(range(30))
    assert all(row["nose_x"] == "22.5" for row in rows)
    assert result["rows_written"] == 30
    assert [(done, total) for done, total, _message in progress] == [
        (25, 30),
        (30, 30),
    ]


def _stroke_result(stroke=None, confidence=0.8):
    if stroke is None:
        boxes = None
    else:

        class Box:
            cls = np.array(0)
            conf = np.array(confidence)
            xyxy = np.array([[10, 10, 20, 30]], dtype=np.float32)

        boxes = [Box()]
    return SimpleNamespace(
        boxes=boxes,
        names={0: stroke or "forehand"},
    )


def test_run_strokes_writes_legacy_json_and_reports_progress(
    tiny_video,
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "unused.pt"
    output_path = tmp_path / "strokes.json"
    model_path.touch()
    predictions = [
        _stroke_result("forehand") if frame_index in (2, 4, 25) else _stroke_result()
        for frame_index in range(30)
    ]

    class Model:
        def __init__(self, path):
            assert path == str(model_path)

        def predict(self, **kwargs):
            assert kwargs["source"] == str(tiny_video)
            assert kwargs["stream"] is True
            return iter(predictions)

    monkeypatch.setattr(strokes_stage, "YOLO", Model)
    progress = []

    result = strokes_stage.run_strokes(
        tiny_video,
        model_path,
        output_path,
        0.45,
        18,
        progress_callback=lambda done, total, message: progress.append(
            (done, total, message)
        ),
    )

    events = [
        {
            "stroke": "forehand",
            "start_frame": 2,
            "peak_frame": 2,
            "end_frame": 4,
            "timestamp_sec": 0.2,
            "conf": 0.8,
        },
        {
            "stroke": "forehand",
            "start_frame": 25,
            "peak_frame": 25,
            "end_frame": 25,
            "timestamp_sec": 2.5,
            "conf": 0.8,
        },
    ]
    assert (
        output_path.read_text(encoding="utf-8")
        == json.dumps(
            events,
            indent=2,
        )
        + "\n"
    )
    assert result["rows_written"] == 2
    assert [(done, total) for done, total, _message in progress] == [
        (25, 30),
        (30, 30),
    ]


def test_ball_cli_delegates_and_preserves_summary_messages(
    tiny_video,
    tmp_path,
    monkeypatch,
    capsys,
):
    model_path = tmp_path / "unused.pt"
    output_path = tmp_path / "ball.csv"
    model_path.touch()

    class Detector:
        def __init__(self, **_kwargs):
            pass

        def detect_ball(self, _frame):
            return None

    monkeypatch.setattr(ball_stage, "BallDetector", Detector)
    monkeypatch.setattr(
        "sys.argv",
        [
            "process_ball.py",
            "--video",
            str(tiny_video),
            "--out",
            str(output_path),
            "--step",
            "2",
            "--model",
            str(model_path),
            "--start-s",
            "0.2",
            "--end-s",
            "0.6",
        ],
    )

    assert process_ball.main() == 0
    output = capsys.readouterr().out
    assert "Frames saved: 2" in output
    assert "Frames skipped due to read failures: 0" in output
    assert f"Results saved to '{output_path}'." in output
    with output_path.open(newline="", encoding="utf-8") as output_file:
        rows = list(csv.DictReader(output_file))
    assert [int(row["frame_index"]) for row in rows] == [2, 4]


def test_strokes_cli_keeps_json_output_format(
    tiny_video,
    tmp_path,
    monkeypatch,
    capsys,
):
    model_path = tmp_path / "unused.pt"
    output_path = tmp_path / "strokes.json"
    model_path.touch()

    class Model:
        def __init__(self, _path):
            pass

        def predict(self, **_kwargs):
            return iter([_stroke_result("backhand", 0.7234)])

    monkeypatch.setattr(strokes_stage, "YOLO", Model)
    args = argparse.Namespace(
        video=str(tiny_video),
        model=str(model_path),
        output=str(output_path),
        conf=0.45,
        merge_gap_frames=18,
        device=None,
        force=False,
    )

    assert extract_strokes._run(args) == 0
    assert (
        output_path.read_text(encoding="utf-8")
        == json.dumps(
            [
                {
                    "stroke": "backhand",
                    "start_frame": 0,
                    "peak_frame": 0,
                    "end_frame": 0,
                    "timestamp_sec": 0.0,
                    "conf": 0.723,
                }
            ],
            indent=2,
        )
        + "\n"
    )
    output = capsys.readouterr().out
    assert "Frames processed: 1" in output
    assert "Hit events saved: 1" in output
