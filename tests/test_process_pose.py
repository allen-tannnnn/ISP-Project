import argparse
import csv
import json

import numpy as np
import pytest

from courtvision.calibration import calibration_to_dict
from courtvision.stages import pose as pose_stage
from courtvision.video_io import VideoMeta
from scripts import process_pose

HOMOGRAPHY = np.array(
    [
        [0.1, 0.0, -10.0],
        [0.0, 0.1, -20.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


class _Capture:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


def _write_calibration(path):
    document = calibration_to_dict(
        [[100, 200], [460, 200], [460, 980], [100, 980]],
        [[0, 0], [36, 0], [36, 78], [0, 78]],
        HOMOGRAPHY,
        "doubles_corners",
        (1000, 1000),
    )
    path.write_text(json.dumps(document), encoding="utf-8")


def _args(calibration_path, output_path, **overrides):
    values = {
        "video": "input.mp4",
        "calibration": str(calibration_path),
        "out": str(output_path),
        "step": 4,
        "conf": 0.3,
        "imgsz": 960,
        "force": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_process_pose_writes_original_frame_indices_and_blank_keypoints(
    tmp_path,
    monkeypatch,
):
    calibration_path = tmp_path / "calibration.json"
    output_path = tmp_path / "poses.csv"
    _write_calibration(calibration_path)
    capture = _Capture()
    metadata = VideoMeta(
        fps=2.0,
        frame_count=8,
        width=64,
        height=48,
        duration_sec=4.0,
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    pose = {
        "bbox": (275.0, 390.0, 285.0, 400.0),
        "confidence": 0.9,
        "keypoints": {"nose": (22.5, 33.5, 0.9)},
    }

    monkeypatch.setattr(
        pose_stage,
        "open_video",
        lambda _path: (capture, metadata),
    )
    monkeypatch.setattr(
        pose_stage,
        "iter_frames",
        lambda _capture, skip_n: iter([(0, frame), (4, frame)]),
    )

    class Detector:
        def __init__(self, **_kwargs):
            pass

        def detect_poses(self, _frame):
            return [pose]

    monkeypatch.setattr(pose_stage, "PoseDetector", Detector)

    result = process_pose._run(_args(calibration_path, output_path))

    assert result == 0
    assert capture.released
    with output_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == pose_stage.RESULT_COLUMNS
        rows = list(reader)
    assert [row["frame_index"] for row in rows] == ["0", "4"]
    assert [row["time_sec"] for row in rows] == ["0.0", "2.0"]
    assert rows[0]["foot_source"] == "bbox"
    assert rows[0]["nose_x"] == "22.5"
    assert rows[0]["nose_y"] == "33.5"
    assert rows[0]["nose_c"] == "0.9"
    assert rows[0]["left_eye_x"] == ""
    assert rows[0]["left_eye_y"] == ""
    assert rows[0]["left_eye_c"] == ""


def test_process_pose_refuses_to_overwrite_without_force(tmp_path, capsys):
    calibration_path = tmp_path / "calibration.json"
    output_path = tmp_path / "poses.csv"
    output_path.write_text("existing data", encoding="utf-8")

    result = process_pose._run(_args(calibration_path, output_path))

    assert result == 1
    assert output_path.read_text(encoding="utf-8") == "existing data"
    assert "--force" in capsys.readouterr().err


def test_process_pose_saves_partial_csv_on_keyboard_interrupt(
    tmp_path,
    monkeypatch,
    capsys,
):
    calibration_path = tmp_path / "calibration.json"
    output_path = tmp_path / "poses.csv"
    _write_calibration(calibration_path)
    capture = _Capture()
    metadata = VideoMeta(
        fps=2.0,
        frame_count=8,
        width=64,
        height=48,
        duration_sec=4.0,
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    pose = {
        "bbox": (275.0, 390.0, 285.0, 400.0),
        "confidence": 0.9,
        "keypoints": {},
    }

    monkeypatch.setattr(
        pose_stage,
        "open_video",
        lambda _path: (capture, metadata),
    )

    def interrupted_frames(_capture, skip_n):
        yield 0, frame
        raise KeyboardInterrupt

    monkeypatch.setattr(pose_stage, "iter_frames", interrupted_frames)

    class Detector:
        def __init__(self, **_kwargs):
            pass

        def detect_poses(self, _frame):
            return [pose]

    monkeypatch.setattr(pose_stage, "PoseDetector", Detector)

    result = process_pose._run(_args(calibration_path, output_path))

    assert result == 0
    assert capture.released
    with output_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    output = capsys.readouterr().out
    assert "Rows written: 1" in output
    assert "partial results were saved" in output


@pytest.mark.parametrize(
    ("parser_type", "value"),
    [
        (process_pose._positive_int, "0"),
        (process_pose._confidence, "1.1"),
    ],
)
def test_process_pose_rejects_invalid_cli_values(parser_type, value):
    with pytest.raises(argparse.ArgumentTypeError):
        parser_type(value)
