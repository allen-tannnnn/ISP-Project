import json
from argparse import Namespace
from types import SimpleNamespace

import numpy as np

from courtvision.stages import strokes as strokes_stage
from scripts import extract_strokes


def _box(class_index, confidence, bbox):
    return SimpleNamespace(
        cls=np.array(class_index),
        conf=np.array(confidence),
        xyxy=np.array([bbox], dtype=np.float32),
    )


def _result(boxes):
    return SimpleNamespace(
        boxes=boxes,
        names={0: "backhand", 1: "forehand", 2: "serve", 3: "ball"},
    )


def test_best_stroke_detection_chooses_closest_supported_class():
    result = _result(
        [
            _box(0, 0.99, (10, 10, 210, 300)),
            _box(1, 0.72, (20, 10, 180, 600)),
            _box(2, 0.91, (10, 10, 250, 560)),
            _box(3, 0.99, (10, 10, 300, 900)),
        ]
    )

    assert strokes_stage._best_stroke_detection(result) == ("forehand", 0.72)


def test_merge_detections_groups_same_stroke_within_eighteen_frames():
    events = strokes_stage._merge_detections(
        [
            (2, "backhand", 0.7234),
            (20, "backhand", 0.9546),
            (38, "backhand", 0.8),
            (57, "backhand", 0.85),
        ],
        fps=30.0,
    )

    assert events == [
        {
            "stroke": "backhand",
            "start_frame": 2,
            "peak_frame": 20,
            "end_frame": 38,
            "timestamp_sec": 0.67,
            "conf": 0.955,
        },
        {
            "stroke": "backhand",
            "start_frame": 57,
            "peak_frame": 57,
            "end_frame": 57,
            "timestamp_sec": 1.9,
            "conf": 0.85,
        },
    ]


def test_merge_detections_uses_configured_frame_gap():
    events = strokes_stage._merge_detections(
        [
            (2, "forehand", 0.8),
            (6, "forehand", 0.9),
            (11, "forehand", 0.85),
        ],
        fps=30.0,
        merge_gap_frames=4,
    )

    assert [event["start_frame"] for event in events] == [2, 11]
    assert [event["end_frame"] for event in events] == [6, 11]


def test_main_accepts_confidence_and_merge_gap_arguments(monkeypatch):
    parsed_args = []
    monkeypatch.setattr(
        extract_strokes,
        "_run",
        lambda args: (parsed_args.append(args), 0)[1],
    )

    assert extract_strokes.main(
        [
            "--model",
            "custom.pt",
            "--video",
            "sample.mp4",
            "--output",
            "events.json",
            "--device",
            "cpu",
            "--conf",
            "0.7",
            "--merge-gap-frames",
            "5",
        ]
    ) == 0

    assert parsed_args[0].conf == 0.7
    assert parsed_args[0].merge_gap_frames == 5
    assert parsed_args[0].model == "custom.pt"
    assert parsed_args[0].video == "sample.mp4"
    assert parsed_args[0].output == "events.json"
    assert parsed_args[0].device == "cpu"

    assert extract_strokes.main([]) == 0
    assert parsed_args[1].conf == extract_strokes.DEFAULT_CONFIDENCE
    assert parsed_args[1].merge_gap_frames == extract_strokes.MERGE_GAP_FRAMES


def test_empty_detections_write_an_empty_json_list(tmp_path, monkeypatch):
    video_path = tmp_path / "input.mp4"
    model_path = tmp_path / "model.pt"
    output_path = tmp_path / "strokes.json"
    video_path.touch()
    model_path.touch()

    class Capture:
        def isOpened(self):
            return True

        def get(self, _property_id):
            return 25.0

        def release(self):
            pass

    class Model:
        def __init__(self, path):
            assert path == str(model_path)

        def predict(self, **kwargs):
            assert kwargs["source"] == str(video_path)
            assert kwargs["imgsz"] == 1280
            assert kwargs["conf"] == 0.45
            assert kwargs["stream"] is True
            return iter([])

    monkeypatch.setattr(
        strokes_stage.cv2,
        "VideoCapture",
        lambda _path: Capture(),
    )
    monkeypatch.setattr(strokes_stage, "YOLO", Model)
    args = Namespace(
        video=str(video_path),
        model=str(model_path),
        output=str(output_path),
        force=False,
    )

    assert extract_strokes._run(args) == 0
    assert json.loads(output_path.read_text(encoding="utf-8")) == []
