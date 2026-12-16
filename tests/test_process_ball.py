import csv
import json
from argparse import Namespace

import numpy as np

from courtvision.video_io import VideoMeta
from scripts import process_ball


class _Capture:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


class _Detector:
    def detect_ball_candidates(self, frame, conf, imgsz):
        candidates = {
            0: [
                {
                    "center": (0.0, 0.0),
                    "bbox": (-1.0, -1.0, 1.0, 1.0),
                    "confidence": 0.6,
                }
            ],
            1: [
                {
                    "center": (10.0, 0.0),
                    "bbox": (9.0, -1.0, 11.0, 1.0),
                    "confidence": 0.5,
                },
                {
                    "center": (100.0, 100.0),
                    "bbox": (98.0, 98.0, 102.0, 102.0),
                    "confidence": 0.95,
                },
            ],
            2: [
                {
                    "center": (20.0, 0.0),
                    "bbox": (19.0, -1.0, 21.0, 1.0),
                    "confidence": 0.45,
                },
                {
                    "center": (101.0, 100.0),
                    "bbox": (99.0, 98.0, 103.0, 102.0),
                    "confidence": 0.99,
                },
            ],
        }
        return candidates[int(frame[0, 0, 0])]


def _arguments(tmp_path):
    return Namespace(
        video="sample.mp4",
        out=str(tmp_path / "balls.csv"),
        diagnostics=None,
        force=True,
        model="models/best.pt",
        candidate_conf=0.01,
        conf=0.15,
        imgsz=1280,
        step=1,
        stationary_radius_px=2.0,
        stationary_seconds=0.45,
        stationary_max_gap_seconds=1.0,
        max_gap_seconds=0.2,
        prediction_max_seconds=0.25,
        prediction_gate_px=12.0,
        prediction_speed_scale=1.75,
        reacquisition_max_seconds=0.5,
    )


def test_process_ball_preserves_raw_best_and_writes_deterministic_track(
    tmp_path,
    monkeypatch,
):
    capture = _Capture()
    metadata = VideoMeta(
        fps=10.0,
        frame_count=3,
        width=1,
        height=1,
        duration_sec=0.3,
    )
    monkeypatch.setattr(
        process_ball,
        "open_video",
        lambda _path: (capture, metadata),
    )
    monkeypatch.setattr(
        process_ball,
        "iter_frames",
        lambda _capture, skip_n: (
            (index, np.full((1, 1, 3), index, dtype=np.uint8)) for index in range(3)
        ),
    )
    monkeypatch.setattr(process_ball, "BallDetector", lambda **_kwargs: _Detector())
    args = _arguments(tmp_path)

    assert process_ball._run(args) == 0
    csv_path = tmp_path / "balls.csv"
    diagnostics_path = tmp_path / "balls.diagnostics.jsonl"
    first_csv = csv_path.read_bytes()
    first_diagnostics = diagnostics_path.read_bytes()

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    diagnostic_rows = [
        json.loads(line)
        for line in diagnostics_path.read_text(encoding="utf-8").splitlines()
    ]

    assert rows[1]["detected"] == "1"
    assert float(rows[1]["center_x_px"]) == 100.0
    assert float(rows[1]["confidence"]) == 0.95
    assert float(rows[1]["tracking_x_px"]) == 10.0
    assert rows[1]["tracking_status"] == "detected"
    assert len(diagnostic_rows[1]["candidates"]) == 2
    assert diagnostic_rows[1]["selected_candidate_index"] == 0
    assert diagnostic_rows[1]["candidates"][1]["rejection_reason"] == (
        "lower_ranked_candidate"
    )
    assert capture.released

    assert process_ball._run(args) == 0
    assert csv_path.read_bytes() == first_csv
    assert diagnostics_path.read_bytes() == first_diagnostics
