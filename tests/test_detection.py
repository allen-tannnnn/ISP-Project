import numpy as np
import pytest

from courtvision.detection import (
    POSE_KEYPOINT_NAMES,
    BallDetector,
    PlayerDetection,
    PoseDetector,
    classify_detections,
    classify_pose_players,
    filter_on_court,
    process_pose_video,
    process_video,
    select_players,
    select_pose_players,
)
from courtvision.video_io import VideoMeta


def test_ball_detector_raises_for_missing_model_path(tmp_path):
    with pytest.raises(RuntimeError, match="Ball model not found"):
        BallDetector(model_path=tmp_path / "missing.pt")


class _FakePoseModel:
    def __init__(self, result):
        self.result = result

    def predict(self, **_kwargs):
        return [self.result]


class _FakeBox:
    xyxy = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
    conf = np.array([0.85], dtype=np.float32)


class _FakeBoxes(list):
    pass


class _FakeKeypoints:
    def __init__(self, xy, conf):
        self.xy = xy
        self.conf = conf


class _FakePoseResult:
    def __init__(self, keypoints, boxes):
        self.keypoints = keypoints
        self.boxes = boxes


def _mock_pose_detector(keypoints, boxes):
    detector = PoseDetector.__new__(PoseDetector)
    detector.model = _FakePoseModel(_FakePoseResult(keypoints, boxes))
    detector.conf = 0.3
    detector.imgsz = 960
    return detector


def test_pose_detector_returns_empty_list_when_no_people():
    detector = _mock_pose_detector(
        _FakeKeypoints(
            np.empty((0, len(POSE_KEYPOINT_NAMES), 2), dtype=np.float32),
            np.empty((0, len(POSE_KEYPOINT_NAMES)), dtype=np.float32),
        ),
        _FakeBoxes(),
    )

    result = detector.detect_poses(np.zeros((48, 64, 3), dtype=np.uint8))

    assert result == []


def test_pose_detector_returns_float_keypoints_with_coco_names():
    detector = _mock_pose_detector(
        _FakeKeypoints(
            np.arange(len(POSE_KEYPOINT_NAMES) * 2, dtype=np.float32).reshape(
                1, len(POSE_KEYPOINT_NAMES), 2
            ),
            np.full((1, len(POSE_KEYPOINT_NAMES)), 0.75, dtype=np.float32),
        ),
        _FakeBoxes([_FakeBox()]),
    )

    result = detector.detect_poses(np.zeros((48, 64, 3), dtype=np.uint8))

    assert POSE_KEYPOINT_NAMES == (
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    )
    assert list(result[0]["keypoints"]) == list(POSE_KEYPOINT_NAMES)
    assert result[0]["keypoints"]["left_eye"] == (2.0, 3.0, 0.75)
    assert isinstance(result[0]["keypoints"]["left_eye"][0], float)
    assert result[0]["bbox"] == (10.0, 20.0, 30.0, 40.0)
    assert result[0]["confidence"] == pytest.approx(0.85)


def test_pose_detector_uses_zero_confidence_when_keypoint_conf_is_missing():
    detector = _mock_pose_detector(
        _FakeKeypoints(
            np.zeros((1, len(POSE_KEYPOINT_NAMES), 2), dtype=np.float32),
            None,
        ),
        _FakeBoxes([_FakeBox()]),
    )

    result = detector.detect_poses(np.zeros((48, 64, 3), dtype=np.uint8))

    assert len(result) == 1
    assert all(
        keypoint[2] == 0.0 for keypoint in result[0]["keypoints"].values()
    )


HOMOGRAPHY = np.array(
    [
        [0.1, 0.0, -10.0],
        [0.0, 0.1, -20.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _detection_at_pixel(x: float, y: float) -> PlayerDetection:
    return {
        "bbox": (x - 5.0, y - 10.0, x + 5.0, y),
        "confidence": 0.9,
        "foot_point": (x, y),
    }


def _pose_at_court(
    x: float,
    y: float,
    confidence: float = 0.9,
) -> dict:
    pixel_x = (x + 10.0) * 10.0
    pixel_y = (y + 20.0) * 10.0
    return {
        "bbox": (
            pixel_x - 5.0,
            pixel_y - 10.0,
            pixel_x + 5.0,
            pixel_y,
        ),
        "confidence": confidence,
        "keypoints": {},
    }


def test_select_pose_players_keeps_person_inside_court():
    pose = _pose_at_court(18.0, 20.0)

    kept = select_pose_players([pose], HOMOGRAPHY)

    assert len(kept) == 1
    assert kept[0]["court_x_ft"] == pytest.approx(18.0)
    assert kept[0]["court_y_ft"] == pytest.approx(20.0)
    assert kept[0]["side"] == "near"
    assert "court_x_ft" not in pose


def test_select_pose_players_drops_person_eight_feet_outside_sideline():
    pose = _pose_at_court(-8.0, 20.0)

    assert select_pose_players([pose], HOMOGRAPHY) == []


def test_classify_pose_players_reports_outside_and_unmappable_people():
    outside_pose = _pose_at_court(-8.0, 20.0)
    unmappable_pose = _pose_at_court(18.0, 20.0)
    unmappable_pose["bbox"] = (float("nan"), 0.0, float("nan"), 0.0)

    kept, excluded, skipped = classify_pose_players(
        [outside_pose, unmappable_pose],
        HOMOGRAPHY,
    )

    assert not kept
    assert excluded[0]["reason"] == "outside the sideline margin"
    assert len(skipped) == 1
    assert skipped[0]["reason"] == "could not map pixel coordinates to court"


def test_select_pose_players_keeps_highest_confidence_on_same_side():
    lower_confidence = _pose_at_court(18.0, 20.0, confidence=0.6)
    higher_confidence = _pose_at_court(18.0, 30.0, confidence=0.9)

    kept = select_pose_players(
        [lower_confidence, higher_confidence],
        HOMOGRAPHY,
    )

    assert len(kept) == 1
    assert kept[0]["confidence"] == pytest.approx(0.9)
    assert kept[0]["court_y_ft"] == pytest.approx(30.0)


def test_select_pose_players_uses_ankle_midpoint_or_bbox_bottom():
    ankle_pose = _pose_at_court(18.0, 20.0)
    ankle_pose["keypoints"] = {
        "left_ankle": (270.0, 550.0, 0.3),
        "right_ankle": (290.0, 550.0, 0.8),
    }
    bbox_pose = _pose_at_court(18.0, 20.0, confidence=0.8)
    bbox_pose["keypoints"] = {
        "left_ankle": (270.0, 550.0, 0.29),
        "right_ankle": (290.0, 550.0, 0.9),
    }

    kept = select_pose_players(
        [ankle_pose, bbox_pose],
        HOMOGRAPHY,
        max_per_side=2,
    )

    ankle_result = next(pose for pose in kept if pose["foot_source"] == "ankles")
    bbox_result = next(pose for pose in kept if pose["foot_source"] == "bbox")
    assert ankle_result["court_x_ft"] == pytest.approx(18.0)
    assert ankle_result["court_y_ft"] == pytest.approx(35.0)
    assert bbox_result["court_x_ft"] == pytest.approx(18.0)
    assert bbox_result["court_y_ft"] == pytest.approx(20.0)


def test_filter_on_court_maps_foot_points_and_keeps_court_plus_margin():
    on_court = _detection_at_pixel(280.0, 590.0)  # (18, 39) feet
    within_margin = _detection_at_pixel(90.0, 300.0)  # (-1, 10) feet
    outside_margin = _detection_at_pixel(20.0, 590.0)  # (-8, 39) feet

    filtered = filter_on_court(
        [on_court, within_margin, outside_margin],
        HOMOGRAPHY,
    )

    assert len(filtered) == 2
    assert filtered[0]["court_point"] == pytest.approx((18.0, 39.0))
    assert filtered[1]["court_point"] == pytest.approx((-1.0, 10.0))
    assert filtered[0]["foot_point"] == on_court["foot_point"]
    assert "court_point" not in on_court


def test_filter_on_court_rejects_negative_or_nonfinite_margin():
    with pytest.raises(ValueError, match="margin_ft"):
        filter_on_court([], HOMOGRAPHY, margin_ft=-1)

    with pytest.raises(ValueError, match="margin_ft"):
        filter_on_court([], HOMOGRAPHY, margin_ft=float("nan"))


def test_classify_detections_keeps_detection_15_feet_behind_far_baseline():
    detection = _detection_at_pixel(280.0, 1130.0)  # (18, 93) feet

    kept, rejected = classify_detections([detection], HOMOGRAPHY)

    assert len(kept) == 1
    assert kept[0]["court_point"] == pytest.approx((18.0, 93.0))
    assert not rejected


def test_classify_detections_rejects_detection_beyond_baseline_margin():
    detection = _detection_at_pixel(280.0, 1130.0)  # (18, 93) feet

    kept, rejected = classify_detections(
        [detection],
        HOMOGRAPHY,
        margin_y_ft=6,
    )

    assert not kept
    assert rejected[0]["court_point"] == pytest.approx((18.0, 93.0))
    assert rejected[0]["reason"] == "behind baseline margin"


def test_classify_detections_rejects_detection_eight_feet_outside_sideline():
    detection = _detection_at_pixel(540.0, 590.0)  # (44, 39) feet

    kept, rejected = classify_detections([detection], HOMOGRAPHY)

    assert not kept
    assert rejected[0]["court_point"] == pytest.approx((44.0, 39.0))
    assert rejected[0]["reason"] == "outside sideline margin"


def test_select_players_keeps_highest_confidence_detection_on_each_side():
    detections = [
        {**_detection_at_pixel(280.0, 580.0), "court_point": (18.0, 38.0)},
        {
            **_detection_at_pixel(280.0, 570.0),
            "confidence": 0.8,
            "court_point": (18.0, 37.0),
        },
        {
            **_detection_at_pixel(280.0, 590.0),
            "confidence": 0.7,
            "court_point": (18.0, 39.0),
        },
        {
            **_detection_at_pixel(280.0, 600.0),
            "confidence": 0.6,
            "court_point": (18.0, 40.0),
        },
    ]

    selected = select_players(detections)

    assert selected == [detections[0], detections[2]]


def test_select_players_returns_empty_list_for_no_detections():
    assert select_players([]) == []


def test_process_video_samples_frames_reports_progress_and_releases_capture(
    monkeypatch,
):
    from courtvision import detection

    class Capture:
        released = False

        def release(self):
            self.released = True

    class Detector:
        def detect_players(self, _frame):
            return [
                _detection_at_pixel(280.0, 580.0),
                _detection_at_pixel(280.0, 590.0),
            ]

    capture = Capture()
    metadata = VideoMeta(
        fps=10.0,
        frame_count=5,
        width=1,
        height=1,
        duration_sec=0.5,
    )

    def fake_open_video(_path):
        return capture, metadata

    def fake_iter_frames(_capture, skip_n):
        for frame_index in range(0, 5, skip_n):
            yield frame_index, np.zeros((1, 1, 3), dtype=np.uint8)

    monkeypatch.setattr(detection, "open_video", fake_open_video)
    monkeypatch.setattr(
        detection,
        "iter_frames",
        fake_iter_frames,
    )
    progress = []

    result = process_video(
        "clip.mp4",
        HOMOGRAPHY,
        Detector(),
        step=2,
        progress_callback=lambda done, total: progress.append((done, total)),
    )

    assert list(result.columns) == [
        "frame_index",
        "time_sec",
        "side",
        "confidence",
        "foot_x_px",
        "foot_y_px",
        "court_x_ft",
        "court_y_ft",
    ]
    assert result["frame_index"].tolist() == [0, 0, 2, 2, 4, 4]
    assert result["side"].tolist() == ["near", "far"] * 3
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert capture.released


def test_process_pose_video_uses_ankles_and_bbox_fallback_with_heatmap_columns(
    monkeypatch,
):
    from courtvision import detection

    class Capture:
        released = False

        def release(self):
            self.released = True

    class Detector:
        def detect_poses(self, _frame):
            return [
                {
                    "bbox": (275.0, 390.0, 285.0, 400.0),
                    "confidence": 0.9,
                    "keypoints": {
                        "left_ankle": (270.0, 550.0, 0.3),
                        "right_ankle": (290.0, 550.0, 0.8),
                    },
                },
                {
                    "bbox": (275.0, 390.0, 285.0, 400.0),
                    "confidence": 0.8,
                    "keypoints": {
                        "left_ankle": (270.0, 550.0, 0.29),
                        "right_ankle": (290.0, 550.0, 0.9),
                    },
                },
            ]

    capture = Capture()
    metadata = VideoMeta(
        fps=10.0,
        frame_count=5,
        width=1,
        height=1,
        duration_sec=0.5,
    )

    monkeypatch.setattr(
        detection,
        "open_video",
        lambda _path: (capture, metadata),
    )
    monkeypatch.setattr(
        detection,
        "iter_frames",
        lambda _capture, skip_n: iter(
            (frame_index, np.zeros((1, 1, 3), dtype=np.uint8))
            for frame_index in range(0, 5, skip_n)
        ),
    )

    result = process_pose_video(
        "clip.mp4",
        HOMOGRAPHY,
        Detector(),
        step=2,
        max_per_side=2,
    )

    assert list(result.columns) == [
        "frame_index",
        "time_sec",
        "side",
        "confidence",
        "foot_x_px",
        "foot_y_px",
        "court_x_ft",
        "court_y_ft",
    ]
    assert result["frame_index"].tolist() == [0, 0, 2, 2, 4, 4]
    np.testing.assert_allclose(result["foot_x_px"], [280.0] * 6)
    np.testing.assert_allclose(
        result["foot_y_px"],
        [550.0, 400.0] * 3,
    )
    np.testing.assert_allclose(
        result["court_x_ft"],
        [18.0] * 6,
    )
    np.testing.assert_allclose(
        result["court_y_ft"],
        [35.0, 20.0] * 3,
    )
    assert capture.released
