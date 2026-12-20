"""Player detection and court-position filtering."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from courtvision.calibration import pixel_to_court
from courtvision.video_io import iter_frames, open_video


class PlayerDetection(TypedDict):
    bbox: tuple[float, float, float, float]
    confidence: float
    foot_point: tuple[float, float]


class CourtPlayerDetection(PlayerDetection):
    court_point: tuple[float, float]


class RejectedCourtPlayerDetection(CourtPlayerDetection):
    reason: str


class BallDetection(TypedDict):
    center: tuple[float, float]
    bbox: tuple[float, float, float, float]
    confidence: float


POSE_KEYPOINT_NAMES = (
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

POSE_SKELETON_EDGES = (
    ("left_ankle", "left_knee"),
    ("left_knee", "left_hip"),
    ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"),
    ("left_eye", "right_eye"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_ear", "left_shoulder"),
    ("right_ear", "right_shoulder"),
)


def _validate_margin(name: str, margin: float) -> float:
    try:
        value = float(margin)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite nonnegative number.") from error
    if isinstance(margin, bool) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number.")
    return value


class PlayerDetector:
    """Detect people in video frames with an Ultralytics YOLO model."""

    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.4):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Player detection requires the Ultralytics package."
            ) from error

        try:
            self.model = YOLO(model_name)
        except Exception as error:
            raise RuntimeError(
                f"Failed to load YOLO model {model_name!r}: {error}"
            ) from error
        self.conf = conf

    def detect_players(self, frame_bgr: np.ndarray) -> list[PlayerDetection]:
        """Return person detections with bbox and foot point in frame pixels."""
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[0] == 0
            or frame_bgr.shape[1] == 0
            or frame_bgr.shape[2] != 3
        ):
            raise ValueError("frame_bgr must be a non-empty BGR image.")

        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            classes=[0],
            imgsz=640,
            device="cpu",
            verbose=False,
        )
        detections: list[PlayerDetection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                if int(box.cls[0]) != 0:
                    continue
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
                detections.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(box.conf[0]),
                        "foot_point": ((x1 + x2) / 2.0, y2),
                    }
                )
        return detections


class BallDetector:
    """Detect the highest-confidence ball in a BGR frame."""

    def __init__(
        self,
        model_path: str | Path = "models/best.pt",
        conf: float = 0.15,
        imgsz: int = 1280,
    ):
        model_file = Path(model_path)
        if not model_file.is_file():
            raise RuntimeError(f"Ball model not found at {model_file}.")

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ball detection requires the Ultralytics package."
            ) from error

        try:
            self.model = YOLO(str(model_file))
        except Exception as error:
            raise RuntimeError(
                f"Failed to load ball model {str(model_file)!r}: {error}"
            ) from error
        self.conf = conf
        self.imgsz = imgsz

    def detect_ball(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> BallDetection | None:
        """Return the highest-confidence ball detection in original pixels."""
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[0] == 0
            or frame_bgr.shape[1] == 0
            or frame_bgr.shape[2] != 3
        ):
            raise ValueError("frame_bgr must be a non-empty BGR image.")

        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf if conf is None else conf,
            imgsz=self.imgsz if imgsz is None else imgsz,
            classes=None,
            device="cpu",
            verbose=False,
        )
        best_detection: BallDetection | None = None
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                confidence = float(box.conf[0])
                if (
                    best_detection is not None
                    and confidence <= best_detection["confidence"]
                ):
                    continue
                x1, y1, x2, y2 = (
                    float(value) for value in box.xyxy[0].tolist()
                )
                best_detection = {
                    "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    "bbox": (x1, y1, x2, y2),
                    "confidence": confidence,
                }
        return best_detection


class PoseDetector:
    """Detect people and COCO pose keypoints in original frame pixels."""

    def __init__(
        self,
        model_name: str = "yolov8n-pose.pt",
        conf: float = 0.3,
        imgsz: int = 960,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Pose detection requires the Ultralytics package."
            ) from error

        try:
            self.model = YOLO(model_name)
        except Exception as error:
            raise RuntimeError(
                f"Failed to load pose model {model_name!r}: {error}"
            ) from error
        self.conf = conf
        self.imgsz = imgsz

    def detect_poses(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> list[dict]:
        """Return each detected person's box and named pose keypoints."""
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[0] == 0
            or frame_bgr.shape[1] == 0
            or frame_bgr.shape[2] != 3
        ):
            raise ValueError("frame_bgr must be a non-empty BGR image.")

        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf if conf is None else conf,
            imgsz=self.imgsz if imgsz is None else imgsz,
            classes=[0],
            device="cpu",
            verbose=False,
        )
        detections = []
        for result in results:
            if result.keypoints is None or result.boxes is None:
                continue

            xy_values = result.keypoints.xy.tolist()
            confidence_values = (
                None
                if result.keypoints.conf is None
                else result.keypoints.conf.tolist()
            )
            for person_index, person_xy in enumerate(xy_values):
                if person_index >= len(result.boxes):
                    continue
                person_confidences = (
                    None
                    if confidence_values is None
                    else confidence_values[person_index]
                )
                keypoints = {}
                for keypoint_index, name in enumerate(POSE_KEYPOINT_NAMES):
                    x, y = person_xy[keypoint_index]
                    keypoint_confidence = (
                        0.0
                        if person_confidences is None
                        else float(person_confidences[keypoint_index])
                    )
                    keypoints[name] = (
                        float(x),
                        float(y),
                        keypoint_confidence,
                    )

                box = result.boxes[person_index]
                bbox = tuple(float(value) for value in box.xyxy[0].tolist())
                detections.append(
                    {
                        "bbox": bbox,
                        "confidence": float(box.conf[0]),
                        "keypoints": keypoints,
                    }
                )
        return detections


def _pose_foot_point(pose: dict) -> tuple[tuple[float, float], str]:
    keypoints = pose.get("keypoints") or {}
    left_ankle = keypoints.get("left_ankle")
    right_ankle = keypoints.get("right_ankle")
    if (
        left_ankle is not None
        and right_ankle is not None
        and len(left_ankle) >= 3
        and len(right_ankle) >= 3
        and float(left_ankle[2]) >= 0.3
        and float(right_ankle[2]) >= 0.3
    ):
        return (
            (
                (float(left_ankle[0]) + float(right_ankle[0])) / 2.0,
                (float(left_ankle[1]) + float(right_ankle[1])) / 2.0,
            ),
            "ankles",
        )

    x1, _y1, x2, y2 = (float(value) for value in pose["bbox"])
    return ((x1 + x2) / 2.0, y2), "bbox"


def classify_pose_players(
    poses: Sequence[dict],
    H: np.ndarray,
    margin_x_ft: float = 4,
    margin_y_ft: float = 25,
    max_per_side: int = 1,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Classify poses as kept, excluded, or unprojectable on the court."""
    margin_x_ft = _validate_margin("margin_x_ft", margin_x_ft)
    margin_y_ft = _validate_margin("margin_y_ft", margin_y_ft)
    if (
        isinstance(max_per_side, bool)
        or not isinstance(max_per_side, int)
        or max_per_side < 0
    ):
        raise ValueError("max_per_side must be a nonnegative integer.")

    candidates: dict[str, list[dict]] = {"near": [], "far": []}
    excluded = []
    skipped = []
    for pose in poses:
        foot_point, foot_source = _pose_foot_point(pose)
        try:
            court_point = pixel_to_court(H, foot_point)
        except ValueError:
            skipped_pose = dict(pose)
            skipped_pose["foot_source"] = foot_source
            skipped_pose["reason"] = "could not map pixel coordinates to court"
            skipped.append(skipped_pose)
            continue

        court_x, court_y = float(court_point[0]), float(court_point[1])
        side = "near" if court_y < 39 else "far"
        classified_pose = {
            **pose,
            "court_x_ft": court_x,
            "court_y_ft": court_y,
            "side": side,
            "foot_source": foot_source,
        }
        reason = None
        if court_x < -margin_x_ft or court_x > 36.0 + margin_x_ft:
            reason = "outside the sideline margin"
        elif court_y < -margin_y_ft or court_y > 78.0 + margin_y_ft:
            reason = "behind the baseline margin"
        if reason is not None:
            excluded.append({**classified_pose, "reason": reason})
        else:
            candidates[side].append(classified_pose)

    kept = []
    for side in ("near", "far"):
        side_candidates = sorted(
            candidates[side],
            key=lambda pose: float(pose["confidence"]),
            reverse=True,
        )
        kept.extend(side_candidates[:max_per_side])
        excluded.extend(
            {
                **pose,
                "reason": "lower confidence on the same side of the net",
            }
            for pose in side_candidates[max_per_side:]
        )
    return kept, excluded, skipped


def select_pose_players(
    poses: Sequence[dict],
    H: np.ndarray,
    margin_x_ft: float = 4,
    margin_y_ft: float = 25,
    max_per_side: int = 1,
) -> list[dict]:
    """Keep the highest-confidence mapped poses on each side of the net."""
    kept, _excluded, _skipped = classify_pose_players(
        poses,
        H,
        margin_x_ft=margin_x_ft,
        margin_y_ft=margin_y_ft,
        max_per_side=max_per_side,
    )
    return kept


def filter_on_court(
    detections: Sequence[PlayerDetection],
    H: np.ndarray,
    margin_ft: float | None = None,
    margin_x_ft: float = 4,
    margin_y_ft: float = 25,
) -> list[CourtPlayerDetection]:
    """Map player foot points to court feet and discard positions off-court.

    The legacy ``margin_ft`` argument overrides both axis-specific margins.
    """
    if margin_ft is not None:
        margin_ft = _validate_margin("margin_ft", margin_ft)
        margin_x_ft = margin_y_ft = margin_ft
    kept, _ = classify_detections(detections, H, margin_x_ft, margin_y_ft)
    return kept


def classify_detections(
    detections: Sequence[PlayerDetection],
    H: np.ndarray,
    margin_x_ft: float = 4,
    margin_y_ft: float = 25,
) -> tuple[list[CourtPlayerDetection], list[RejectedCourtPlayerDetection]]:
    """Map detections to court feet and classify them against court margins."""
    margin_x_ft = _validate_margin("margin_x_ft", margin_x_ft)
    margin_y_ft = _validate_margin("margin_y_ft", margin_y_ft)

    kept: list[CourtPlayerDetection] = []
    rejected: list[RejectedCourtPlayerDetection] = []
    for detection in detections:
        try:
            court_point = pixel_to_court(H, detection["foot_point"])
        except ValueError:
            continue
        court_x, court_y = float(court_point[0]), float(court_point[1])
        mapped_detection: CourtPlayerDetection = {
            **detection,
            "court_point": (court_x, court_y),
        }
        reason = None
        if court_x < -margin_x_ft or court_x > 36.0 + margin_x_ft:
            reason = "outside sideline margin"
        elif court_y < -margin_y_ft or court_y > 78.0 + margin_y_ft:
            reason = "behind baseline margin"
        if reason is not None:
            rejected.append({**mapped_detection, "reason": reason})
        else:
            kept.append(mapped_detection)
    return kept, rejected


def select_players(
    kept: Sequence[CourtPlayerDetection],
    max_players: int = 2,
) -> list[CourtPlayerDetection]:
    """Keep the highest-confidence detections expected for each court side."""
    if isinstance(max_players, bool) or not isinstance(max_players, int):
        raise ValueError("max_players must be a nonnegative integer.")
    if max_players < 0:
        raise ValueError("max_players must be a nonnegative integer.")

    def confidence_order(detection: CourtPlayerDetection) -> float:
        return detection["confidence"]

    if max_players == 2:
        near = sorted(
            (d for d in kept if d["court_point"][1] < 39),
            key=confidence_order,
            reverse=True,
        )
        far = sorted(
            (d for d in kept if d["court_point"][1] >= 39),
            key=confidence_order,
            reverse=True,
        )
        return near[:1] + far[:1]
    if max_players == 4:
        near = sorted(
            (d for d in kept if d["court_point"][1] < 39),
            key=confidence_order,
            reverse=True,
        )
        far = sorted(
            (d for d in kept if d["court_point"][1] >= 39),
            key=confidence_order,
            reverse=True,
        )
        return near[:2] + far[:2]
    return sorted(kept, key=confidence_order, reverse=True)[:max_players]


def process_video(
    video_path: str | Path,
    H: np.ndarray,
    detector: PlayerDetector,
    step: int = 3,
    max_players: int = 2,
    margin_x_ft: float = 4,
    margin_y_ft: float = 25,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Detect players in sampled video frames and return court positions."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer.")

    capture, metadata = open_video(video_path)
    total = (metadata.frame_count + step - 1) // step
    rows: list[dict[str, int | float | str]] = []
    done = 0
    try:
        for frame_index, frame in iter_frames(capture, skip_n=step):
            detections = detector.detect_players(frame)
            kept, _ = classify_detections(
                detections,
                H,
                margin_x_ft=margin_x_ft,
                margin_y_ft=margin_y_ft,
            )
            for detection in select_players(kept, max_players=max_players):
                foot_x_px, foot_y_px = detection["foot_point"]
                court_x_ft, court_y_ft = detection["court_point"]
                rows.append(
                    {
                        "frame_index": frame_index,
                        "time_sec": frame_index / metadata.fps,
                        "side": "near" if court_y_ft < 39 else "far",
                        "confidence": detection["confidence"],
                        "foot_x_px": foot_x_px,
                        "foot_y_px": foot_y_px,
                        "court_x_ft": court_x_ft,
                        "court_y_ft": court_y_ft,
                    }
                )
            done += 1
            if progress_callback is not None:
                progress_callback(done, total)
    finally:
        capture.release()

    columns = [
        "frame_index",
        "time_sec",
        "side",
        "confidence",
        "foot_x_px",
        "foot_y_px",
        "court_x_ft",
        "court_y_ft",
    ]
    return pd.DataFrame(rows, columns=columns)


def process_pose_video(
    video_path: str | Path,
    H: np.ndarray,
    detector: PoseDetector,
    step: int = 3,
    max_per_side: int = 1,
    margin_x_ft: float = 4,
    margin_y_ft: float = 25,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Detect poses in sampled frames and return court positions."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer.")

    capture, metadata = open_video(video_path)
    total = (metadata.frame_count + step - 1) // step
    rows: list[dict[str, int | float | str]] = []
    done = 0
    try:
        for frame_index, frame in iter_frames(capture, skip_n=step):
            poses = detector.detect_poses(frame)
            kept, _excluded, _skipped = classify_pose_players(
                poses,
                H,
                margin_x_ft=margin_x_ft,
                margin_y_ft=margin_y_ft,
                max_per_side=max_per_side,
            )
            for pose in kept:
                (foot_x_px, foot_y_px), _foot_source = _pose_foot_point(pose)
                rows.append(
                    {
                        "frame_index": frame_index,
                        "time_sec": frame_index / metadata.fps,
                        "side": pose["side"],
                        "confidence": pose["confidence"],
                        "foot_x_px": foot_x_px,
                        "foot_y_px": foot_y_px,
                        "court_x_ft": pose["court_x_ft"],
                        "court_y_ft": pose["court_y_ft"],
                    }
                )
            done += 1
            if progress_callback is not None:
                progress_callback(done, total)
    finally:
        capture.release()

    columns = [
        "frame_index",
        "time_sec",
        "side",
        "confidence",
        "foot_x_px",
        "foot_y_px",
        "court_x_ft",
        "court_y_ft",
    ]
    return pd.DataFrame(rows, columns=columns)
