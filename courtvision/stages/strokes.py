"""Callable tennis-stroke extraction stage."""

import json
import math
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import cv2
from ultralytics import YOLO

STROKE_CLASSES = frozenset(("backhand", "forehand", "serve"))
MERGE_GAP_FRAMES = 18


class OutputDirectoryError(Exception):
    """Raised when the output directory cannot be created."""


class VideoOpenError(Exception):
    """Raised when OpenCV cannot open the input video."""


def _best_stroke_detection(result) -> tuple[str, float] | None:
    """Return the closest supported stroke detection in a frame."""
    boxes = result.boxes
    if boxes is None:
        return None

    names = result.names
    best_detection = None
    best_priority = None
    for box in boxes:
        class_index = int(box.cls.item())
        if isinstance(names, Mapping):
            stroke = names.get(class_index)
        else:
            stroke = names[class_index]
        if not isinstance(stroke, str):
            continue
        stroke = stroke.strip().lower()
        if stroke not in STROKE_CLASSES:
            continue

        confidence = float(box.conf.item())
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        priority = (y2, box_area, confidence)
        if best_priority is None or priority > best_priority:
            best_detection = (stroke, confidence)
            best_priority = priority

    return best_detection


def _iter_merged_events(
    detections: Iterable[tuple[int, str, float]],
    fps: float,
    merge_gap_frames: int = MERGE_GAP_FRAMES,
):
    """Yield merged events as soon as the next event boundary is known."""
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    current_event = None
    last_detection_frame = None

    for frame_index, stroke, confidence in detections:
        starts_new_event = current_event is None
        if current_event is not None:
            starts_new_event = (
                stroke != current_event["stroke"]
                or frame_index - last_detection_frame > merge_gap_frames
            )

        if starts_new_event:
            if current_event is not None:
                yield {
                    "stroke": current_event["stroke"],
                    "start_frame": current_event["start_frame"],
                    "peak_frame": current_event["peak_frame"],
                    "end_frame": current_event["end_frame"],
                    "timestamp_sec": round(current_event["peak_frame"] / fps, 2),
                    "conf": round(current_event["conf"], 3),
                }
            current_event = {
                "stroke": stroke,
                "start_frame": frame_index,
                "peak_frame": frame_index,
                "end_frame": frame_index,
                "conf": confidence,
            }
        else:
            current_event["end_frame"] = frame_index
            if confidence > current_event["conf"]:
                current_event["peak_frame"] = frame_index
                current_event["conf"] = confidence
        last_detection_frame = frame_index

    if current_event is not None:
        yield {
            "stroke": current_event["stroke"],
            "start_frame": current_event["start_frame"],
            "peak_frame": current_event["peak_frame"],
            "end_frame": current_event["end_frame"],
            "timestamp_sec": round(current_event["peak_frame"] / fps, 2),
            "conf": round(current_event["conf"], 3),
        }


def _merge_detections(
    detections: Iterable[tuple[int, str, float]],
    fps: float,
    merge_gap_frames: int = MERGE_GAP_FRAMES,
) -> list[dict[str, int | float | str]]:
    """Merge same-class detections within the configured frame gap."""
    return list(_iter_merged_events(detections, fps, merge_gap_frames))


def _write_event(output_file, event, encoder, event_count):
    encoded = encoder.encode(event).replace("\n", "\n  ")
    output_file.write(("\n  " if event_count == 0 else ",\n  ") + encoded)


def run_strokes(
    video,
    model,
    out_json,
    conf,
    merge_gap_frames,
    device=None,
    progress_callback=None,
    force=False,
):
    """Extract and incrementally write merged stroke events to JSON."""
    video_path = Path(video)
    model_path = Path(model)
    output_path = Path(out_json)
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    if not model_path.is_file() and not model_path.is_dir():
        raise FileNotFoundError(f"model not found: {model_path}")
    if output_path.exists() and not force:
        raise FileExistsError(output_path)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoOpenError(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OutputDirectoryError(str(error)) from error
    started_at = time.perf_counter()
    detector = YOLO(str(model_path))
    predict_args = {
        "source": str(video_path),
        "imgsz": 1280,
        "conf": conf,
        "stream": True,
        "verbose": False,
    }
    if device is None:
        predictions = detector.predict(**predict_args)
    else:
        predictions = detector.predict(**predict_args, device=device)

    frames_processed = 0

    def detections():
        nonlocal frames_processed
        for frame_index, result in enumerate(predictions):
            frames_processed += 1
            if progress_callback is not None and frames_processed % 25 == 0:
                progress_callback(
                    frames_processed,
                    total,
                    f"Processed {frames_processed} frames.",
                )
            detection = _best_stroke_detection(result)
            if detection is not None:
                yield (frame_index, *detection)

    event_count = 0
    encoder = json.JSONEncoder(indent=2)
    try:
        mode = "w" if force else "x"
        with output_path.open(mode, encoding="utf-8", newline="") as output_file:
            output_file.write("[")
            output_file.flush()
            try:
                for event in _iter_merged_events(
                    detections(),
                    fps,
                    merge_gap_frames=merge_gap_frames,
                ):
                    _write_event(output_file, event, encoder, event_count)
                    event_count += 1
                    if event_count % 25 == 0:
                        output_file.flush()
                output_file.write("\n]" if event_count else "]")
                output_file.write("\n")
            finally:
                output_file.flush()
    finally:
        elapsed = time.perf_counter() - started_at

    if progress_callback is not None and (
        frames_processed == 0 or frames_processed % 25 != 0
    ):
        progress_callback(
            frames_processed,
            total,
            f"Processed {frames_processed} frames.",
        )

    return {
        "output_path": output_path,
        "rows_written": event_count,
        "elapsed_seconds": elapsed,
        "frames_processed": frames_processed,
    }
