"""Extract merged tennis stroke events from a video with a local YOLOv8 model."""

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from ultralytics import YOLO

STROKE_CLASSES = frozenset(("backhand", "forehand", "serve"))
MERGE_GAP_FRAMES = 18
DEFAULT_CONFIDENCE = 0.45
DEFAULT_VIDEO = "data/sample_clips/sample4.mp4"
DEFAULT_MODEL = "models/strokedetection.pt"
DEFAULT_OUTPUT = "data/strokes.json"


def _confidence(value: str) -> float:
    try:
        confidence = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from error
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1")
    return confidence


def _nonnegative_int(value: str) -> int:
    try:
        frames = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from error
    if frames < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return frames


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
        x1, y1, x2, y2 = (
            float(value) for value in box.xyxy[0].tolist()
        )
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        priority = (y2, box_area, confidence)
        if best_priority is None or priority > best_priority:
            best_detection = (stroke, confidence)
            best_priority = priority

    return best_detection


def _merge_detections(
    detections: Iterable[tuple[int, str, float]],
    fps: float,
    merge_gap_frames: int = MERGE_GAP_FRAMES,
) -> list[dict[str, int | float | str]]:
    """Merge same-class detections within the configured frame gap."""
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    events = []
    current_event = None
    last_detection_frame = None

    def finish_event():
        if current_event is not None:
            events.append(
                {
                    "stroke": current_event["stroke"],
                    "start_frame": current_event["start_frame"],
                    "peak_frame": current_event["peak_frame"],
                    "end_frame": current_event["end_frame"],
                    "timestamp_sec": round(current_event["peak_frame"] / fps, 2),
                    "conf": round(current_event["conf"], 3),
                }
            )

    for frame_index, stroke, confidence in detections:
        starts_new_event = current_event is None
        if current_event is not None:
            starts_new_event = (
                stroke != current_event["stroke"]
                or frame_index - last_detection_frame > merge_gap_frames
            )

        if starts_new_event:
            finish_event()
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

    finish_event()
    return events


def _run(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    model_path = Path(args.model)
    output_path = Path(args.output)
    if not video_path.is_file():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1
    if not model_path.is_file() and not model_path.is_dir():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1
    if output_path.exists() and not args.force:
        print(
            f"Error: refusing to overwrite '{output_path}'. "
            "Pass --force to replace it.",
            file=sys.stderr,
        )
        return 1

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        print(f"Error: could not open video: {video_path}", file=sys.stderr)
        return 1
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(
            f"Error: could not create output folder "
            f"'{output_path.parent}': {error}",
            file=sys.stderr,
        )
        return 1

    model = YOLO(str(model_path))
    confidence = getattr(args, "conf", DEFAULT_CONFIDENCE)
    merge_gap_frames = getattr(args, "merge_gap_frames", MERGE_GAP_FRAMES)
    predict_args = {
        "source": str(video_path),
        "imgsz": 1280,
        "conf": confidence,
        "stream": True,
        "verbose": False,
    }
    device = getattr(args, "device", None)
    if device is None:
        predictions = model.predict(**predict_args)
    else:
        predictions = model.predict(**predict_args, device=device)

    detections = []
    frames_processed = 0
    for frame_index, result in enumerate(predictions):
        frames_processed += 1
        detection = _best_stroke_detection(result)
        if detection is not None:
            detections.append((frame_index, *detection))

    events = _merge_detections(
        detections,
        fps,
        merge_gap_frames=merge_gap_frames,
    )
    try:
        output_path.write_text(
            json.dumps(events, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as error:
        print(
            f"Error: could not write strokes JSON '{output_path}': {error}",
            file=sys.stderr,
        )
        return 1

    print(f"Frames processed: {frames_processed}")
    print(f"Hit events saved: {len(events)}")
    print(f"Results saved to '{output_path}'.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract merged tennis stroke events from a video."
    )
    parser.add_argument("--video", default=DEFAULT_VIDEO, help="Input video path.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLOv8 model path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON path.")
    parser.add_argument(
        "--conf",
        type=_confidence,
        default=DEFAULT_CONFIDENCE,
        help="Minimum detection confidence (default: 0.45).",
    )
    parser.add_argument(
        "--merge-gap-frames",
        type=_nonnegative_int,
        default=MERGE_GAP_FRAMES,
        help="Merge same-class detections within this many frames (default: 18).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "xpu", "npu"),
        default=None,
        help="Inference device (default: Ultralytics automatic selection).",
    )
    parser.add_argument("--force", action="store_true")
    return _run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
