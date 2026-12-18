"""Callable ball-detection video processing stage."""

import csv
import math
import time
from pathlib import Path

from courtvision.detection import BallDetector
from courtvision.video_io import iter_frames, open_video

RESULT_COLUMNS = [
    "frame_index",
    "time_sec",
    "detected",
    "confidence",
    "center_x_px",
    "center_y_px",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
]


class OutputDirectoryError(Exception):
    """Raised when the output directory cannot be created."""


def run_ball(
    video,
    out_csv,
    step,
    conf,
    imgsz,
    model,
    start_s=None,
    end_s=None,
    progress_callback=None,
    force=False,
):
    """Write sampled ball detections to CSV and return processing statistics."""
    output_path = Path(out_csv)
    if output_path.exists() and not force:
        raise FileExistsError(output_path)
    if start_s is not None and not math.isfinite(float(start_s)):
        raise ValueError("start_s must be finite.")
    if end_s is not None and not math.isfinite(float(end_s)):
        raise ValueError("end_s must be finite.")
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError("Invalid time range: end_s must be greater than start_s.")

    capture, metadata = open_video(video)
    try:
        detector = BallDetector(
            model_path=model,
            conf=conf,
            imgsz=imgsz,
        )
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise OutputDirectoryError(str(error)) from error

        total = sum(
            1
            for frame_index in range(0, metadata.frame_count, step)
            if (start_s is None or frame_index / metadata.fps >= start_s)
            and (end_s is None or frame_index / metadata.fps < end_s)
        )
        processed = 0
        interrupted = False
        started_at = time.perf_counter()
        try:
            with output_path.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                output_file.flush()
                try:
                    for frame_index, frame in iter_frames(capture, skip_n=step):
                        frame_time = frame_index / metadata.fps
                        if start_s is not None and frame_time < start_s:
                            continue
                        if end_s is not None and frame_time >= end_s:
                            break

                        detection = detector.detect_ball(frame)
                        if detection is None:
                            row = {
                                "frame_index": frame_index,
                                "time_sec": frame_time,
                                "detected": 0,
                                "confidence": "",
                                "center_x_px": "",
                                "center_y_px": "",
                                "bbox_x1": "",
                                "bbox_y1": "",
                                "bbox_x2": "",
                                "bbox_y2": "",
                            }
                        else:
                            x1, y1, x2, y2 = detection["bbox"]
                            center_x, center_y = detection["center"]
                            row = {
                                "frame_index": frame_index,
                                "time_sec": frame_time,
                                "detected": 1,
                                "confidence": detection["confidence"],
                                "center_x_px": center_x,
                                "center_y_px": center_y,
                                "bbox_x1": x1,
                                "bbox_y1": y1,
                                "bbox_x2": x2,
                                "bbox_y2": y2,
                            }

                        writer.writerow(row)
                        processed += 1
                        if processed % 25 == 0:
                            output_file.flush()
                        if progress_callback is not None and processed % 25 == 0:
                            progress_callback(
                                processed,
                                total,
                                f"Processed {processed} frames.",
                            )
                except KeyboardInterrupt:
                    interrupted = True
                finally:
                    output_file.flush()
        finally:
            elapsed = time.perf_counter() - started_at

        if progress_callback is not None and (processed == 0 or processed % 25 != 0):
            progress_callback(
                processed,
                total,
                f"Processed {processed} frames.",
            )

        expected = total if not interrupted else processed
        return {
            "output_path": output_path,
            "rows_written": processed,
            "elapsed_seconds": elapsed,
            "frames_processed": processed,
            "frames_skipped": max(0, expected - processed),
            "interrupted": interrupted,
        }
    finally:
        capture.release()
