"""Callable court-filtered pose processing stage."""

import csv
import json
import time
from pathlib import Path

from courtvision.calibration import calibration_from_dict
from courtvision.detection import (
    POSE_KEYPOINT_NAMES,
    PoseDetector,
    classify_pose_players,
)
from courtvision.video_io import iter_frames, open_video

RESULT_COLUMNS = [
    "frame_index",
    "time_sec",
    "side",
    "court_x_ft",
    "court_y_ft",
    "foot_source",
    *[
        column
        for name in POSE_KEYPOINT_NAMES
        for column in (f"{name}_x", f"{name}_y", f"{name}_c")
    ],
]


class CalibrationLoadError(Exception):
    """Raised when a calibration file cannot be loaded or validated."""


class OutputDirectoryError(Exception):
    """Raised when the output directory cannot be created."""


def run_pose(
    video,
    calibration_path,
    out_csv,
    step,
    conf,
    imgsz,
    progress_callback=None,
    force=False,
):
    """Write court-filtered pose detections to CSV and return statistics."""
    output_path = Path(out_csv)
    if output_path.exists() and not force:
        raise FileExistsError(output_path)

    try:
        calibration_data = json.loads(
            Path(calibration_path).read_text(encoding="utf-8")
        )
        calibration = calibration_from_dict(calibration_data)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise CalibrationLoadError(str(error)) from error

    capture, metadata = open_video(video)
    try:
        detector = PoseDetector(conf=conf, imgsz=imgsz)
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise OutputDirectoryError(str(error)) from error

        processed_frames = 0
        rows_written = 0
        skipped_poses = 0
        interrupted = False
        total = (metadata.frame_count + step - 1) // step
        started_at = time.perf_counter()
        try:
            open_mode = "w" if force else "x"
            with output_path.open(
                open_mode,
                newline="",
                encoding="utf-8",
            ) as output_file:
                writer = csv.DictWriter(output_file, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                output_file.flush()
                try:
                    for frame_index, frame in iter_frames(capture, skip_n=step):
                        poses = detector.detect_poses(frame)
                        kept, _, skipped = classify_pose_players(
                            poses,
                            calibration["H"],
                        )
                        skipped_poses += len(skipped)

                        for pose in kept:
                            row = {
                                "frame_index": frame_index,
                                "time_sec": frame_index / metadata.fps,
                                "side": pose["side"],
                                "court_x_ft": pose["court_x_ft"],
                                "court_y_ft": pose["court_y_ft"],
                                "foot_source": pose["foot_source"],
                            }
                            keypoints = pose.get("keypoints", {})
                            for name in POSE_KEYPOINT_NAMES:
                                point = keypoints.get(name)
                                if point is None:
                                    row[f"{name}_x"] = ""
                                    row[f"{name}_y"] = ""
                                    row[f"{name}_c"] = ""
                                else:
                                    x, y, confidence = point
                                    row[f"{name}_x"] = x
                                    row[f"{name}_y"] = y
                                    row[f"{name}_c"] = confidence
                            writer.writerow(row)
                            rows_written += 1
                            if rows_written % 25 == 0:
                                output_file.flush()

                        processed_frames += 1
                        if processed_frames % 25 == 0 and progress_callback is not None:
                            progress_callback(
                                processed_frames,
                                total,
                                f"Processed {processed_frames} frames "
                                f"(frame {frame_index}).",
                            )
                except KeyboardInterrupt:
                    interrupted = True
                finally:
                    output_file.flush()
        finally:
            elapsed = time.perf_counter() - started_at

        if progress_callback is not None and (
            processed_frames == 0 or processed_frames % 25 != 0
        ):
            frame_label = frame_index if processed_frames else "none"
            progress_callback(
                processed_frames,
                total,
                f"Processed {processed_frames} frames (frame {frame_label}).",
            )

        return {
            "output_path": output_path,
            "rows_written": rows_written,
            "elapsed_seconds": elapsed,
            "frames_processed": processed_frames,
            "skipped_poses": skipped_poses,
            "interrupted": interrupted,
        }
    finally:
        capture.release()
