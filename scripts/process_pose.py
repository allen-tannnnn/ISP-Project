"""Extract court-filtered player poses from a video into a CSV file."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision.calibration import calibration_from_dict
from courtvision.detection import (
    POSE_KEYPOINT_NAMES,
    PoseDetector,
    classify_pose_players,
)
from courtvision.video_io import VideoReadError, iter_frames, open_video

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


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or greater")
    return number


def _confidence(value: str) -> float:
    try:
        confidence = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a number between 0 and 1"
        ) from error
    if not 0 <= confidence <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return confidence


def _run(args: argparse.Namespace) -> int:
    output_path = Path(args.out)
    if output_path.exists() and not args.force:
        print(
            f"Error: refusing to overwrite '{output_path}'. "
            "Pass --force to replace it.",
            file=sys.stderr,
        )
        return 1

    try:
        calibration_data = json.loads(
            Path(args.calibration).read_text(encoding="utf-8")
        )
        calibration = calibration_from_dict(calibration_data)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(
            f"Error: could not load calibration '{args.calibration}': {error}",
            file=sys.stderr,
        )
        return 1

    try:
        capture, metadata = open_video(args.video)
    except VideoReadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        detector = PoseDetector(conf=args.conf, imgsz=args.imgsz)
    except RuntimeError as error:
        capture.release()
        print(f"Error: could not load pose model: {error}", file=sys.stderr)
        return 1

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        capture.release()
        print(
            f"Error: could not create output folder "
            f"'{output_path.parent}': {error}",
            file=sys.stderr,
        )
        return 1

    processed_frames = 0
    rows_written = 0
    skipped_poses = 0
    interrupted = False
    started_at = time.perf_counter()
    open_mode = "w" if args.force else "x"
    try:
        with output_path.open(
            open_mode,
            newline="",
            encoding="utf-8",
        ) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            output_file.flush()
            try:
                for frame_index, frame in iter_frames(
                    capture,
                    skip_n=args.step,
                ):
                    poses = detector.detect_poses(frame)
                    kept, _excluded, skipped = classify_pose_players(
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
                        if rows_written % 50 == 0:
                            output_file.flush()

                    processed_frames += 1
                    if processed_frames % 50 == 0:
                        print(
                            f"Processed {processed_frames} frames "
                            f"(frame {frame_index})."
                        )
            except KeyboardInterrupt:
                interrupted = True
            finally:
                output_file.flush()
    except FileExistsError:
        print(
            f"Error: refusing to overwrite '{output_path}'. "
            "Pass --force to replace it.",
            file=sys.stderr,
        )
        return 1
    except OSError as error:
        print(
            f"Error: could not write output CSV '{output_path}': {error}",
            file=sys.stderr,
        )
        return 1
    finally:
        capture.release()

    elapsed = time.perf_counter() - started_at
    print(f"Frames processed: {processed_frames}")
    print(f"Poses skipped because court mapping failed: {skipped_poses}")
    print(f"Rows written: {rows_written}")
    print(f"Total time: {elapsed:.2f} seconds")
    fps = processed_frames / elapsed if elapsed > 0 else 0.0
    print(f"Processing rate: {fps:.2f} frames/second")
    if interrupted:
        print("Interrupted; partial results were saved.")
    else:
        print(f"Results saved to '{output_path}'.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract court-filtered player poses from a video."
    )
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("--calibration", required=True, help="Calibration JSON path.")
    parser.add_argument("--out", default="data/pose.csv")
    parser.add_argument("--step", type=_positive_int, default=4)
    parser.add_argument("--conf", type=_confidence, default=0.3)
    parser.add_argument("--imgsz", type=_positive_int, default=960)
    parser.add_argument("--force", action="store_true")
    return _run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
