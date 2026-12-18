"""Extract court-filtered player poses from a video into a CSV file."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision.stages.pose import (
    CalibrationLoadError,
    OutputDirectoryError,
    run_pose,
)
from courtvision.video_io import VideoReadError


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
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from error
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

    def report_progress(done, _, message):
        if done % 50 == 0:
            print(message)

    try:
        result = run_pose(
            args.video,
            args.calibration,
            args.out,
            args.step,
            args.conf,
            args.imgsz,
            progress_callback=report_progress,
            force=args.force,
        )
    except CalibrationLoadError as error:
        print(
            f"Error: could not load calibration '{args.calibration}': {error}",
            file=sys.stderr,
        )
        return 1
    except VideoReadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(f"Error: could not load pose model: {error}", file=sys.stderr)
        return 1
    except OutputDirectoryError as error:
        print(
            f"Error: could not create output folder '{output_path.parent}': {error}",
            file=sys.stderr,
        )
        return 1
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

    processed_frames = result["frames_processed"]
    elapsed = result["elapsed_seconds"]
    print(f"Frames processed: {processed_frames}")
    print(f"Poses skipped because court mapping failed: {result['skipped_poses']}")
    print(f"Rows written: {result['rows_written']}")
    print(f"Total time: {elapsed:.2f} seconds")
    fps = processed_frames / elapsed if elapsed > 0 else 0.0
    print(f"Processing rate: {fps:.2f} frames/second")
    if result["interrupted"]:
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
