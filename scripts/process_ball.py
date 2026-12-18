import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision.stages.ball import (
    OutputDirectoryError,
    run_ball,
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
        result = run_ball(
            args.video,
            args.out,
            args.step,
            args.conf,
            args.imgsz,
            args.model,
            start_s=args.start_s,
            end_s=args.end_s,
            progress_callback=report_progress,
            force=args.force,
        )
    except VideoReadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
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
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    processed = result["frames_processed"]
    skipped = result["frames_skipped"]
    elapsed = result["elapsed_seconds"]
    print(f"Frames saved: {result['rows_written']}")
    print(f"Frames skipped due to read failures: {skipped}")
    print(f"Total time: {elapsed:.2f} seconds")
    fps = processed / elapsed if elapsed > 0 else 0.0
    print(f"Processing rate: {fps:.2f} frames/second")
    if result["interrupted"]:
        print("Interrupted; partial results were saved.")
    else:
        print(f"Results saved to '{output_path}'.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Process a video and write pixel-coordinate ball detections."
    )
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("--out", default="data/ball_detections.csv")
    parser.add_argument("--step", type=_positive_int, default=2)
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--conf", type=_confidence, default=0.15)
    parser.add_argument("--imgsz", type=_positive_int, default=1280)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--start-s", type=float, default=None)
    parser.add_argument("--end-s", type=float, default=None)
    return _run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
