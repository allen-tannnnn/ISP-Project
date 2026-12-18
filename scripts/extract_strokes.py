"""Extract merged tennis stroke events from a video with a local YOLOv8 model."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision.stages.strokes import (
    MERGE_GAP_FRAMES,
    OutputDirectoryError,
    VideoOpenError,
    run_strokes,
)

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

    try:
        result = run_strokes(
            video_path,
            model_path,
            output_path,
            getattr(args, "conf", DEFAULT_CONFIDENCE),
            getattr(args, "merge_gap_frames", MERGE_GAP_FRAMES),
            device=getattr(args, "device", None),
            force=args.force,
        )
    except VideoOpenError:
        print(f"Error: could not open video: {video_path}", file=sys.stderr)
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
            f"Error: could not write strokes JSON '{output_path}': {error}",
            file=sys.stderr,
        )
        return 1

    print(f"Frames processed: {result['frames_processed']}")
    print(f"Hit events saved: {result['rows_written']}")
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
