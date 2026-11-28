import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from courtvision.video_io import VideoReadError, iter_frames, open_video


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or greater")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract sampled frames from a video as JPEG images."
    )
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument(
        "--out",
        default="data/ball_frames",
        help="Output directory (default: data/ball_frames).",
    )
    parser.add_argument(
        "--every",
        type=_positive_int,
        default=20,
        help="Save every Nth frame (default: 20).",
    )
    parser.add_argument(
        "--max",
        type=_positive_int,
        default=200,
        help="Maximum number of frames to save (default: 200).",
    )
    args = parser.parse_args()

    try:
        capture, _meta = open_video(args.video)
    except VideoReadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    output_dir = Path(args.out)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        capture.release()
        print(
            f"Error: could not create output folder '{output_dir}': {error}",
            file=sys.stderr,
        )
        return 1

    saved = 0
    try:
        for index, frame in iter_frames(capture, skip_n=args.every):
            output_path = output_dir / f"frame_{index:06d}.jpg"
            failure_detail = ""
            try:
                written = cv2.imwrite(
                    str(output_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
            except cv2.error as error:
                written = False
                failure_detail = f": {error}"
            if not written:
                print(
                    f"Error: failed to save frame {index} to "
                    f"'{output_path}'{failure_detail}.",
                    file=sys.stderr,
                )
                continue
            saved += 1
            if saved >= args.max:
                break
    finally:
        capture.release()

    print(f"Saved {saved} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
