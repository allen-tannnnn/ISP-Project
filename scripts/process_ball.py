import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision.detection import BallDetector
from courtvision.video_io import VideoReadError, iter_frames, open_video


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

    try:
        capture, metadata = open_video(args.video)
    except VideoReadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        detector = BallDetector(
            model_path=args.model,
            conf=args.conf,
            imgsz=args.imgsz,
        )
    except RuntimeError as error:
        capture.release()
        print(f"Error: {error}", file=sys.stderr)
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

    processed = 0
    skipped = 0
    interrupted = False
    started_at = time.perf_counter()
    try:
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            output_file.flush()
            try:
                for frame_index, frame in iter_frames(
                    capture,
                    skip_n=args.step,
                ):
                    detection = detector.detect_ball(frame)
                    if detection is None:
                        row = {
                            "frame_index": frame_index,
                            "time_sec": frame_index / metadata.fps,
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
                            "time_sec": frame_index / metadata.fps,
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
                    if processed % 50 == 0:
                        output_file.flush()
                        print(f"Processed {processed} frames.")
            except KeyboardInterrupt:
                interrupted = True
            finally:
                output_file.flush()
    except OSError as error:
        print(f"Error: could not write output CSV '{output_path}': {error}", file=sys.stderr)
        capture.release()
        return 1
    finally:
        capture.release()

    if not interrupted:
        expected = (metadata.frame_count + args.step - 1) // args.step
        skipped = max(0, expected - processed)

    elapsed = time.perf_counter() - started_at
    print(f"Frames saved: {processed}")
    print(f"Frames skipped due to read failures: {skipped}")
    print(f"Total time: {elapsed:.2f} seconds")
    fps = processed / elapsed if elapsed > 0 else 0.0
    print(f"Processing rate: {fps:.2f} frames/second")
    if interrupted:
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
    return _run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
