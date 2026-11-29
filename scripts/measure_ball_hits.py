import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from courtvision.detection import BallDetector


RESULT_COLUMNS = [
    "frame_index",
    "detected",
    "confidence",
    "center_x",
    "center_y",
    "ball_visible",
    "correct",
]


def _read_score(path: Path) -> int:
    try:
        with path.open(newline="", encoding="utf-8-sig") as results_file:
            reader = csv.DictReader(results_file)
            if reader.fieldnames is None:
                raise ValueError("CSV is missing its header row.")
            missing_columns = set(RESULT_COLUMNS) - set(reader.fieldnames)
            if missing_columns:
                raise ValueError(
                    "CSV is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )
            rows = list(reader)
    except (OSError, csv.Error, UnicodeError, ValueError) as error:
        print(f"Error: could not read score CSV '{path}': {error}", file=sys.stderr)
        return 1

    skipped = 0
    scored = 0
    visible = 0
    detected = 0
    hits = 0
    misses = 0
    false_positives = 0

    for row_number, row in enumerate(rows, start=2):
        for column in ("detected", "ball_visible", "correct"):
            value = (row.get(column) or "").strip()
            allowed = {"0", "1", ""} if column != "detected" else {"0", "1"}
            if value not in allowed:
                print(
                    f"Error: invalid {column} value {value!r} on CSV row "
                    f"{row_number}; expected 0 or 1"
                    + (" or empty." if column != "detected" else "."),
                    file=sys.stderr,
                )
                return 1
            row[column] = value

        if not row["ball_visible"]:
            skipped += 1
            continue

        scored += 1
        is_visible = row["ball_visible"] == "1"
        is_detected = row["detected"] == "1"
        is_correct = row["correct"] == "1"
        if is_visible:
            visible += 1
        if is_detected:
            detected += 1

        if is_visible and is_detected and is_correct:
            hits += 1
        if is_visible and (
            not is_detected or row["correct"] == "0"
        ):
            misses += 1
        if is_detected and (row["correct"] == "0" or not is_visible):
            false_positives += 1

    print(f"Frames scored: {scored}")
    print(f"Frames with a visible ball: {visible}")
    print(f"Hits: {hits} (ball_visible=1 AND detected=1 AND correct=1)")
    print(
        f"Misses: {misses} "
        "(ball_visible=1 AND (detected=0 OR correct=0))"
    )
    print(
        f"False positives: {false_positives} "
        "(detected=1 AND (correct=0 OR ball_visible=0))"
    )
    print(f"Skipped rows (ball_visible empty): {skipped}")

    hit_denominator = hits + misses
    if hit_denominator == 0:
        print("Hit rate: no visible-ball frames scored")
    else:
        print(
            f"Hit rate: {hits / hit_denominator:.4f} "
            f"({hits} / {hit_denominator}; hits / (hits + misses))"
        )
    if detected == 0:
        print("Precision: n/a (hits / detected; detected=0)")
    else:
        print(
            f"Precision: {hits / detected:.4f} "
            f"({hits} / {detected}; hits / detected)"
        )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    if args.n < 1:
        print("Error: --n must be at least 1.", file=sys.stderr)
        return 1

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.out)
    results_path = output_dir / "results.csv"
    if results_path.exists() and not args.force:
        print(
            f"Error: refusing to overwrite '{results_path}'. "
            "Pass --force to replace it.",
            file=sys.stderr,
        )
        return 1
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(
            f"Error: could not create output folder '{output_dir}': {error}",
            file=sys.stderr,
        )
        return 1

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        print(f"Error: could not open video: {video_path}", file=sys.stderr)
        return 1

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    candidates = list(range(10, total_frames, 20))
    if len(candidates) < args.n:
        print(
            f"Only {len(candidates)} candidate frames are available; "
            f"using all of them (requested {args.n})."
        )
    random.Random(args.seed).shuffle(candidates)
    frame_indices = sorted(candidates[: args.n])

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

    rows = []
    try:
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                print(
                    f"Error: could not read video frame {frame_index}.",
                    file=sys.stderr,
                )
                return 1

            detection = detector.detect_ball(frame)
            if detection is None:
                row = {
                    "frame_index": frame_index,
                    "detected": 0,
                    "confidence": "",
                    "center_x": "",
                    "center_y": "",
                    "ball_visible": "",
                    "correct": "",
                }
            else:
                x1, y1, x2, y2 = detection["bbox"]
                center_x, center_y = detection["center"]
                confidence = detection["confidence"]
                cv2.rectangle(
                    frame,
                    (round(x1), round(y1)),
                    (round(x2), round(y2)),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"{confidence:.2f}",
                    (round(x1), max(0, round(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                row = {
                    "frame_index": frame_index,
                    "detected": 1,
                    "confidence": confidence,
                    "center_x": center_x,
                    "center_y": center_y,
                    "ball_visible": "",
                    "correct": "",
                }

            image_path = output_dir / f"eval_{frame_index:06d}.jpg"
            try:
                written = cv2.imwrite(str(image_path), frame)
            except cv2.error as error:
                print(
                    f"Error: could not save '{image_path}': {error}",
                    file=sys.stderr,
                )
                return 1
            if not written:
                print(f"Error: could not save '{image_path}'.", file=sys.stderr)
                return 1
            rows.append(row)
    finally:
        capture.release()

    try:
        with results_path.open("w", newline="", encoding="utf-8") as results_file:
            writer = csv.DictWriter(results_file, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as error:
        print(
            f"Error: could not write results CSV '{results_path}': {error}",
            file=sys.stderr,
        )
        return 1

    print(f"Evaluated {len(rows)} frames; results saved to '{results_path}'.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure ball detection hit rate on held-out video frames."
    )
    parser.add_argument("--video", help="Path to the input video.")
    parser.add_argument("--out", default="data/ball_eval")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--score",
        type=Path,
        metavar="CSV",
        help="Score an existing results CSV instead of evaluating a video.",
    )
    args = parser.parse_args()

    if args.score is not None:
        return _read_score(args.score)
    if not args.video:
        parser.error("--video is required unless --score is used.")
    return _evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
