import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision.ball_tracking import clean_ball_track, summarize_track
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
    "tracking_x_px",
    "tracking_y_px",
    "tracking_status",
    "rejection_reason",
    "prediction_x_px",
    "prediction_y_px",
    "prediction_distance_px",
    "selected_candidate_index",
    "trajectory_discontinuity",
    "trajectory_event",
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
    diagnostics_path = (
        Path(args.diagnostics)
        if args.diagnostics
        else output_path.with_suffix(".diagnostics.jsonl")
    )
    if output_path.resolve() == diagnostics_path.resolve():
        print(
            "Error: diagnostics output must differ from the ball CSV path.",
            file=sys.stderr,
        )
        return 1
    existing_outputs = [
        path for path in (output_path, diagnostics_path) if path.exists()
    ]
    if existing_outputs and not args.force:
        print(
            f"Error: refusing to overwrite '{existing_outputs[0]}'. "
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
            conf=args.candidate_conf,
            imgsz=args.imgsz,
        )
    except RuntimeError as error:
        capture.release()
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        capture.release()
        print(
            f"Error: could not create output folder '{output_path.parent}': {error}",
            file=sys.stderr,
        )
        return 1

    raw_rows: list[dict[str, object]] = []
    candidate_rows: list[list[dict[str, object]]] = []
    skipped = 0
    interrupted = False
    started_at = time.perf_counter()
    try:
        try:
            for frame_index, frame in iter_frames(capture, skip_n=args.step):
                frame_candidates = detector.detect_ball_candidates(
                    frame,
                    conf=args.candidate_conf,
                    imgsz=args.imgsz,
                )
                candidate_rows.append(frame_candidates)
                raw_detection = max(
                    frame_candidates,
                    key=lambda item: item["confidence"],
                    default=None,
                )
                row: dict[str, object] = {
                    "frame_index": frame_index,
                    "time_sec": frame_index / metadata.fps,
                    "detected": int(raw_detection is not None),
                    "confidence": "",
                    "center_x_px": "",
                    "center_y_px": "",
                    "bbox_x1": "",
                    "bbox_y1": "",
                    "bbox_x2": "",
                    "bbox_y2": "",
                }
                if raw_detection is not None:
                    x1, y1, x2, y2 = raw_detection["bbox"]
                    center_x, center_y = raw_detection["center"]
                    row.update(
                        confidence=raw_detection["confidence"],
                        center_x_px=center_x,
                        center_y_px=center_y,
                        bbox_x1=x1,
                        bbox_y1=y1,
                        bbox_x2=x2,
                        bbox_y2=y2,
                    )
                raw_rows.append(row)
                if len(raw_rows) % 50 == 0:
                    print(f"Processed {len(raw_rows)} frames.")
        except KeyboardInterrupt:
            interrupted = True

        raw_df = pd.DataFrame(raw_rows, columns=RESULT_COLUMNS[:10])
        tracked = clean_ball_track(
            raw_df,
            fps=metadata.fps,
            candidates=candidate_rows,
            min_confidence=args.conf,
            stationary_radius_px=args.stationary_radius_px,
            stationary_min_s=args.stationary_seconds,
            stationary_max_gap_s=args.stationary_max_gap_seconds,
            max_gap_s=args.max_gap_seconds,
            prediction_max_s=args.prediction_max_seconds,
            prediction_gate_px=args.prediction_gate_px,
            prediction_speed_scale=args.prediction_speed_scale,
            reacquisition_max_s=args.reacquisition_max_seconds,
        )
        diagnostics = tracked.attrs["diagnostics"]
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            for index, raw_row in enumerate(raw_rows):
                writer.writerow(
                    {
                        **raw_row,
                        "tracking_x_px": _csv_value(tracked.iloc[index]["x"]),
                        "tracking_y_px": _csv_value(tracked.iloc[index]["y"]),
                        "tracking_status": tracked.iloc[index]["status"],
                        "rejection_reason": tracked.iloc[index]["rejection_reason"],
                        "prediction_x_px": _csv_value(
                            tracked.iloc[index]["prediction_x_px"]
                        ),
                        "prediction_y_px": _csv_value(
                            tracked.iloc[index]["prediction_y_px"]
                        ),
                        "prediction_distance_px": _csv_value(
                            tracked.iloc[index]["prediction_distance_px"]
                        ),
                        "selected_candidate_index": (
                            ""
                            if int(tracked.iloc[index]["selected_candidate_index"]) < 0
                            else int(tracked.iloc[index]["selected_candidate_index"])
                        ),
                        "trajectory_discontinuity": int(
                            tracked.iloc[index]["trajectory_discontinuity"]
                        ),
                        "trajectory_event": tracked.iloc[index]["trajectory_event"],
                    }
                )
        with diagnostics_path.open("w", encoding="utf-8", newline="\n") as file:
            for diagnostic in diagnostics:
                file.write(
                    json.dumps(
                        diagnostic,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
    except OSError as error:
        print(
            f"Error: could not write ball results: {error}",
            file=sys.stderr,
        )
        capture.release()
        return 1
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"Error: could not validate ball detections: {error}", file=sys.stderr)
        capture.release()
        return 1
    finally:
        capture.release()

    if not interrupted:
        expected = (metadata.frame_count + args.step - 1) // args.step
        skipped = max(0, expected - len(raw_rows))

    elapsed = time.perf_counter() - started_at
    print(f"Frames saved: {len(raw_rows)}")
    print(f"Frames skipped due to read failures: {skipped}")
    print(f"Track summary: {summarize_track(tracked)}")
    print(f"Total time: {elapsed:.2f} seconds")
    fps = len(raw_rows) / elapsed if elapsed > 0 else 0.0
    print(f"Processing rate: {fps:.2f} frames/second")
    if interrupted:
        print("Interrupted; partial results were saved.")
    else:
        print(f"Results saved to '{output_path}'.")
        print(f"Frame diagnostics saved to '{diagnostics_path}'.")
    return 0


def _csv_value(value: object) -> object:
    if pd.isna(value):
        return ""
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Process a video and write pixel-coordinate ball detections."
    )
    parser.add_argument("--video", required=True, help="Path to the input video.")
    parser.add_argument("--out", default="data/ball_detections.csv")
    parser.add_argument("--step", type=_positive_int, default=2)
    parser.add_argument("--model", default="models/best.pt")
    parser.add_argument(
        "--conf",
        type=_confidence,
        default=0.15,
        help="Minimum tracking confidence; raw candidate scores are preserved.",
    )
    parser.add_argument(
        "--candidate-conf",
        type=_confidence,
        default=0.01,
        help="YOLO inference floor; tracking applies --conf afterwards.",
    )
    parser.add_argument("--imgsz", type=_positive_int, default=1280)
    parser.add_argument("--diagnostics", help="Per-frame JSONL diagnostics output.")
    parser.add_argument("--stationary-radius-px", type=float, default=2.0)
    parser.add_argument("--stationary-seconds", type=float, default=0.45)
    parser.add_argument("--stationary-max-gap-seconds", type=float, default=1.0)
    parser.add_argument("--max-gap-seconds", type=float, default=0.2)
    parser.add_argument("--prediction-max-seconds", type=float, default=0.25)
    parser.add_argument("--prediction-gate-px", type=float, default=12.0)
    parser.add_argument("--prediction-speed-scale", type=float, default=1.75)
    parser.add_argument("--reacquisition-max-seconds", type=float, default=0.5)
    parser.add_argument("--force", action="store_true")
    return _run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
