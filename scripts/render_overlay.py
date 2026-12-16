"""Create an annotated overlay video from saved detections and calibration."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from courtvision.ball_tracking import (
    bounces_to_court,
    detect_bounces,
    validated_ball_track,
)
from courtvision.calibration import calibration_from_dict
from courtvision.overlay import render_overlay, validate_pose_df, validate_strokes
from courtvision.video_io import VideoReadError, open_video

_BALL_COLUMNS = {
    "frame_index",
    "time_sec",
    "detected",
    "center_x_px",
    "center_y_px",
}


def _run(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    ball_path = Path(args.ball_csv)
    calibration_path = Path(args.calibration)
    players_path = Path(args.players_csv) if args.players_csv else None
    pose_csv = getattr(args, "pose_csv", None)
    pose_path = Path(pose_csv) if pose_csv else None
    strokes_json = getattr(args, "strokes_json", None)
    strokes_path = Path(strokes_json) if strokes_json else None
    inputs = [
        ("video", video_path),
        ("ball CSV", ball_path),
        ("calibration", calibration_path),
    ]
    if players_path is not None:
        inputs.append(("players CSV", players_path))
    if pose_path is not None:
        inputs.append(("pose CSV", pose_path))
    if strokes_path is not None:
        inputs.append(("stroke JSON", strokes_path))
    for label, path in inputs:
        if not path.is_file():
            print(f"Error: {label} not found: {path}", file=sys.stderr)
            return 1

    strokes = None
    if strokes_path is not None:
        try:
            strokes = validate_strokes(
                json.loads(strokes_path.read_text(encoding="utf-8-sig"))
            )
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
        ) as error:
            print(f"Error: could not read stroke JSON: {error}", file=sys.stderr)
            return 1

    output_path = Path(args.out)
    if output_path.exists() and not args.force:
        print(
            f"Error: refusing to overwrite '{output_path}'. "
            "Pass --force to replace it.",
            file=sys.stderr,
        )
        return 1

    try:
        detections = pd.read_csv(ball_path)
        missing_columns = _BALL_COLUMNS.difference(detections.columns)
        if missing_columns:
            raise ValueError(
                "Ball CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
        players = pd.read_csv(players_path) if players_path is not None else None
        poses = pd.read_csv(pose_path) if pose_path is not None else None
        if poses is not None:
            validate_pose_df(poses)
        calibration_data = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
        homography = calibration_from_dict(calibration_data)["H"]
        diagnostics_path = getattr(args, "diagnostics", None)
        ball_diagnostics = None
        if diagnostics_path:
            with Path(diagnostics_path).open(
                "r",
                encoding="utf-8-sig",
            ) as diagnostics_file:
                ball_diagnostics = [
                    json.loads(line) for line in diagnostics_file if line.strip()
                ]
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        print(f"Error: could not read input data: {error}", file=sys.stderr)
        return 1

    try:
        capture, metadata = open_video(video_path)
    except VideoReadError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    capture.release()

    try:
        cleaned = validated_ball_track(
            detections,
            fps=metadata.fps,
        )
        candidates = detect_bounces(cleaned)
        mapped_bounces = bounces_to_court(candidates, homography)
        result = render_overlay(
            video_path,
            output_path,
            ball_df=cleaned,
            players_df=players,
            bounces_df=mapped_bounces,
            pose_df=poses,
            start_s=args.start,
            end_s=args.end,
            strokes=strokes,
            raw_detections_df=detections,
            ball_diagnostics=ball_diagnostics,
            homography=homography,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Error: could not render overlay: {error}", file=sys.stderr)
        return 1

    print(
        f"Overlay saved to '{result['out_path']}' ({result['frames_written']} frames)."
    )
    if result["warning"]:
        print(f"Warning: {result['warning']}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render an annotated overlay video from detections."
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--ball-csv", required=True, help="Ball detections CSV.")
    parser.add_argument("--players-csv", help="Optional player detections CSV.")
    parser.add_argument("--pose-csv", help="Optional pose detections CSV.")
    parser.add_argument(
        "--strokes-json",
        help="Optional precomputed stroke events JSON.",
    )
    parser.add_argument("--calibration", required=True, help="Calibration JSON.")
    parser.add_argument(
        "--diagnostics",
        help="Optional per-frame JSONL diagnostics from process_ball.",
    )
    parser.add_argument("--out", default="data/overlay.mp4", help="Output video path.")
    parser.add_argument(
        "--start", type=float, default=0.0, help="Start time in seconds."
    )
    parser.add_argument("--end", type=float, help="End time in seconds.")
    parser.add_argument("--force", action="store_true", help="Overwrite the output.")
    return _run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
