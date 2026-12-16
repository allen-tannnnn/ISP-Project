"""Render court-analysis annotations onto a video."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.calibration import draw_court_overlay
from courtvision.detection import POSE_KEYPOINT_NAMES, POSE_SKELETON_EDGES

_BALL_COLUMNS = ("frame_index", "x", "y", "status")
_PLAYER_COLUMNS = ("frame_index", "side", "foot_x_px", "foot_y_px")
_BOUNCE_COLUMNS = ("frame_index", "x_px", "y_px", "call")
_POSE_BASE_COLUMNS = ("frame_index", "time_sec", "side")
_POSE_COLUMNS = _POSE_BASE_COLUMNS + tuple(
    column
    for name in POSE_KEYPOINT_NAMES
    for column in (f"{name}_x", f"{name}_y", f"{name}_c")
)
_BALL_COLOR = (0, 255, 255)
_RAW_BALL_COLOR = (255, 0, 255)
_REJECTED_BALL_COLOR = (0, 0, 255)
_PREDICTED_BALL_COLOR = (255, 128, 0)
_INTERPOLATED_BALL_COLOR = (255, 255, 0)
_PLAYER_COLORS = {"near": (255, 128, 0), "far": (255, 0, 255)}
_POSE_COLORS = {"near": (255, 0, 0), "far": (0, 0, 255)}
_BOUNCE_COLORS = {
    "in": (0, 255, 0),
    "close": (0, 255, 255),
    "out": (0, 0, 255),
}


def _number(name: str, value: float, *, allow_zero: bool = True) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not np.isfinite(result) or result < 0 or (not allow_zero and result == 0):
        requirement = "positive" if not allow_zero else "nonnegative"
        raise ValueError(f"{name} must be a finite {requirement} number.")
    return result


def _validate_columns(
    df: pd.DataFrame,
    required: tuple[str, ...],
    layer_name: str,
) -> None:
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(
            f"{layer_name} data is missing required columns: "
            + ", ".join(sorted(missing))
        )


def validate_pose_df(pose_df: pd.DataFrame) -> None:
    """Validate the pose CSV schema without modifying the input frame."""
    _validate_columns(pose_df, _POSE_COLUMNS, "Pose CSV")


def validate_strokes(
    strokes: list[dict[str, object]] | None,
) -> list[dict[str, object]] | None:
    """Validate precomputed stroke events without modifying the input list."""
    if strokes is None:
        return None
    if not isinstance(strokes, list):
        raise ValueError("Stroke events must be a list.")  # noqa: TRY004

    for index, event in enumerate(strokes):
        if not isinstance(event, dict):
            raise ValueError(  # noqa: TRY004
                f"Stroke item {index} must be an object."
            )
        for key in ("stroke", "start_frame", "end_frame", "conf"):
            if key not in event:
                raise ValueError(
                    f"Stroke item {index} is missing required key '{key}'."
                )
        if not isinstance(event["stroke"], str):
            raise ValueError(  # noqa: TRY004
                f"Stroke item {index} key 'stroke' must be a string."
            )
        for key in ("start_frame", "end_frame", "peak_frame"):
            if key == "peak_frame" and key not in event:
                continue
            if type(event[key]) is not int:
                raise ValueError(f"Stroke item {index} key '{key}' must be an integer.")
        if event["end_frame"] < event["start_frame"]:
            raise ValueError(
                f"Stroke item {index} key 'end_frame' must be greater than "
                "or equal to 'start_frame'."
            )
        confidence = event["conf"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(  # noqa: TRY004
                f"Stroke item {index} key 'conf' must be a finite number."
            )
        try:
            finite_confidence = math.isfinite(confidence)
        except OverflowError:
            finite_confidence = False
        if not finite_confidence:
            raise ValueError(f"Stroke item {index} key 'conf' must be a finite number.")
    return strokes


def _draw_stroke_labels(
    frame: np.ndarray,
    active_strokes: list[dict[str, object]],
    scale: float,
) -> None:
    height, width = frame.shape[:2]
    padding = min(max(1, int(round(5 * scale))), max(0, (min(width, height) - 1) // 4))
    margin = min(max(0, int(round(8 * scale))), max(0, width - 1))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(2 * scale)))

    for label_index, event in enumerate(
        sorted(
            active_strokes,
            key=lambda item: (item["start_frame"], item["stroke"]),
        )
    ):
        text = f"{event['stroke']} {event['conf']:.2f}"
        font_scale = 0.6 * scale
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness,
        )
        available_width = max(1, width - margin - 2 * padding)
        if text_width > available_width:
            font_scale *= available_width / text_width
            (text_width, text_height), baseline = cv2.getTextSize(
                text,
                font,
                font_scale,
                thickness,
            )
        available_height = max(1, height - 2 * padding)
        text_block_height = max(1, text_height + baseline)
        if text_block_height > available_height:
            font_scale *= available_height / text_block_height
            (text_width, text_height), baseline = cv2.getTextSize(
                text,
                font,
                font_scale,
                thickness,
            )

        rect_width = min(width - margin, text_width + 2 * padding)
        rect_height = min(height, text_height + baseline + 2 * padding)
        x0 = min(margin, width - rect_width)
        row_step = rect_height + max(1, int(round(3 * scale)))
        y0 = min(
            margin + label_index * row_step,
            height - rect_height,
        )
        x1 = x0 + rect_width - 1
        y1 = y0 + rect_height - 1
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 0), thickness=cv2.FILLED)
        cv2.putText(
            frame,
            text,
            (x0 + padding, y1 - padding - baseline),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def _pose_tracks(
    pose_df: pd.DataFrame,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    validate_pose_df(pose_df)
    if pose_df.empty:
        return {}

    sides = pose_df["side"].fillna("").astype(str).str.lower().to_numpy()
    all_times = pd.to_numeric(
        pose_df["time_sec"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    tracks = {}
    for side in _POSE_COLORS:
        side_mask = sides == side
        times = all_times[side_mask]
        finite_times = np.isfinite(times)
        times = times[finite_times]
        order = np.argsort(times, kind="stable")
        side_tracks = {}
        for name in POSE_KEYPOINT_NAMES:
            values = []
            for suffix in ("x", "y", "c"):
                column = f"{name}_{suffix}"
                side_values = pd.to_numeric(
                    pose_df.loc[side_mask, column],
                    errors="coerce",
                ).to_numpy(dtype=float, na_value=np.nan)
                values.append(side_values[finite_times][order])
            side_tracks[name] = (
                times[order],
                values[0],
                values[1],
                values[2],
            )
        tracks[side] = side_tracks
    return tracks


def _interpolate_pose_keypoint(
    track: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    time_s: float,
) -> tuple[float, float, float] | None:
    times, xs, ys, confidences = track
    if not len(times) or time_s < times[0] or time_s > times[-1]:
        return None

    right = int(np.searchsorted(times, time_s, side="left"))
    if right < len(times) and abs(times[right] - time_s) <= 1e-9:
        values = (xs[right], ys[right], confidences[right])
        if np.isfinite(values).all():
            return tuple(float(value) for value in values)
        return None
    if right == 0 or right == len(times):
        return None

    left = right - 1
    gap = times[right] - times[left]
    if gap <= 0 or gap > 0.3 + 1e-9:
        return None
    endpoints = (
        xs[left],
        ys[left],
        confidences[left],
        xs[right],
        ys[right],
        confidences[right],
    )
    if not np.isfinite(endpoints).all():
        return None

    fraction = (time_s - times[left]) / gap
    return tuple(
        float(start + fraction * (end - start))
        for start, end in (
            (xs[left], xs[right]),
            (ys[left], ys[right]),
            (confidences[left], confidences[right]),
        )
    )


def _make_track(
    frame_indices: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid = np.asarray(valid, dtype=bool).copy()
    finite_frames = np.isfinite(frame_indices)
    valid &= finite_frames & np.isfinite(x_values) & np.isfinite(y_values)
    invalid_frames = np.unique(frame_indices[finite_frames & ~valid])

    order = np.argsort(frame_indices[valid], kind="stable")
    frames = frame_indices[valid][order]
    xs = x_values[valid][order]
    ys = y_values[valid][order]
    if frames.size:
        keep = np.r_[frames[1:] != frames[:-1], True]
        frames, xs, ys = frames[keep], xs[keep], ys[keep]
        invalid_frames = invalid_frames[~np.isin(invalid_frames, frames)]
    return frames, xs, ys, invalid_frames


def _is_blocked(blocked_frames: np.ndarray, frame_index: float) -> bool:
    position = int(np.searchsorted(blocked_frames, frame_index))
    for candidate in (position - 1, position):
        if (
            0 <= candidate < len(blocked_frames)
            and abs(blocked_frames[candidate] - frame_index) <= 1e-6
        ):
            return True
    return False


def _interpolate_position(
    track: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    frame_index: float,
    max_gap_frames: float,
) -> tuple[float, float] | None:
    frames, xs, ys, blocked_frames = track
    if _is_blocked(blocked_frames, frame_index) or not len(frames):
        return None

    right = int(np.searchsorted(frames, frame_index, side="left"))
    if right < len(frames) and abs(frames[right] - frame_index) <= 1e-6:
        return float(xs[right]), float(ys[right])
    if right == 0 or right == len(frames):
        return None

    left = right - 1
    gap = frames[right] - frames[left]
    if gap > max_gap_frames + 1e-9:
        return None
    fraction = (frame_index - frames[left]) / gap
    return (
        float(xs[left] + fraction * (xs[right] - xs[left])),
        float(ys[left] + fraction * (ys[right] - ys[left])),
    )


def _ball_track(
    ball_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _validate_columns(ball_df, _BALL_COLUMNS, "Ball")
    frames = pd.to_numeric(ball_df["frame_index"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    xs = pd.to_numeric(ball_df["x"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    ys = pd.to_numeric(ball_df["y"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    statuses = ball_df["status"].fillna("missing").astype(str).str.lower()
    valid_status = (
        (statuses != "missing") & ~statuses.str.startswith("rejected")
    ).to_numpy()
    return _make_track(frames, xs, ys, valid_status)


def _raw_ball_diagnostics(
    raw_df: pd.DataFrame | None,
    diagnostics: Sequence[dict[str, object]] | None,
) -> dict[int, list[dict[str, object]]]:
    result: dict[int, list[dict[str, object]]] = {}
    if diagnostics is not None:
        for item in diagnostics:
            try:
                frame_index = int(item["frame_index"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            candidates = item.get("candidates", [])
            if isinstance(candidates, list):
                result[frame_index] = [
                    candidate for candidate in candidates if isinstance(candidate, dict)
                ]
        return result
    if raw_df is None or raw_df.empty:
        return result
    _validate_columns(
        raw_df,
        ("frame_index", "detected", "center_x_px", "center_y_px"),
        "Raw ball",
    )
    for row in raw_df.itertuples(index=False):
        values = row._asdict()
        try:
            is_detected = float(values.get("detected", 0)) == 1
        except (TypeError, ValueError, OverflowError):
            is_detected = False
        if not is_detected:
            continue
        frame_index = int(values["frame_index"])
        confidence = values.get("confidence")
        if confidence is not None and pd.isna(confidence):
            confidence = None
        result[frame_index] = [
            {
                "center": [
                    float(values["center_x_px"]),
                    float(values["center_y_px"]),
                ],
                "confidence": confidence,
                "decision": "raw",
                "rejection_reason": None,
            }
        ]
    return result


def _player_tracks(
    players_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    _validate_columns(players_df, _PLAYER_COLUMNS, "Player")
    tracks = {}
    sides = players_df["side"].fillna("").astype(str).str.lower()
    for side in _PLAYER_COLORS:
        side_rows = players_df.loc[sides == side]
        frames = pd.to_numeric(
            side_rows["frame_index"],
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan)
        xs = pd.to_numeric(
            side_rows["foot_x_px"],
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan)
        ys = pd.to_numeric(
            side_rows["foot_y_px"],
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan)
        tracks[side] = _make_track(frames, xs, ys, np.ones(len(side_rows), dtype=bool))
    return tracks


def _bounce_events(bounces_df: pd.DataFrame) -> list[tuple[float, float, float, str]]:
    _validate_columns(bounces_df, _BOUNCE_COLUMNS, "Bounce")
    frames = pd.to_numeric(bounces_df["frame_index"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    xs = pd.to_numeric(bounces_df["x_px"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    ys = pd.to_numeric(bounces_df["y_px"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    calls = bounces_df["call"].fillna("").astype(str).str.lower().to_numpy()
    valid = np.isfinite(frames) & np.isfinite(xs) & np.isfinite(ys)
    return [
        (float(frame), float(x), float(y), call)
        for frame, x, y, call, is_valid in zip(frames, xs, ys, calls, valid)
        if is_valid and call in _BOUNCE_COLORS
    ]


def _draw_faded_circle(
    frame: np.ndarray,
    center: tuple[int, int],
    color: tuple[int, int, int],
    radius: int,
    brightness: float,
) -> None:
    overlay = frame.copy()
    faded_color = tuple(round(channel * brightness) for channel in color)
    cv2.circle(overlay, center, radius, faded_color, thickness=cv2.FILLED)
    cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, dst=frame)


def render_overlay(
    video_path,
    out_path,
    ball_df=None,
    players_df=None,
    bounces_df=None,
    start_s=0.0,
    end_s=None,
    max_height=720,
    trail_s=0.3,
    bounce_hold_s=1.0,
    progress_callback: Callable[[int, int], None] | None = None,
    pose_df: pd.DataFrame | None = None,
    strokes: list[dict[str, object]] | None = None,
    raw_detections_df: pd.DataFrame | None = None,
    ball_diagnostics: Sequence[dict[str, object]] | None = None,
    homography: np.ndarray | None = None,
) -> dict[str, object]:
    """Render ball, player, bounce, pose, and optional stroke annotations."""
    stroke_events = validate_strokes(strokes)
    start_s = _number("start_s", start_s)
    trail_s = _number("trail_s", trail_s)
    bounce_hold_s = _number("bounce_hold_s", bounce_hold_s)
    if (
        isinstance(max_height, bool)
        or not isinstance(max_height, (int, np.integer))
        or max_height < 1
    ):
        raise ValueError("max_height must be a positive integer.")

    input_path = Path(video_path)
    output_path = Path(out_path)
    try:
        if input_path.resolve() == output_path.resolve():
            raise ValueError("out_path must not overwrite the input video.")
    except OSError:
        pass

    capture = cv2.VideoCapture(str(input_path))
    writer = None
    temporary_paths: list[Path] = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {input_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if (
            not np.isfinite(fps)
            or fps <= 0
            or frame_count <= 0
            or width <= 0
            or height <= 0
        ):
            raise ValueError("Video has no readable frames or valid frame rate.")

        duration_s = frame_count / fps
        if end_s is None:
            end_s = duration_s
        else:
            end_s = _number("end_s", end_s)
        if end_s <= start_s or start_s >= duration_s or end_s > duration_s + 1e-9:
            raise ValueError(
                f"Invalid time range: expected 0 <= start < end <= "
                f"{duration_s:.3f} seconds."
            )
        if end_s - start_s > 60.0:
            raise ValueError("The requested overlay range cannot exceed 60 seconds.")

        start_frame = int(math.ceil(start_s * fps - 1e-9))
        end_frame = min(frame_count, int(math.ceil(end_s * fps - 1e-9)))
        total_frames = end_frame - start_frame
        if total_frames <= 0:
            raise ValueError("The selected time range contains no video frames.")

        ball_track = _ball_track(ball_df) if ball_df is not None else None
        raw_ball_frames = _raw_ball_diagnostics(
            raw_detections_df,
            ball_diagnostics,
        )
        ball_status_by_frame: dict[int, str] = {}
        if ball_df is not None and "status" in ball_df:
            frame_values = pd.to_numeric(
                ball_df["frame_index"],
                errors="coerce",
            ).to_numpy(dtype=float, na_value=np.nan)
            for frame_value, state in zip(
                frame_values,
                ball_df["status"].fillna("missing").astype(str),
            ):
                if np.isfinite(frame_value):
                    ball_status_by_frame[int(frame_value)] = state.lower()
        player_tracks = _player_tracks(players_df) if players_df is not None else None
        pose_tracks = (
            _pose_tracks(pose_df) if pose_df is not None and not pose_df.empty else None
        )
        bounce_events = _bounce_events(bounces_df) if bounces_df is not None else []

        output_path.parent.mkdir(parents=True, exist_ok=True)
        raw_fd, raw_name = tempfile.mkstemp(
            prefix=f".{output_path.stem}_",
            suffix=".mp4",
            dir=str(output_path.parent),
        )
        os.close(raw_fd)
        raw_path = Path(raw_name)
        temporary_paths.append(raw_path)

        if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise RuntimeError(f"Could not seek to frame {start_frame}.")

        first_ok, first_frame = capture.read()
        if not first_ok or first_frame is None:
            raise RuntimeError(f"Could not read video frame {start_frame}.")

        scale = min(1.0, max_height / float(first_frame.shape[0]))
        output_width = max(1, int(round(first_frame.shape[1] * scale)))
        output_height = max(1, int(round(first_frame.shape[0] * scale)))
        writer = cv2.VideoWriter(
            str(raw_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (output_width, output_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_path}")

        frames_written = 0
        try:
            frame = first_frame
            for frame_index in range(start_frame, end_frame):
                if frame_index != start_frame:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Could not read video frame {frame_index}.")

                if scale < 1.0:
                    if homography is not None:
                        frame = draw_court_overlay(
                            frame,
                            homography,
                            color=(0, 200, 255),
                            thickness=1,
                            show_labels=False,
                        )
                    frame = cv2.resize(
                        frame,
                        (output_width, output_height),
                        interpolation=cv2.INTER_AREA,
                    )
                elif homography is not None:
                    frame = draw_court_overlay(
                        frame,
                        homography,
                        color=(0, 200, 255),
                        thickness=1,
                        show_labels=False,
                    )

                for candidate in raw_ball_frames.get(frame_index, []):
                    center = candidate.get("center")
                    if not isinstance(center, (tuple, list)) or len(center) != 2:
                        continue
                    try:
                        raw_center = (
                            round(float(center[0]) * scale),
                            round(float(center[1]) * scale),
                        )
                    except (TypeError, ValueError, OverflowError):
                        continue
                    decision = str(candidate.get("decision", "raw")).lower()
                    rejected = decision == "rejected"
                    color = _REJECTED_BALL_COLOR if rejected else _RAW_BALL_COLOR
                    radius = max(2, round(4 * scale))
                    cv2.circle(frame, raw_center, radius, color, thickness=1)
                    if rejected:
                        cv2.drawMarker(
                            frame,
                            raw_center,
                            color,
                            markerType=cv2.MARKER_TILTED_CROSS,
                            markerSize=max(4, round(8 * scale)),
                            thickness=1,
                        )
                    confidence = candidate.get("confidence")
                    reason = candidate.get("rejection_reason")
                    if confidence is not None:
                        label = f"{float(confidence):.2f}"
                        if reason:
                            label += f" {str(reason)[:12]}"
                        cv2.putText(
                            frame,
                            label,
                            (max(0, raw_center[0] + radius), max(10, raw_center[1])),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.25, 0.3 * scale),
                            color,
                            1,
                            cv2.LINE_AA,
                        )

                if ball_track is not None:
                    current_ball = _interpolate_position(
                        ball_track,
                        frame_index,
                        0.2 * fps,
                    )
                    if current_ball is not None:
                        if trail_s > 0:
                            first_trail_frame = max(
                                0,
                                int(math.ceil(frame_index - trail_s * fps - 1e-9)),
                            )
                            for trail_frame in range(
                                first_trail_frame,
                                frame_index,
                            ):
                                position = _interpolate_position(
                                    ball_track,
                                    trail_frame,
                                    0.2 * fps,
                                )
                                if position is None:
                                    continue
                                age_s = (frame_index - trail_frame) / fps
                                brightness = max(0.08, 1.0 - age_s / trail_s)
                                center = tuple(
                                    int(round(value * scale)) for value in position
                                )
                                _draw_faded_circle(
                                    frame,
                                    center,
                                    _BALL_COLOR,
                                    max(1, int(round(2 * scale))),
                                    brightness,
                                )
                        center = tuple(
                            int(round(value * scale)) for value in current_ball
                        )
                        current_status = ball_status_by_frame.get(
                            frame_index,
                            "interpolated",
                        )
                        ball_color = {
                            "predicted": _PREDICTED_BALL_COLOR,
                            "interpolated": _INTERPOLATED_BALL_COLOR,
                        }.get(current_status, _BALL_COLOR)
                        cv2.circle(
                            frame,
                            center,
                            max(2, int(round(5 * scale))),
                            ball_color,
                            thickness=(
                                max(1, int(round(2 * scale)))
                                if current_status == "predicted"
                                else cv2.FILLED
                            ),
                        )

                if (
                    raw_detections_df is not None
                    or ball_diagnostics is not None
                    or homography is not None
                ):
                    cv2.putText(
                        frame,
                        "raw magenta | rejected red | accepted yellow | interpolated cyan | predicted orange",
                        (
                            max(4, round(8 * scale)),
                            max(12, round(18 * scale)),
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.25, 0.35 * scale),
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                if player_tracks is not None:
                    for side, track in player_tracks.items():
                        position = _interpolate_position(
                            track,
                            frame_index,
                            0.6 * fps,
                        )
                        if position is None:
                            continue
                        center = tuple(int(round(value * scale)) for value in position)
                        cv2.circle(
                            frame,
                            center,
                            max(4, int(round(9 * scale))),
                            _PLAYER_COLORS[side],
                            thickness=max(1, int(round(2 * scale))),
                        )

                if pose_tracks is not None:
                    frame_time = frame_index / fps
                    for side, keypoint_tracks in pose_tracks.items():
                        keypoints = {
                            name: _interpolate_pose_keypoint(track, frame_time)
                            for name, track in keypoint_tracks.items()
                        }
                        color = _POSE_COLORS[side]
                        for start_name, end_name in POSE_SKELETON_EDGES:
                            start = keypoints[start_name]
                            end = keypoints[end_name]
                            if (
                                start is not None
                                and end is not None
                                and start[2] >= 0.3
                                and end[2] >= 0.3
                            ):
                                cv2.line(
                                    frame,
                                    (
                                        int(round(start[0] * scale)),
                                        int(round(start[1] * scale)),
                                    ),
                                    (
                                        int(round(end[0] * scale)),
                                        int(round(end[1] * scale)),
                                    ),
                                    color,
                                    thickness=max(1, int(round(2 * scale))),
                                )
                        for point in keypoints.values():
                            if point is None or point[2] < 0.3:
                                continue
                            center = (
                                int(round(point[0] * scale)),
                                int(round(point[1] * scale)),
                            )
                            cv2.circle(
                                frame,
                                center,
                                max(1, int(round(2 * scale))),
                                color,
                                thickness=cv2.FILLED,
                            )

                for bounce_frame, x_value, y_value, call in bounce_events:
                    age_frames = frame_index - bounce_frame
                    if age_frames < 0 or age_frames >= bounce_hold_s * fps:
                        continue
                    center = (
                        int(round(x_value * scale)),
                        int(round(y_value * scale)),
                    )
                    color = _BOUNCE_COLORS[call]
                    radius = max(2, int(round(6 * scale)))
                    cv2.circle(
                        frame,
                        center,
                        radius,
                        color,
                        thickness=cv2.FILLED,
                    )
                    cv2.putText(
                        frame,
                        call,
                        (max(0, center[0] + radius + 2), max(12, center[1])),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.3, 0.4 * scale),
                        color,
                        max(1, int(round(scale))),
                        cv2.LINE_AA,
                    )

                if stroke_events:
                    active_strokes = [
                        event
                        for event in stroke_events
                        if event["start_frame"] <= frame_index <= event["end_frame"]
                    ]
                    if active_strokes:
                        _draw_stroke_labels(frame, active_strokes, scale)

                writer.write(frame)
                frames_written += 1
                if progress_callback is not None:
                    progress_callback(frames_written, total_frames)
        finally:
            writer.release()
            writer = None

        if frames_written != total_frames:
            raise RuntimeError(
                f"Overlay render wrote {frames_written} of {total_frames} frames."
            )
        if not raw_path.is_file() or raw_path.stat().st_size == 0:
            raise RuntimeError("The temporary overlay video was not written.")

        warning = None
        ffmpeg = shutil.which("ffmpeg")
        final_temp_path = raw_path
        if ffmpeg is not None:
            encoded_fd, encoded_name = tempfile.mkstemp(
                prefix=f".{output_path.stem}_h264_",
                suffix=".mp4",
                dir=str(output_path.parent),
            )
            os.close(encoded_fd)
            encoded_path = Path(encoded_name)
            temporary_paths.append(encoded_path)
            command = [
                ffmpeg,
                "-y",
                "-i",
                str(raw_path),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-movflags",
                "+faststart",
                str(encoded_path),
            ]
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    "ffmpeg timed out while encoding the overlay."
                ) from error
            if (
                completed.returncode != 0
                or not encoded_path.is_file()
                or encoded_path.stat().st_size == 0
            ):
                details = (completed.stderr or "").strip()
                raise RuntimeError(
                    "ffmpeg could not encode the overlay as H.264"
                    + (f": {details[-500:]}" if details else ".")
                )
            final_temp_path = encoded_path
        else:
            warning = (
                "ffmpeg was not found; the overlay was saved with mp4v and "
                "may not play in all browsers."
            )

        os.replace(final_temp_path, output_path)
        return {
            "out_path": str(output_path),
            "frames_written": frames_written,
            "warning": warning,
        }
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
