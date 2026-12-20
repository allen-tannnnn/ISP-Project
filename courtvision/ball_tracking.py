"""Clean pixel-coordinate ball detections from sampled video frames."""

import numpy as np
import pandas as pd

from courtvision.calibration import pixel_to_court
from courtvision.detection import POSE_KEYPOINT_NAMES

_STATUSES = (
    "detected",
    "rejected_jump",
    "rejected_stationary",
    "interpolated",
    "missing",
)

_HIT_COLUMNS = [
    "frame_index",
    "time_sec",
    "side",
    "hitting_wrist",
    "ball_x_px",
    "ball_y_px",
    "angle_deg",
    "wrist_dist_torso",
]
_HIT_BALL_COLUMNS = ("frame_index", "time_sec", "x", "y", "status")
_HIT_POSE_COLUMNS = ("time_sec", "side") + tuple(
    f"{name}_{suffix}"
    for name in POSE_KEYPOINT_NAMES
    for suffix in ("x", "y", "c")
)


def _finite_nonnegative(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite nonnegative number.") from error
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite nonnegative number.")
    return number


def clean_ball_track(
    df: pd.DataFrame,
    fps: float,
    max_speed_px_s: float = 6000,
    stationary_radius_px: float = 6,
    stationary_min_s: float = 1.0,
    max_gap_s: float = 0.2,
) -> pd.DataFrame:
    """Reject stationary/jump detections and interpolate short gaps.

    All time-based decisions use the input ``time_sec`` values; ``fps`` is
    validated for callers that also use it to interpret the video.
    """
    try:
        frame_rate = float(fps)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("fps must be a finite positive number.") from error
    if not np.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("fps must be a finite positive number.")

    max_speed_px_s = _finite_nonnegative("max_speed_px_s", max_speed_px_s)
    stationary_radius_px = _finite_nonnegative(
        "stationary_radius_px",
        stationary_radius_px,
    )
    stationary_min_s = _finite_nonnegative("stationary_min_s", stationary_min_s)
    max_gap_s = _finite_nonnegative("max_gap_s", max_gap_s)

    times = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    detected_values = pd.to_numeric(df["detected"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    center_x = pd.to_numeric(df["center_x_px"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    center_y = pd.to_numeric(df["center_y_px"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    valid = (
        (detected_values == 1)
        & np.isfinite(times)
        & np.isfinite(center_x)
        & np.isfinite(center_y)
    )
    row_count = len(df)
    status = np.full(row_count, "missing", dtype=object)
    status[valid] = "detected"

    def reject_stationary_run(indices: list[int]) -> None:
        if not indices:
            return
        duration = times[indices[-1]] - times[indices[0]]
        if duration < stationary_min_s:
            return
        median_x = float(np.median(center_x[indices]))
        median_y = float(np.median(center_y[indices]))
        distances = np.hypot(
            center_x[indices] - median_x,
            center_y[indices] - median_y,
        )
        if np.all(distances <= stationary_radius_px):
            status[indices] = "rejected_stationary"

    stationary_run: list[int] = []
    for index in range(row_count):
        if not valid[index]:
            reject_stationary_run(stationary_run)
            stationary_run = []
            continue
        if stationary_run:
            time_gap = times[index] - times[stationary_run[-1]]
            if time_gap <= 0 or time_gap > 0.3:
                reject_stationary_run(stationary_run)
                stationary_run = []
        stationary_run.append(index)
    reject_stationary_run(stationary_run)

    accepted: list[int] = []
    for index in range(row_count):
        if status[index] != "detected":
            continue
        if not accepted:
            accepted.append(index)
            continue

        previous = accepted[-1]
        time_gap = times[index] - times[previous]
        if time_gap > 1.0:
            accepted.append(index)
            continue

        distance = float(
            np.hypot(
                center_x[index] - center_x[previous],
                center_y[index] - center_y[previous],
            )
        )
        speed = distance / time_gap if time_gap > 0 else float("inf")
        if speed > max_speed_px_s:
            status[index] = "rejected_jump"
        else:
            accepted.append(index)

    cleaned_x = np.full(row_count, np.nan, dtype=float)
    cleaned_y = np.full(row_count, np.nan, dtype=float)
    accepted_mask = status == "detected"
    cleaned_x[accepted_mask] = center_x[accepted_mask]
    cleaned_y[accepted_mask] = center_y[accepted_mask]

    for left, right in zip(accepted, accepted[1:]):
        time_gap = times[right] - times[left]
        if time_gap <= 0 or time_gap > max_gap_s:
            continue
        for index in range(left + 1, right):
            if status[index] != "missing":
                continue
            fraction = (times[index] - times[left]) / time_gap
            if 0 <= fraction <= 1:
                cleaned_x[index] = (
                    center_x[left] + fraction * (center_x[right] - center_x[left])
                )
                cleaned_y[index] = (
                    center_y[left] + fraction * (center_y[right] - center_y[left])
                )
                status[index] = "interpolated"

    result = df.copy(deep=True)
    result["status"] = status
    result["x"] = cleaned_x
    result["y"] = cleaned_y
    return result


def summarize_track(df: pd.DataFrame) -> dict[str, int]:
    """Return counts for each track status and the total number of rows."""
    counts = df["status"].value_counts()
    summary = {status: int(counts.get(status, 0)) for status in _STATUSES}
    summary["total_rows"] = len(df)
    return summary


_BOUNCE_COLUMNS = [
    "frame_index",
    "time_sec",
    "x_px",
    "y_px",
    "drop_px",
    "rise_px",
]


_SPEED_COLUMNS = [
    "start_frame",
    "end_frame",
    "dt_s",
    "distance_ft",
    "speed_mph",
    "kind",
]


def estimate_speeds(
    bounces_df: pd.DataFrame,
    fps_or_times=None,
    require_opposite_sides: bool = True,
    min_distance_ft: float = 20.0,
    max_dt_s: float = 2.0,
) -> pd.DataFrame:
    """Estimate horizontal speed between consecutive on-court bounces."""
    min_distance_ft = _finite_nonnegative("min_distance_ft", min_distance_ft)
    max_dt_s = _finite_nonnegative("max_dt_s", max_dt_s)
    pair_counts = {
        "total": max(0, len(bounces_df) - 1),
        "excluded": 0,
        "same_side": 0,
        "too_short": 0,
        "too_long_in_time": 0,
        "off_court": 0,
    }
    if len(bounces_df) < 2:
        result = pd.DataFrame(columns=_SPEED_COLUMNS)
        result.attrs["pair_counts"] = pair_counts
        return result

    ordered = bounces_df.copy(deep=True)
    ordered["_speed_time_sec"] = pd.to_numeric(
        ordered["time_sec"],
        errors="coerce",
    )
    ordered = ordered.sort_values("_speed_time_sec", kind="stable")
    frame_values = (
        ordered["frame_index"].to_numpy()
        if "frame_index" in ordered
        else ordered.index.to_numpy()
    )
    times = ordered["_speed_time_sec"].to_numpy(dtype=float, na_value=np.nan)
    x_values = pd.to_numeric(
        ordered["court_x_ft"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    y_values = pd.to_numeric(
        ordered["court_y_ft"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    on_court = ordered["on_court"].fillna(False).to_numpy(dtype=bool)

    estimates = []
    for index in range(len(ordered) - 1):
        dt_s = times[index + 1] - times[index]
        coordinates = (
            x_values[index],
            y_values[index],
            x_values[index + 1],
            y_values[index + 1],
        )
        if (
            not on_court[index]
            or not on_court[index + 1]
            or not np.isfinite(coordinates).all()
        ):
            pair_counts["off_court"] += 1
            continue
        if (
            not np.isfinite((times[index], times[index + 1])).all()
            or dt_s <= 0
            or dt_s >= max_dt_s
        ):
            pair_counts["too_long_in_time"] += 1
            continue

        distance_ft = float(
            np.hypot(
                x_values[index + 1] - x_values[index],
                y_values[index + 1] - y_values[index],
            )
        )
        if distance_ft < min_distance_ft:
            pair_counts["too_short"] += 1
            continue
        if require_opposite_sides and (
            (y_values[index] < 39.0) == (y_values[index + 1] < 39.0)
        ):
            pair_counts["same_side"] += 1
            continue

        estimates.append(
            {
                "start_frame": frame_values[index],
                "end_frame": frame_values[index + 1],
                "dt_s": dt_s,
                "distance_ft": distance_ft,
                "speed_mph": distance_ft / dt_s * 0.681818,
                "kind": "bounce_to_bounce",
            }
        )

    pair_counts["excluded"] = sum(
        pair_counts[reason]
        for reason in ("same_side", "too_short", "too_long_in_time", "off_court")
    )
    result = pd.DataFrame(estimates, columns=_SPEED_COLUMNS)
    result.attrs["pair_counts"] = pair_counts
    return result


def detect_bounces(
    df: pd.DataFrame,
    min_drop_px: float = 25,
    min_rise_px: float = 25,
    window_s: float = 0.15,
    min_gap_s: float = 0.3,
) -> pd.DataFrame:
    """Find local y maxima that have sufficient fall and rise around them."""
    if df.empty:
        return pd.DataFrame(columns=_BOUNCE_COLUMNS)

    min_drop_px = _finite_nonnegative("min_drop_px", min_drop_px)
    min_rise_px = _finite_nonnegative("min_rise_px", min_rise_px)
    window_s = _finite_nonnegative("window_s", window_s)
    min_gap_s = _finite_nonnegative("min_gap_s", min_gap_s)

    times = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    x_values = pd.to_numeric(df["x"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    y_values = pd.to_numeric(df["y"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    eligible_status = df["status"].isin(("detected", "interpolated")).to_numpy()
    finite_positions = np.flatnonzero(
        eligible_status
        & np.isfinite(times)
        & np.isfinite(x_values)
        & np.isfinite(y_values)
    )
    if finite_positions.size < 3:
        return pd.DataFrame(columns=_BOUNCE_COLUMNS)

    order = np.argsort(times[finite_positions], kind="stable")
    positions = finite_positions[order]
    sample_times = times[positions]
    sample_x = x_values[positions]
    sample_y = y_values[positions]

    segment_bounds = []
    segment_start = 0
    for index in range(1, len(positions)):
        if sample_times[index] - sample_times[index - 1] > 0.1 + 1e-12:
            segment_bounds.append((segment_start, index))
            segment_start = index
    segment_bounds.append((segment_start, len(positions)))

    smoothed_y = np.full(len(positions), np.nan, dtype=float)
    for start, end in segment_bounds:
        smoothed_y[start:end] = (
            pd.Series(sample_y[start:end])
            .rolling(window=3, center=True, min_periods=1)
            .median()
            .to_numpy()
        )

    candidates = []
    for start, end in segment_bounds:
        segment_times = sample_times[start:end]
        segment_smooth = smoothed_y[start:end]
        index = 0
        while index < len(segment_times):
            plateau_end = index
            while (
                plateau_end + 1 < len(segment_times)
                and segment_smooth[plateau_end + 1] == segment_smooth[index]
            ):
                plateau_end += 1

            if index > 0 and plateau_end < len(segment_times) - 1:
                peak = segment_smooth[index]
                left = segment_smooth[index - 1]
                right = segment_smooth[plateau_end + 1]
                is_local_maximum = (
                    peak >= left
                    and peak >= right
                    and (peak > left or peak > right)
                )
                if is_local_maximum:
                    plateau_positions = range(start + index, start + plateau_end + 1)
                    center = (index + plateau_end) / 2
                    candidate = max(
                        plateau_positions,
                        key=lambda position: (
                            sample_y[position],
                            -abs(position - (start + center)),
                        ),
                    )

                    candidate_offset = candidate - start
                    candidate_time = sample_times[candidate]
                    before_target = candidate_time - window_s
                    after_target = candidate_time + window_s
                    before_offset = (
                        np.searchsorted(
                            segment_times[:candidate_offset],
                            before_target,
                            side="right",
                        )
                        - 1
                    )
                    after_offset = candidate_offset + 1 + np.searchsorted(
                        segment_times[candidate_offset + 1 :],
                        after_target,
                        side="left",
                    )

                    if (
                        before_offset >= 0
                        and after_offset < len(segment_times)
                    ):
                        before_time = segment_times[before_offset]
                        after_time = segment_times[after_offset]
                        if (
                            before_target - before_time <= 0.05 + 1e-12
                            and after_time - after_target <= 0.05 + 1e-12
                        ):
                            before_position = start + before_offset
                            after_position = start + after_offset
                            drop = smoothed_y[candidate] - smoothed_y[before_position]
                            rise = smoothed_y[candidate] - smoothed_y[after_position]
                            if drop >= min_drop_px and rise >= min_rise_px:
                                candidates.append(
                                    {
                                        "position": candidate,
                                        "frame_index": df.iloc[
                                            positions[candidate]
                                        ]["frame_index"],
                                        "time_sec": candidate_time,
                                        "x_px": sample_x[candidate],
                                        "y_px": sample_y[candidate],
                                        "drop_px": drop,
                                        "rise_px": rise,
                                    }
                                )
            index = plateau_end + 1

    if not candidates:
        return pd.DataFrame(columns=_BOUNCE_COLUMNS)

    candidates.sort(key=lambda candidate: candidate["time_sec"])
    groups = []
    for candidate in candidates:
        if (
            not groups
            or candidate["time_sec"] - groups[-1][-1]["time_sec"] > min_gap_s
        ):
            groups.append([candidate])
        else:
            groups[-1].append(candidate)

    bounces = [
        max(group, key=lambda candidate: candidate["y_px"])
        for group in groups
    ]
    return pd.DataFrame(bounces, columns=_BOUNCE_COLUMNS)


def prepare_bounce_data(
    detections: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean ball detections and detect bounce candidates using clip timing."""
    required_columns = {
        "frame_index",
        "time_sec",
        "detected",
        "center_x_px",
        "center_y_px",
    }
    missing_columns = required_columns.difference(detections.columns)
    if missing_columns:
        raise ValueError(
            "Ball detections CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    frame_indices = pd.to_numeric(
        detections["frame_index"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    times = pd.to_numeric(
        detections["time_sec"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    valid_fps_rows = np.isfinite(frame_indices) & np.isfinite(times) & (times > 0)
    fps_values = frame_indices[valid_fps_rows] / times[valid_fps_rows]
    fps_values = fps_values[np.isfinite(fps_values) & (fps_values > 0)]
    fps = float(np.median(fps_values)) if fps_values.size else 60.0
    cleaned = clean_ball_track(detections, fps=fps)
    return cleaned, detect_bounces(cleaned)


def _hit_empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=_HIT_COLUMNS)


def _validate_hit_columns(
    frame: pd.DataFrame,
    required: tuple[str, ...],
    label: str,
) -> None:
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(
            f"{label} is missing required columns: "
            + ", ".join(sorted(missing))
        )


def _nearest_sample(
    times: np.ndarray,
    target_time: float,
    start: int,
    stop: int,
) -> int | None:
    if start >= stop:
        return None
    insertion = int(np.searchsorted(times, target_time, side="left"))
    candidates = [
        index
        for index in (insertion - 1, insertion)
        if start <= index < stop
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda index: (
            abs(times[index] - target_time),
            times[index],
        ),
    )


def _window_has_small_gaps(times: np.ndarray) -> bool:
    return len(times) >= 2 and bool(np.all(np.diff(times) <= 0.1 + 1e-12))


def _pose_hit_tracks(
    pose_df: pd.DataFrame,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    sides = pose_df["side"].fillna("").astype(str).str.lower().to_numpy()
    all_times = pd.to_numeric(
        pose_df["time_sec"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    tracks = {}
    for side in ("near", "far"):
        row_positions = np.flatnonzero(
            (sides == side) & np.isfinite(all_times)
        )
        order = np.argsort(all_times[row_positions], kind="stable")
        row_positions = row_positions[order]
        times = all_times[row_positions]
        side_tracks = {}
        for name in (
            "left_wrist",
            "right_wrist",
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
        ):
            values = []
            for suffix in ("x", "y", "c"):
                values.append(
                    pd.to_numeric(
                        pose_df[f"{name}_{suffix}"].iloc[row_positions],
                        errors="coerce",
                    ).to_numpy(dtype=float, na_value=np.nan)
                )
            side_tracks[name] = (
                times,
                values[0],
                values[1],
                values[2],
            )
        tracks[side] = side_tracks
    return tracks


def _interpolate_pose_keypoint(
    track: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    time_sec: float,
) -> tuple[float, float, float] | None:
    times, xs, ys, confidences = track
    if not len(times) or time_sec < times[0] or time_sec > times[-1]:
        return None

    right = int(np.searchsorted(times, time_sec, side="left"))
    if right < len(times) and abs(times[right] - time_sec) <= 1e-9:
        values = (xs[right], ys[right], confidences[right])
        if np.isfinite(values).all():
            return tuple(float(value) for value in values)
        return None
    if right == 0 or right == len(times):
        return None

    left = right - 1
    gap = times[right] - times[left]
    endpoints = (
        xs[left],
        ys[left],
        confidences[left],
        xs[right],
        ys[right],
        confidences[right],
    )
    if gap <= 0 or gap > 0.3 + 1e-12 or not np.isfinite(endpoints).all():
        return None

    fraction = (time_sec - times[left]) / gap
    return tuple(
        float(start + fraction * (end - start))
        for start, end in (
            (xs[left], xs[right]),
            (ys[left], ys[right]),
            (confidences[left], confidences[right]),
        )
    )


def _hit_side_measurement(
    tracks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    time_sec: float,
    ball_x: float,
    ball_y: float,
    max_wrist_dist_torso: float,
) -> tuple[str, float, float] | None:
    keypoints = {
        name: _interpolate_pose_keypoint(track, time_sec)
        for name, track in tracks.items()
    }
    torso_points = (
        keypoints["left_shoulder"],
        keypoints["right_shoulder"],
        keypoints["left_hip"],
        keypoints["right_hip"],
    )
    if any(point is None or point[2] < 0.3 for point in torso_points):
        return None

    left_shoulder, right_shoulder, left_hip, right_hip = torso_points
    shoulder_midpoint = (
        (left_shoulder[0] + right_shoulder[0]) / 2.0,
        (left_shoulder[1] + right_shoulder[1]) / 2.0,
    )
    hip_midpoint = (
        (left_hip[0] + right_hip[0]) / 2.0,
        (left_hip[1] + right_hip[1]) / 2.0,
    )
    torso_length = float(
        np.hypot(
            shoulder_midpoint[0] - hip_midpoint[0],
            shoulder_midpoint[1] - hip_midpoint[1],
        )
    )
    if not np.isfinite(torso_length) or torso_length < 5.0:
        return None

    wrist_candidates = []
    for wrist_name, label in (
        ("left_wrist", "left"),
        ("right_wrist", "right"),
    ):
        wrist = keypoints[wrist_name]
        if wrist is None or wrist[2] < 0.3:
            continue
        distance = float(np.hypot(ball_x - wrist[0], ball_y - wrist[1]))
        if np.isfinite(distance):
            wrist_candidates.append((distance, label))
    if not wrist_candidates:
        return None

    distance, wrist_label = min(wrist_candidates)
    distance_ratio = distance / torso_length
    if distance_ratio > max_wrist_dist_torso:
        return None
    return wrist_label, distance, distance_ratio


def detect_hits(
    ball_df: pd.DataFrame,
    pose_df: pd.DataFrame,
    bounces_df: pd.DataFrame | None = None,
    angle_deg: float = 30,
    window_s: float = 0.1,
    max_wrist_dist_torso: float = 1.5,
    min_gap_s: float = 0.4,
) -> pd.DataFrame:
    """Detect sharp ball direction changes close to a player's wrist."""
    if (
        ball_df is None
        or pose_df is None
        or ball_df.empty
        or pose_df.empty
    ):
        return _hit_empty_frame()

    angle_deg = _finite_nonnegative("angle_deg", angle_deg)
    if angle_deg > 180:
        raise ValueError("angle_deg must be between 0 and 180 degrees.")
    window_s = _finite_nonnegative("window_s", window_s)
    if window_s == 0:
        raise ValueError("window_s must be a positive number.")
    max_wrist_dist_torso = _finite_nonnegative(
        "max_wrist_dist_torso",
        max_wrist_dist_torso,
    )
    min_gap_s = _finite_nonnegative("min_gap_s", min_gap_s)

    _validate_hit_columns(ball_df, _HIT_BALL_COLUMNS, "Ball data")
    _validate_hit_columns(pose_df, _HIT_POSE_COLUMNS, "Pose data")

    all_times = pd.to_numeric(
        ball_df["time_sec"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    all_x = pd.to_numeric(
        ball_df["x"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    all_y = pd.to_numeric(
        ball_df["y"],
        errors="coerce",
    ).to_numpy(dtype=float, na_value=np.nan)
    finite_positions = np.flatnonzero(
        np.isfinite(all_times) & np.isfinite(all_x) & np.isfinite(all_y)
    )
    if not len(finite_positions):
        return _hit_empty_frame()

    order = np.argsort(all_times[finite_positions], kind="stable")
    original_positions = finite_positions[order]
    times = all_times[original_positions]
    xs = all_x[original_positions]
    ys = all_y[original_positions]
    frame_indices = ball_df["frame_index"].to_numpy(copy=True)
    pose_tracks = _pose_hit_tracks(pose_df)

    bounce_times = np.array([], dtype=float)
    if bounces_df is not None and not bounces_df.empty:
        _validate_hit_columns(
            bounces_df,
            ("time_sec",),
            "Bounce data",
        )
        bounce_times = pd.to_numeric(
            bounces_df["time_sec"],
            errors="coerce",
        ).to_numpy(dtype=float, na_value=np.nan)
        bounce_times = bounce_times[np.isfinite(bounce_times)]

    candidates = []
    for position, time_sec in enumerate(times):
        if len(bounce_times) and np.any(np.abs(bounce_times - time_sec) <= 0.1 + 1e-12):
            continue

        before_stop = int(np.searchsorted(times, time_sec, side="left"))
        after_start = int(np.searchsorted(times, time_sec, side="right"))
        before_index = _nearest_sample(
            times,
            time_sec - window_s,
            0,
            before_stop,
        )
        after_index = _nearest_sample(
            times,
            time_sec + window_s,
            after_start,
            len(times),
        )
        if before_index is None or after_index is None:
            continue
        if (
            abs(times[before_index] - (time_sec - window_s)) > 0.05 + 1e-12
            or abs(times[after_index] - (time_sec + window_s)) > 0.05 + 1e-12
        ):
            continue

        before_times = np.concatenate((times[before_index:before_stop], [time_sec]))
        after_times = np.concatenate(
            ([time_sec], times[after_start : after_index + 1])
        )
        if not _window_has_small_gaps(before_times) or not _window_has_small_gaps(
            after_times
        ):
            continue

        before_duration = time_sec - times[before_index]
        after_duration = times[after_index] - time_sec
        if before_duration <= 0 or after_duration <= 0:
            continue
        before_velocity = np.array(
            [xs[position] - xs[before_index], ys[position] - ys[before_index]],
            dtype=float,
        ) / before_duration
        after_velocity = np.array(
            [xs[after_index] - xs[position], ys[after_index] - ys[position]],
            dtype=float,
        ) / after_duration
        before_speed = float(np.hypot(*before_velocity))
        after_speed = float(np.hypot(*after_velocity))
        if (
            not np.isfinite((before_speed, after_speed)).all()
            or before_speed <= 30
            or after_speed <= 30
        ):
            continue

        dot = float(np.dot(before_velocity, after_velocity))
        cross = abs(
            float(
                before_velocity[0] * after_velocity[1]
                - before_velocity[1] * after_velocity[0]
            )
        )
        angle = float(np.degrees(np.arctan2(cross, dot)))
        if angle <= angle_deg:
            continue

        side_hits = []
        for side in ("near", "far"):
            measurement = _hit_side_measurement(
                pose_tracks[side],
                time_sec,
                float(xs[position]),
                float(ys[position]),
                max_wrist_dist_torso,
            )
            if measurement is not None:
                wrist_label, distance, distance_ratio = measurement
                side_hits.append(
                    (distance, side, wrist_label, distance_ratio)
                )
        if not side_hits:
            continue

        distance, side, wrist_label, distance_ratio = min(side_hits)
        candidates.append(
            {
                "frame_index": frame_indices[original_positions[position]],
                "time_sec": float(time_sec),
                "side": side,
                "hitting_wrist": wrist_label,
                "ball_x_px": float(xs[position]),
                "ball_y_px": float(ys[position]),
                "angle_deg": angle,
                "wrist_dist_torso": distance_ratio,
            }
        )

    if not candidates:
        return _hit_empty_frame()

    candidates.sort(key=lambda candidate: candidate["time_sec"])
    groups = []
    for candidate in candidates:
        if (
            not groups
            or candidate["time_sec"] - groups[-1][-1]["time_sec"] > min_gap_s
        ):
            groups.append([candidate])
        else:
            groups[-1].append(candidate)
    merged = [max(group, key=lambda candidate: candidate["angle_deg"]) for group in groups]
    return pd.DataFrame(merged, columns=_HIT_COLUMNS)


def bounces_to_court(
    bounces_df: pd.DataFrame,
    H: np.ndarray,
    margin_x_ft: float = 4,
    margin_y_ft: float = 6,
    court_type: str = "singles",
    band_ft: float = 1.0,
) -> pd.DataFrame:
    """Map bounce pixels to court feet and classify their line calls."""
    if not isinstance(court_type, str) or court_type not in ("singles", "doubles"):
        raise ValueError("court_type must be either 'singles' or 'doubles'.")
    band_ft = _finite_nonnegative("band_ft", band_ft)

    missing_columns = {"x_px", "y_px"}.difference(bounces_df.columns)
    if missing_columns:
        raise ValueError(
            "Bounce data is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    result = bounces_df.copy(deep=True)
    if result.empty:
        result["court_x_ft"] = pd.Series(index=result.index, dtype=float)
        result["court_y_ft"] = pd.Series(index=result.index, dtype=float)
        result["on_court"] = pd.Series(index=result.index, dtype=bool)
        result["call"] = pd.Series(index=result.index, dtype=object)
        result["distance_to_line_ft"] = pd.Series(index=result.index, dtype=float)
        return result

    pixels = np.column_stack(
        (
            pd.to_numeric(result["x_px"], errors="coerce").to_numpy(
                dtype=float,
                na_value=np.nan,
            ),
            pd.to_numeric(result["y_px"], errors="coerce").to_numpy(
                dtype=float,
                na_value=np.nan,
            ),
        )
    )
    court_points = pixel_to_court(H, pixels)
    result["court_x_ft"] = court_points[:, 0]
    result["court_y_ft"] = court_points[:, 1]
    result["on_court"] = (
        (court_points[:, 0] >= -margin_x_ft)
        & (court_points[:, 0] <= 36.0 + margin_x_ft)
        & (court_points[:, 1] >= -margin_y_ft)
        & (court_points[:, 1] <= 78.0 + margin_y_ft)
    )

    x_min, x_max = (4.5, 31.5) if court_type == "singles" else (0.0, 36.0)
    x_values = court_points[:, 0]
    y_values = court_points[:, 1]
    inside = (
        (x_values >= x_min)
        & (x_values <= x_max)
        & (y_values >= 0.0)
        & (y_values <= 78.0)
    )
    outside_x = np.maximum(np.maximum(x_min - x_values, 0), x_values - x_max)
    outside_y = np.maximum(np.maximum(-y_values, 0), y_values - 78.0)
    inside_distance = np.minimum.reduce(
        (
            x_values - x_min,
            x_max - x_values,
            y_values,
            78.0 - y_values,
        )
    )
    distance = np.where(inside, inside_distance, -np.hypot(outside_x, outside_y))
    calls = np.where(
        (np.abs(distance) < band_ft) | (distance == 0),
        "close",
        np.where(distance > 0, "in", "out"),
    )
    result["call"] = calls
    result["distance_to_line_ft"] = distance
    return result
