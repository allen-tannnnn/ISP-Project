"""Clean pixel-coordinate ball detections from sampled video frames."""

import numpy as np
import pandas as pd

from courtvision.calibration import pixel_to_court


_STATUSES = (
    "detected",
    "rejected_jump",
    "rejected_stationary",
    "interpolated",
    "missing",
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
