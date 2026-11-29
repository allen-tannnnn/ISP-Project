"""Clean pixel-coordinate ball detections from sampled video frames."""

import numpy as np
import pandas as pd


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
