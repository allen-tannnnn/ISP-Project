import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from courtvision.ball_tracking import clean_ball_track, summarize_track


def _track(times, centers, frame_step=1):
    rows = []
    for index, (time_sec, center) in enumerate(zip(times, centers)):
        detected = center is not None
        x, y = center if detected else (np.nan, np.nan)
        rows.append(
            {
                "frame_index": index * frame_step,
                "time_sec": time_sec,
                "detected": int(detected),
                "confidence": 0.9 if detected else np.nan,
                "center_x_px": x,
                "center_y_px": y,
                "bbox_x1": x - 1 if detected else np.nan,
                "bbox_y1": y - 1 if detected else np.nan,
                "bbox_x2": x + 1 if detected else np.nan,
                "bbox_y2": y + 1 if detected else np.nan,
            }
        )
    return pd.DataFrame(rows)


def test_rejects_far_off_outlier_as_jump():
    df = _track(
        [0.0, 0.1, 0.2, 0.3, 0.4],
        [(0, 0), (10, 10), (20, 20), (2000, 2000), (40, 40)],
    )

    cleaned = clean_ball_track(df, fps=30, max_speed_px_s=500)

    assert cleaned.loc[3, "status"] == "rejected_jump"
    assert np.isnan(cleaned.loc[3, "x"])
    assert cleaned.loc[4, "status"] == "detected"
    summary = summarize_track(cleaned)
    assert summary["rejected_jump"] == 1
    assert summary["total_rows"] == 5


def test_rejects_long_stationary_run():
    df = _track(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [(100, 50), (101, 50), (99, 50), (100, 51), (100, 49)],
    )

    cleaned = clean_ball_track(df, fps=30, stationary_min_s=1.0)

    assert cleaned["status"].tolist() == ["rejected_stationary"] * 5
    assert cleaned["x"].isna().all()
    assert summarize_track(cleaned)["missing"] == 0


def test_interpolates_short_gap_but_not_long_gap():
    df = _track(
        [0.0, 0.1, 0.2, 0.3, 0.7, 1.0, 1.1],
        [(0, 0), (10, 0), None, (30, 0), None, (100, 0), (110, 0)],
    )

    cleaned = clean_ball_track(df, fps=30, max_gap_s=0.25)

    assert cleaned.loc[2, "status"] == "interpolated"
    assert cleaned.loc[2, "x"] == 20
    assert cleaned.loc[4, "status"] == "missing"
    assert np.isnan(cleaned.loc[4, "x"])


def test_gap_threshold_uses_time_with_larger_frame_step():
    df = _track(
        [0.0, 0.5, 1.0],
        [(0, 0), None, (10, 0)],
        frame_step=15,
    )

    cleaned = clean_ball_track(df, fps=30, max_gap_s=0.2)

    assert cleaned.loc[1, "status"] == "missing"
    assert np.isnan(cleaned.loc[1, "x"])


def test_input_is_unchanged_and_result_preserves_index_order():
    df = _track([0.0, 0.1, 0.2], [(1, 2), None, (3, 4)])
    df.index = [8, 3, 12]
    original = df.copy(deep=True)

    cleaned = clean_ball_track(df, fps=30)

    assert_frame_equal(df, original)
    assert cleaned.index.tolist() == [8, 3, 12]
    assert cleaned["frame_index"].tolist() == [0, 1, 2]
