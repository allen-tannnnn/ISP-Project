import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from courtvision.ball_tracking import (
    bounces_to_court,
    clean_ball_track,
    detect_bounces,
    estimate_speeds,
    summarize_track,
)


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


def _bounce_track(times, y_values):
    return pd.DataFrame(
        {
            "frame_index": range(len(times)),
            "time_sec": times,
            "x": np.arange(len(times), dtype=float),
            "y": y_values,
            "status": [
                "detected" if np.isfinite(y) else "missing"
                for y in y_values
            ],
        }
    )


def test_detects_one_bounce_at_the_bottom_of_a_v():
    times = np.arange(0.0, 0.501, 0.05)
    y_values = [0, 30, 60, 90, 120, 150, 120, 90, 60, 30, 0]
    df = _bounce_track(times, y_values)
    original = df.copy(deep=True)

    bounces = detect_bounces(df, window_s=0.1)

    assert len(bounces) == 1
    assert bounces.iloc[0]["time_sec"] == pytest.approx(0.25)
    assert bounces.iloc[0]["y_px"] == 150
    assert bounces.iloc[0]["frame_index"] == 5
    assert_frame_equal(df, original)


def test_monotone_fall_has_no_bounces():
    df = _bounce_track(
        np.arange(0.0, 0.501, 0.05),
        np.arange(0, 301, 30),
    )

    bounces = detect_bounces(df)

    assert bounces.empty
    assert bounces.columns.tolist() == [
        "frame_index",
        "time_sec",
        "x_px",
        "y_px",
        "drop_px",
        "rise_px",
    ]


def test_does_not_detect_bounce_across_a_time_hole():
    df = _bounce_track(
        [0.0, 0.05, 0.1, 0.15, 0.3, 0.35, 0.4, 0.45, 0.5],
        [0, 30, 60, 90, 120, 90, 60, 30, 0],
    )

    bounces = detect_bounces(df, window_s=0.15)

    assert bounces.empty


def test_detects_two_bounces_one_second_apart():
    times = np.arange(0.0, 1.501, 0.05)
    y_values = []
    for time_sec in times:
        if time_sec <= 0.25:
            y_values.append(time_sec * 600)
        elif time_sec <= 0.5:
            y_values.append((0.5 - time_sec) * 600)
        elif time_sec <= 0.75:
            y_values.append(0)
        elif time_sec <= 1.25:
            y_values.append((time_sec - 0.75) * 300)
        else:
            y_values.append((1.5 - time_sec) * 600)
    df = _bounce_track(times, y_values)

    bounces = detect_bounces(df)

    assert bounces["time_sec"].tolist() == pytest.approx([0.25, 1.25])


@pytest.mark.parametrize("sample_interval", [0.033, 0.1])
def test_bounce_detection_uses_time_windows_across_step_sizes(sample_interval):
    times = np.arange(0.0, 1.0 + sample_interval / 2, sample_interval)
    y_values = 150 - 300 * np.abs(times - 0.5)
    df = _bounce_track(times, y_values)

    bounces = detect_bounces(df)

    assert len(bounces) == 1
    assert bounces.iloc[0]["time_sec"] == pytest.approx(0.5, abs=0.05)


def test_empty_and_all_nan_tracks_return_empty_bounce_frames():
    columns = ["frame_index", "time_sec", "x", "y", "status"]
    empty = pd.DataFrame(columns=columns)
    all_nan = pd.DataFrame(
        {
            "frame_index": [0, 1, 2],
            "time_sec": [0.0, 0.1, 0.2],
            "x": [np.nan, np.nan, np.nan],
            "y": [np.nan, np.nan, np.nan],
            "status": ["missing"] * 3,
        }
    )

    assert detect_bounces(empty).empty
    assert detect_bounces(all_nan).empty


def test_bounces_to_court_maps_points_and_flags_off_court():
    homography = np.array(
        [
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    bounces = pd.DataFrame(
        {
            "frame_index": [1, 2],
            "time_sec": [0.1, 0.2],
            "x_px": [100.0, 500.0],
            "y_px": [200.0, 900.0],
        }
    )
    original = bounces.copy(deep=True)

    mapped = bounces_to_court(bounces, homography)

    assert mapped.loc[0, "court_x_ft"] == pytest.approx(10.0)
    assert mapped.loc[0, "court_y_ft"] == pytest.approx(20.0)
    assert mapped["on_court"].tolist() == [True, False]
    assert_frame_equal(bounces, original)


def test_bounces_to_court_handles_empty_input():
    empty = pd.DataFrame(columns=["x_px", "y_px"])

    mapped = bounces_to_court(empty, np.eye(3))

    assert mapped.empty
    assert mapped.columns.tolist() == [
        "x_px",
        "y_px",
        "court_x_ft",
        "court_y_ft",
        "on_court",
        "call",
        "distance_to_line_ft",
    ]


def test_bounces_to_court_classifies_inside_outside_and_close_calls():
    bounces = pd.DataFrame(
        {
            "x_px": [18.0, -2.0, 5.0, 4.0],
            "y_px": [39.0, 39.0, 39.0, 39.0],
        }
    )

    mapped = bounces_to_court(bounces, np.eye(3), band_ft=1.0)

    assert mapped["call"].tolist() == ["in", "out", "close", "close"]
    assert mapped["distance_to_line_ft"].tolist() == pytest.approx(
        [13.5, -6.5, 0.5, -0.5]
    )


def _court_bounces(times, x_values, y_values, on_court=None):
    count = len(times)
    return pd.DataFrame(
        {
            "frame_index": range(count),
            "time_sec": times,
            "court_x_ft": x_values,
            "court_y_ft": y_values,
            "on_court": on_court if on_court is not None else [True] * count,
        }
    )


def test_estimates_speed_from_horizontal_bounce_distance():
    bounces = _court_bounces([1.0, 0.0], [60.0, 0.0], [0.0, 0.0])
    original = bounces.copy(deep=True)

    speeds = estimate_speeds(
        bounces,
        require_opposite_sides=False,
        min_distance_ft=0,
        max_dt_s=3.0,
    )

    assert speeds.loc[0, "speed_mph"] == pytest.approx(40.9, abs=0.1)
    assert speeds.loc[0, "distance_ft"] == pytest.approx(60.0)
    assert speeds.loc[0, "dt_s"] == pytest.approx(1.0)
    assert speeds.loc[0, "start_frame"] == 1
    assert speeds.loc[0, "end_frame"] == 0
    assert speeds.loc[0, "kind"] == "bounce_to_bounce"
    assert_frame_equal(bounces, original)


def test_estimate_speeds_excludes_same_side_pairs_by_default():
    bounces = _court_bounces([0.0, 1.0], [0.0, 30.0], [10.0, 20.0])

    speeds = estimate_speeds(bounces)

    assert speeds.empty
    assert speeds.attrs["pair_counts"]["same_side"] == 1


def test_estimate_speeds_keeps_opposite_side_pairs_by_default():
    bounces = _court_bounces([0.0, 1.0], [0.0, 30.0], [38.0, 39.0])

    speeds = estimate_speeds(bounces)

    assert len(speeds) == 1
    assert speeds.attrs["pair_counts"]["excluded"] == 0


def test_estimate_speeds_skips_off_court_pairs():
    bounces = _court_bounces(
        [0.0, 1.0, 2.0],
        [0.0, 10.0, 20.0],
        [0.0, 0.0, 0.0],
        [True, False, True],
    )

    speeds = estimate_speeds(bounces)

    assert speeds.empty
    assert speeds.attrs["pair_counts"]["off_court"] == 2


def test_estimate_speeds_skips_time_gaps_of_three_seconds_or_more():
    bounces = _court_bounces([0.0, 3.0], [0.0, 60.0], [0.0, 0.0])

    speeds = estimate_speeds(bounces)

    assert speeds.empty
    assert speeds.attrs["pair_counts"]["too_long_in_time"] == 1


def test_estimate_speeds_counts_exclusions_by_reason():
    bounces = _court_bounces(
        [0.0, 1.0, 1.5, 3.5, 4.0, 5.0],
        [0.0, 30.0, 30.0, 31.0, 32.0, 33.0],
        [0.0, 10.0, 50.0, 50.0, 51.0, 60.0],
        [True, True, True, True, True, False],
    )

    speeds = estimate_speeds(bounces)

    assert len(speeds) == 1
    assert speeds.attrs["pair_counts"] == {
        "total": 5,
        "excluded": 4,
        "same_side": 1,
        "too_short": 1,
        "too_long_in_time": 1,
        "off_court": 1,
    }


def test_estimate_speeds_handles_empty_and_single_row_inputs():
    columns = [
        "frame_index",
        "time_sec",
        "court_x_ft",
        "court_y_ft",
        "on_court",
    ]
    empty = pd.DataFrame(columns=columns)
    single = _court_bounces([0.0], [0.0], [0.0])
    expected_columns = [
        "start_frame",
        "end_frame",
        "dt_s",
        "distance_ft",
        "speed_mph",
        "kind",
    ]

    for bounces in (empty, single):
        speeds = estimate_speeds(bounces)
        assert speeds.empty
        assert speeds.columns.tolist() == expected_columns


def test_bounces_to_court_court_type_changes_call_for_doubles_sideline():
    bounces = pd.DataFrame({"x_px": [2.0], "y_px": [39.0]})

    singles = bounces_to_court(bounces, np.eye(3), court_type="singles")
    doubles = bounces_to_court(bounces, np.eye(3), court_type="doubles")

    assert singles.loc[0, "call"] == "out"
    assert doubles.loc[0, "call"] == "in"
