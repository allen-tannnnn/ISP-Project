import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from courtvision.ball_tracking import (
    bounces_to_court,
    clean_ball_track,
    detect_bounces,
    detect_hits,
    estimate_speeds,
    summarize_track,
    validated_ball_track,
)
from courtvision.detection import POSE_KEYPOINT_NAMES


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


def test_accepts_abrupt_motion_as_a_track_discontinuity():
    df = _track(
        [0.0, 0.1, 0.2, 0.3, 0.4],
        [(0, 0), (10, 10), (20, 20), (2000, 2000), (40, 40)],
    )

    cleaned = clean_ball_track(df, fps=30)

    assert cleaned.loc[3, "status"] == "detected"
    assert cleaned.loc[3, "x"] == pytest.approx(2000)
    assert cleaned.loc[3, "trajectory_discontinuity"]
    assert cleaned.loc[4, "status"] == "detected"
    summary = summarize_track(cleaned)
    assert summary["rejected_jump"] == 0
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
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 1.0, 1.1],
        [
            (0, 0),
            (10, 0),
            None,
            (30, 0),
            (40, 0),
            (50, 0),
            None,
            (100, 0),
            (110, 0),
        ],
    )

    cleaned = clean_ball_track(df, fps=30, max_gap_s=0.25)

    assert cleaned.loc[2, "status"] == "interpolated"
    assert cleaned.loc[2, "x"] == pytest.approx(20)
    assert cleaned.loc[6, "status"] == "missing"
    assert np.isnan(cleaned.loc[6, "x"])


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


def _candidate(x, y, confidence=0.9):
    return {
        "center": (float(x), float(y)),
        "bbox": (float(x - 2), float(y - 2), float(x + 2), float(y + 2)),
        "confidence": confidence,
    }


def test_trajectory_continuity_selects_lower_confidence_candidate():
    df = _track([0.0, 0.1, 0.2], [(0, 0), (100, 100), (100, 100)])
    candidates = [
        [_candidate(0, 0, 0.6)],
        [_candidate(10, 0, 0.5), _candidate(100, 100, 0.95)],
        [_candidate(20, 0, 0.45), _candidate(101, 100, 0.99)],
    ]

    tracked = clean_ball_track(df, fps=30, candidates=candidates)
    diagnostic = tracked.attrs["diagnostics"][1]

    assert tracked["x"].tolist() == pytest.approx([0, 10, 20])
    assert tracked["selected_candidate_index"].tolist() == [0, 0, 0]
    assert diagnostic["predicted_position"] == pytest.approx([0, 0])
    assert diagnostic["candidates"][1]["rejection_reason"] == "lower_ranked_candidate"
    assert diagnostic["prediction_distance_px"] == pytest.approx(10)


def test_adaptive_prediction_gate_accounts_for_recent_speed_and_elapsed_time():
    df = _track([0.0, 0.1, 0.5], [(0, 0), (10, 0), (90, 0)])

    narrow_gate = clean_ball_track(
        df,
        fps=30,
        prediction_gate_px=12,
        prediction_speed_scale=0,
    )
    adaptive_gate = clean_ball_track(
        df,
        fps=30,
        prediction_gate_px=12,
        prediction_speed_scale=1,
    )

    assert narrow_gate.loc[2, "status"] == "detected"
    assert narrow_gate.loc[2, "trajectory_discontinuity"]
    assert adaptive_gate.loc[2, "status"] == "detected"
    assert not adaptive_gate.loc[2, "trajectory_discontinuity"]


def test_raw_candidate_rejection_reasons_are_preserved():
    df = _track([0.0], [None])
    candidates = [
        [
            {"center": (float("nan"), 1.0), "confidence": 0.9},
            _candidate(10, 10, confidence=0.1),
        ]
    ]

    tracked = clean_ball_track(df, fps=30, candidates=candidates)
    diagnostic = tracked.attrs["diagnostics"][0]

    assert tracked.loc[0, "status"] == "rejected_invalid_candidate"
    assert [candidate["rejection_reason"] for candidate in diagnostic["candidates"]] == [
        "invalid_candidate",
        "below_min_confidence",
    ]


def test_invalid_timestamp_keeps_raw_candidates_in_diagnostics():
    df = _track([0.0], [(5, 6)])
    df.loc[0, "time_sec"] = np.nan

    tracked = clean_ball_track(df, fps=30)
    diagnostic = tracked.attrs["diagnostics"][0]

    assert tracked.loc[0, "status"] == "missing"
    assert diagnostic["rejection_reason"] == "invalid_timestamp"
    assert diagnostic["candidates"][0]["center"] == pytest.approx([5, 6])
    assert diagnostic["candidates"][0]["rejection_reason"] == "invalid_timestamp"


def test_stationary_reflection_is_rejected_and_tracker_reacquires_movement():
    times = np.arange(0.0, 0.8, 0.1)
    centers = [
        (100, 100),
        (101, 100),
        (99, 100),
        (100, 101),
        (100, 99),
        (100, 100),
        (150, 100),
        (160, 100),
    ]

    tracked = clean_ball_track(_track(times, centers), fps=30)

    assert tracked.loc[:5, "status"].tolist() == ["rejected_stationary"] * 6
    assert tracked.loc[6:, "status"].tolist() == ["detected", "detected"]
    assert tracked.loc[6:, "x"].tolist() == pytest.approx([150, 160])


def test_active_ball_can_pause_briefly_without_stationary_rejection():
    tracked = clean_ball_track(
        _track(
            np.arange(0.0, 1.0, 0.1),
            [
                (0, 0),
                (10, 0),
                (20, 0),
                (20, 0),
                (20, 0),
                (20, 0),
                (20, 0),
                (20, 0),
                (30, 0),
                (40, 0),
            ],
        ),
        fps=30,
    )

    assert tracked["status"].tolist() == ["detected"] * 10


def test_active_ball_can_drift_and_pause_past_stationary_threshold():
    times = np.arange(11, dtype=float) / 10
    centers = [(50, 100), (60, 100), (70, 100), *[(72, 100)] * 8]

    tracked = clean_ball_track(_track(times, centers), fps=30)

    assert tracked["status"].tolist() == ["detected"] * len(times)


def test_repeated_background_candidate_is_rejected_across_short_detection_gaps():
    df = _track(
        [0.0, 0.1, 0.4, 0.7],
        [(100, 100), (100, 100), None, (100, 100)],
    )
    candidates = [
        [_candidate(100, 100)],
        [_candidate(100, 100)],
        [],
        [_candidate(100, 100)],
    ]

    tracked = clean_ball_track(
        df,
        fps=30,
        candidates=candidates,
        stationary_max_gap_s=1.0,
    )

    assert tracked["status"].tolist() == [
        "rejected_stationary",
        "rejected_stationary",
        "missing",
        "rejected_stationary",
    ]


def test_genuinely_slow_moving_ball_is_not_classified_as_stationary():
    tracked = clean_ball_track(
        _track([0.0, 0.1, 0.2, 0.3, 0.4], [(0, 0), (3, 0), (6, 0), (9, 0), (12, 0)]),
        fps=30,
    )

    assert tracked["status"].tolist() == ["detected"] * 5


def test_slow_drift_inside_stationary_radius_is_not_a_stationary_reflection():
    times = np.arange(8) * (2 / 30)
    centers = [(100 - index * 0.8, 200) for index in range(len(times))]

    tracked = clean_ball_track(_track(times, centers), fps=30)

    assert tracked["status"].tolist() == ["detected"] * len(times)


@pytest.mark.parametrize(
    "centers",
    [
        [(325, 248), (332, 268), (337, 253), (410, 168), (349, 230), (356, 224)],
        [(237, 237), (234, 248), (240, 234), (410, 168), (253, 202), (261, 187)],
    ],
)
def test_jump_near_racket_is_kept_without_future_support(centers):
    times = np.arange(len(centers)) * (2 / 30)
    tracked = clean_ball_track(_track(times, centers), fps=30)

    assert tracked.loc[2, "status"] == "detected"
    assert tracked.loc[2, "trajectory_event"]


def test_abrupt_bounce_candidate_is_retained_without_future_support():
    tracked = clean_ball_track(
        _track(
            [0.0, 0.1, 0.2, 0.3, 0.4],
            [(0, 0), (2, 0), (42, 40), (82, 0), (122, -40)],
        ),
        fps=30,
    )

    assert tracked.loc[2, "status"] == "detected"
    assert tracked.loc[2, "trajectory_discontinuity"]


def test_sudden_speed_change_does_not_reject_a_candidate():
    tracked = clean_ball_track(
        _track(
            [0.0, 0.1, 0.2, 0.3, 0.4],
            [(0, 0), (2, 0), (42, 40), (122, -80), (202, -160)],
        ),
        fps=30,
    )

    assert tracked.loc[2, "status"] == "detected"
    assert tracked.loc[2, "trajectory_discontinuity"]


def test_interpolates_gap_only_with_bidirectional_motion_support():
    tracked = clean_ball_track(
        _track(
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            [(0, 0), (10, 0), None, (30, 0), (40, 0), (50, 0)],
        ),
        fps=30,
        max_gap_s=0.2,
    )

    assert tracked.loc[2, "status"] == "interpolated"
    assert tracked.loc[2, ["x", "y"]].tolist() == pytest.approx([20, 0])
    assert tracked.loc[2, "rejection_reason"] == (
        "locally_supported_trajectory_gap"
    )


def test_does_not_bridge_gap_from_temporal_adjacency_alone():
    tracked = clean_ball_track(
        _track(
            [0.0, 0.1, 0.2, 0.3, 0.4],
            [(0, 0), (10, 0), None, (30, 0), None],
        ),
        fps=30,
        max_gap_s=0.2,
    )

    assert tracked.loc[2, "status"] == "predicted"
    assert tracked.loc[2, "x"] == pytest.approx(20)


def test_predicted_positions_are_not_bounce_evidence():
    track = pd.DataFrame(
        {
            "frame_index": [0, 1, 2, 3, 4],
            "time_sec": [0.0, 0.1, 0.2, 0.3, 0.4],
            "x": [0, 10, 20, 30, 40],
            "y": [0, 40, 80, 40, 0],
            "status": ["detected", "predicted", "predicted", "predicted", "detected"],
        }
    )

    assert detect_bounces(track).empty


def test_sample4_bounce_candidate_survives_supported_local_reversal():
    from pathlib import Path

    data_dir = Path(__file__).resolve().parents[1] / "data"
    raw = pd.read_csv(data_dir / "ball_detections4.csv")
    tracked = clean_ball_track(raw, fps=30)
    repeated = clean_ball_track(raw, fps=30)

    event = tracked.loc[tracked["frame_index"] == 1232].iloc[0]
    reflection_rows = tracked.loc[tracked["frame_index"].isin([352, 1224, 1522])]
    bridged_row = tracked.loc[tracked["frame_index"] == 580].iloc[0]
    bridged_diagnostic = next(
        row for row in tracked.attrs["diagnostics"] if row["frame_index"] == 580
    )
    assert event["status"] == "detected"
    assert reflection_rows["status"].tolist() == ["rejected_stationary"] * 3
    assert bridged_row["status"] == "interpolated"
    assert bridged_row["center_x_px"] == pytest.approx(410.73)
    assert bridged_diagnostic["interpolation_source_reason"] == (
        "stationary_candidate_run"
    )
    assert bridged_diagnostic["candidates"][0]["decision"] == "rejected"
    assert_frame_equal(tracked, repeated)
    assert tracked.attrs["diagnostics"] == repeated.attrs["diagnostics"]


def test_occlusion_is_predicted_briefly_and_reacquired():
    df = _track(
        [0.0, 0.1, 0.2, 0.3, 0.4],
        [(0, 0), (10, 0), None, None, (40, 0)],
    )

    tracked = clean_ball_track(df, fps=30, max_gap_s=0.2)

    assert tracked.loc[2:3, "status"].tolist() == ["predicted", "predicted"]
    assert tracked.loc[2:3, "x"].tolist() == pytest.approx([20, 30])
    assert tracked.loc[4, "status"] == "detected"
    assert tracked.attrs["diagnostics"][2]["rejection_reason"] == (
        "temporary_occlusion"
    )


@pytest.mark.parametrize(
    ("centers", "expected_event"),
    [
        ([(0, 0), (10, 0), (20, 0), (10, 0), (0, 0)], "suspected_impact"),
        ([(0, 0), (0, 10), (0, 20), (0, 10), (0, 0)], "suspected_bounce"),
    ],
)
def test_legitimate_direction_change_is_kept_as_discontinuity(
    centers,
    expected_event,
):
    tracked = clean_ball_track(
        _track(np.arange(len(centers)) * 0.1, centers),
        fps=30,
    )

    assert tracked["status"].tolist() == ["detected"] * len(centers)
    event_rows = tracked.loc[tracked["trajectory_discontinuity"]]
    assert len(event_rows) == 1
    assert event_rows.iloc[0]["trajectory_event"] == expected_event


def test_image_tracker_accepts_positions_outside_calibrated_court():
    df = _track([0.0, 0.1], [(101, 180), (1000, 500)])
    candidates = [
        [_candidate(101, 180)],
        [_candidate(1000, 500)],
    ]
    tracked = clean_ball_track(
        df,
        fps=30,
        candidates=candidates,
    )

    assert tracked.loc[0, "status"] == "detected"
    assert tracked.loc[1, "status"] == "detected"
    assert tracked.loc[1, "trajectory_discontinuity"]
    assert tracked.attrs["diagnostics"][1]["candidates"][0]["decision"] == "selected"


def test_validated_csv_is_consumed_without_running_cleanup_again():
    raw = _track([0.0, 0.1], [(100, 100), (1000, 1000)])
    raw["tracking_status"] = ["detected", "missing"]
    raw["tracking_x_px"] = [5.0, np.nan]
    raw["tracking_y_px"] = [6.0, np.nan]

    tracked = validated_ball_track(raw, fps=30)

    assert tracked["status"].tolist() == ["detected", "missing"]
    assert tracked.loc[0, ["x", "y"]].tolist() == [5.0, 6.0]
    assert np.isnan(tracked.loc[1, "x"])


def _bounce_track(times, y_values):
    return pd.DataFrame(
        {
            "frame_index": range(len(times)),
            "time_sec": times,
            "x": np.arange(len(times), dtype=float),
            "y": y_values,
            "status": ["detected" if np.isfinite(y) else "missing" for y in y_values],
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


def _hit_ball_track(times, turn_time=0.2):
    return pd.DataFrame(
        {
            "frame_index": [round(time_sec * 100) for time_sec in times],
            "time_sec": times,
            "x": [100.0 - 100.0 * abs(time_sec - turn_time) for time_sec in times],
            "y": [50.0] * len(times),
            "status": ["detected"] * len(times),
        }
    )


def _hit_pose_track(times, wrist_x=100.0, wrist_y=50.0):
    rows = []
    for time_sec in times:
        row = {"time_sec": time_sec, "side": "near"}
        points = {
            "left_wrist": (wrist_x, wrist_y, 0.9),
            "right_wrist": (wrist_x + 100.0, wrist_y, 0.9),
            "left_shoulder": (100.0, 45.0, 0.9),
            "right_shoulder": (100.0, 45.0, 0.9),
            "left_hip": (100.0, 35.0, 0.9),
            "right_hip": (100.0, 35.0, 0.9),
        }
        for name in POSE_KEYPOINT_NAMES:
            x, y, confidence = points.get(name, (np.nan, np.nan, np.nan))
            row[f"{name}_x"] = x
            row[f"{name}_y"] = y
            row[f"{name}_c"] = confidence
        rows.append(row)
    return pd.DataFrame(rows)


def test_v_shaped_ball_path_near_wrist_is_a_hit_and_inputs_are_unchanged():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2, 0.3, 0.4])
    pose_df = _hit_pose_track([0.0, 0.2, 0.4])
    ball_df.index = [9, 3, 12, 4, 8]
    pose_df.index = [7, 2, 10]
    original_ball = ball_df.copy(deep=True)
    original_pose = pose_df.copy(deep=True)

    hits = detect_hits(ball_df, pose_df)

    assert len(hits) == 1
    assert hits.iloc[0]["frame_index"] == 20
    assert hits.iloc[0]["time_sec"] == pytest.approx(0.2)
    assert hits.iloc[0]["side"] == "near"
    assert hits.iloc[0]["hitting_wrist"] == "left"
    assert hits.iloc[0]["angle_deg"] > 170
    assert hits.iloc[0]["wrist_dist_torso"] == pytest.approx(0.0)
    assert_frame_equal(ball_df, original_ball)
    assert_frame_equal(pose_df, original_pose)


def test_same_v_shaped_path_far_from_both_wrists_is_not_a_hit():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2, 0.3, 0.4])
    pose_df = _hit_pose_track([0.0, 0.2, 0.4], wrist_x=1000.0)

    assert detect_hits(ball_df, pose_df).empty


def test_hit_uses_closest_wrist_across_both_sides():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2, 0.3, 0.4])
    near_pose = _hit_pose_track([0.0, 0.2, 0.4], wrist_x=108.0)
    far_pose = _hit_pose_track([0.0, 0.2, 0.4], wrist_x=102.0)
    far_pose["side"] = "far"
    pose_df = pd.concat([near_pose, far_pose], ignore_index=True)

    hits = detect_hits(ball_df, pose_df)

    assert len(hits) == 1
    assert hits.iloc[0]["side"] == "far"
    assert hits.iloc[0]["hitting_wrist"] == "left"
    assert hits.iloc[0]["wrist_dist_torso"] == pytest.approx(0.2)


def test_hit_candidate_at_a_bounce_is_dropped():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2, 0.3, 0.4])
    pose_df = _hit_pose_track([0.0, 0.2, 0.4])
    bounces_df = pd.DataFrame({"time_sec": [0.2]})

    assert detect_hits(ball_df, pose_df, bounces_df=bounces_df).empty


def test_hit_is_skipped_when_pose_samples_are_too_far_apart():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2, 0.3, 0.4])
    pose_df = _hit_pose_track([0.0, 0.4])

    assert detect_hits(ball_df, pose_df).empty


def test_hit_with_a_gap_over_one_tenth_second_is_skipped():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2, 0.4])
    pose_df = _hit_pose_track([0.0, 0.2, 0.4])

    assert detect_hits(
        ball_df,
        pose_df,
        window_s=0.2,
    ).empty


def test_hit_detection_is_consistent_at_different_sampling_steps():
    detections = []
    for step in (0.1, 0.033):
        times = np.arange(0.0, 0.6 + step / 2.0, step)
        times = np.unique(np.append(times, 0.3))
        ball_df = _hit_ball_track(times, turn_time=0.3)
        pose_df = _hit_pose_track([0.0, 0.3, 0.6])

        detections.append(detect_hits(ball_df, pose_df))

    assert all(len(result) == 1 for result in detections)
    assert all(result.iloc[0]["side"] == "near" for result in detections)
    assert all(result.iloc[0]["hitting_wrist"] == "left" for result in detections)
    assert all(
        result.iloc[0]["time_sec"] == pytest.approx(0.3, abs=0.04)
        for result in detections
    )


def test_empty_and_all_nan_hit_inputs_return_exact_empty_schema():
    expected_columns = [
        "frame_index",
        "time_sec",
        "side",
        "hitting_wrist",
        "ball_x_px",
        "ball_y_px",
        "angle_deg",
        "wrist_dist_torso",
    ]
    empty_ball = pd.DataFrame()
    empty_pose = pd.DataFrame()
    all_nan_ball = pd.DataFrame(
        {
            "frame_index": [0, 1],
            "time_sec": [0.0, 0.1],
            "x": [np.nan, np.nan],
            "y": [np.nan, np.nan],
            "status": ["missing", "missing"],
        }
    )
    pose_df = _hit_pose_track([0.0, 0.1])
    all_nan_pose = pose_df.copy(deep=True)
    for name in POSE_KEYPOINT_NAMES:
        for suffix in ("x", "y", "c"):
            all_nan_pose[f"{name}_{suffix}"] = np.nan

    for result in (
        detect_hits(empty_ball, empty_pose),
        detect_hits(all_nan_ball, pose_df),
        detect_hits(
            _hit_ball_track([0.0, 0.1, 0.2, 0.3, 0.4]),
            all_nan_pose,
        ),
    ):
        assert result.empty
        assert result.columns.tolist() == expected_columns


def test_hit_detection_missing_columns_name_the_missing_fields():
    ball_df = _hit_ball_track([0.0, 0.1, 0.2])
    pose_df = _hit_pose_track([0.0, 0.2])

    with pytest.raises(ValueError, match="x"):
        detect_hits(ball_df.drop(columns=["x"]), pose_df)
    with pytest.raises(ValueError, match="left_wrist_x"):
        detect_hits(ball_df, pose_df.drop(columns=["left_wrist_x"]))
