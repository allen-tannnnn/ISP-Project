import argparse

import pytest

from scripts import render_overlay


def _arguments(tmp_path, pose_path):
    video_path = tmp_path / "input.mp4"
    ball_path = tmp_path / "ball.csv"
    calibration_path = tmp_path / "calibration.json"
    video_path.write_bytes(b"video")
    ball_path.write_text(
        "frame_index,time_sec,detected,center_x_px,center_y_px\n"
        "0,0.0,1,10,10\n",
        encoding="utf-8",
    )
    calibration_path.write_text("{}", encoding="utf-8")
    return argparse.Namespace(
        video=str(video_path),
        ball_csv=str(ball_path),
        players_csv=None,
        pose_csv=str(pose_path) if pose_path is not None else None,
        calibration=str(calibration_path),
        out=str(tmp_path / "output.mp4"),
        force=False,
        start=0.0,
        end=None,
        strokes_json=None,
    )


def test_overlay_cli_reports_missing_pose_csv_without_traceback(
    tmp_path,
    capsys,
):
    args = _arguments(tmp_path, tmp_path / "missing_pose.csv")

    result = render_overlay._run(args)

    assert result == 1
    assert "pose CSV not found" in capsys.readouterr().err


def test_overlay_cli_reports_missing_pose_columns_without_traceback(
    tmp_path,
    capsys,
):
    pose_path = tmp_path / "pose.csv"
    pose_path.write_text(
        "frame_index,time_sec,side,unused\n0,0.0,near,1\n",
        encoding="utf-8",
    )

    result = render_overlay._run(_arguments(tmp_path, pose_path))

    assert result == 1
    error = capsys.readouterr().err
    assert "Pose CSV data is missing required columns" in error
    assert "nose_x" in error


def test_overlay_cli_reports_missing_stroke_json_without_traceback(
    tmp_path,
    capsys,
):
    args = _arguments(tmp_path, None)
    args.strokes_json = str(tmp_path / "missing_strokes.json")

    result = render_overlay._run(args)

    assert result == 1
    assert "stroke JSON not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json", "could not read stroke JSON"),
        (
            '[{"stroke":"forehand","start_frame":1.5,"end_frame":2,"conf":0.8}]',
            "Stroke item 0 key 'start_frame'",
        ),
    ],
)
def test_overlay_cli_reports_invalid_stroke_json_without_traceback(
    tmp_path,
    capsys,
    content,
    message,
):
    strokes_path = tmp_path / "strokes.json"
    strokes_path.write_text(content, encoding="utf-8")
    args = _arguments(tmp_path, None)
    args.strokes_json = str(strokes_path)

    result = render_overlay._run(args)

    assert result == 1
    assert message in capsys.readouterr().err


def test_overlay_cli_accepts_strokes_json_option(monkeypatch):
    parsed_args = []
    monkeypatch.setattr(
        render_overlay,
        "_run",
        lambda args: parsed_args.append(args) or 0,
    )

    result = render_overlay.main(
        [
            "--video",
            "input.mp4",
            "--ball-csv",
            "ball.csv",
            "--calibration",
            "calibration.json",
            "--strokes-json",
            "strokes.json",
        ]
    )

    assert result == 0
    assert parsed_args[0].strokes_json == "strokes.json"
