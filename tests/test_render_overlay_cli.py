import argparse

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
        pose_csv=str(pose_path),
        calibration=str(calibration_path),
        out=str(tmp_path / "output.mp4"),
        force=False,
        start=0.0,
        end=None,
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
