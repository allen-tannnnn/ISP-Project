import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from courtvision.pipeline import JobAlreadyRunningError
from courtvision.ui import pipeline_ui


def test_job_id_is_sha256_of_video_content(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"synthetic clip")

    assert (
        pipeline_ui._hash_file(video) == hashlib.sha256(b"synthetic clip").hexdigest()
    )


def test_worker_death_changes_persisted_running_status_to_interrupted(
    tmp_path,
    monkeypatch,
):
    job_id = "a" * 64
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    progress_path = job_dir / "progress.json"
    progress_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "running",
                "worker_pid": 1234,
                "stage": "ball",
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "manifest.json").write_text(
        json.dumps({"stages": {"ball": {"status": "running"}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)

    monkeypatch.setattr(pipeline_ui, "_pid_is_alive", lambda *_args: False)

    progress, _ = pipeline_ui._load_job_state(job_id)

    assert progress["status"] == "interrupted"
    assert progress["stage"] == "ball"
    assert (
        json.loads(progress_path.read_text(encoding="utf-8"))["status"] == "interrupted"
    )


def test_worker_death_surfaces_pipeline_stage_failure(tmp_path, monkeypatch):
    job_id = "b" * 64
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "running",
                "worker_pid": 1234,
                "stage": "ball",
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "manifest.json").write_text(
        json.dumps(
            {
                "stages": {
                    "ball": {
                        "status": "failed",
                        "error": {
                            "type": "RuntimeError",
                            "message": "detector failed",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)

    monkeypatch.setattr(pipeline_ui, "_pid_is_alive", lambda *_args: False)

    progress, _ = pipeline_ui._load_job_state(job_id)

    assert progress["status"] == "failed"
    assert progress["stage"] == "ball"
    assert progress["error"]["message"] == "detector failed"


def test_current_process_pid_is_reported_alive():
    if os.name == "nt":
        creation_time = pipeline_ui._windows_process_creation_time(os.getpid())
        assert creation_time is not None
        assert pipeline_ui._pid_is_alive(os.getpid(), creation_time)
    else:
        assert pipeline_ui._pid_is_alive(os.getpid())


def test_windows_pid_must_match_persisted_creation_time(monkeypatch):
    monkeypatch.setattr(pipeline_ui.os, "name", "nt")
    monkeypatch.setattr(
        pipeline_ui,
        "_windows_process_creation_time",
        lambda _process_id: 987654,
    )

    assert pipeline_ui._pid_is_alive(4321, 987654)
    assert not pipeline_ui._pid_is_alive(4321, 123456)
    assert not pipeline_ui._pid_is_alive(4321)


def test_windows_old_job_without_identity_is_not_assumed_alive(monkeypatch):
    monkeypatch.setattr(pipeline_ui.os, "name", "nt")
    monkeypatch.setattr(
        pipeline_ui,
        "_windows_process_creation_time",
        lambda _process_id: 987654,
    )

    assert not pipeline_ui._pid_is_alive(4321, None)


def test_windows_worker_identity_can_be_recovered_from_heartbeat(
    tmp_path,
    monkeypatch,
):
    job_id = "f" * 64
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / pipeline_ui._HEARTBEAT_NAME).write_text(
        json.dumps(
            {
                "worker_pid": 4321,
                "worker_creation_time": 987654,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui.os, "name", "nt")
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(
        pipeline_ui,
        "_windows_process_creation_time",
        lambda _process_id: 987654,
    )

    assert pipeline_ui._process_is_alive(
        job_id,
        {"worker_pid": 4321, "worker_creation_time": None},
    )


def test_stale_heartbeat_marks_live_worker_stalled_and_blocks_resume(
    tmp_path,
    monkeypatch,
):
    job_id = "c" * 64
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    progress_path = job_dir / "progress.json"
    progress_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "running",
                "worker_pid": 1234,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    heartbeat_path = job_dir / pipeline_ui._HEARTBEAT_NAME
    heartbeat_path.write_text(
        json.dumps(
            {
                "worker_pid": 1234,
                "updated_at": (datetime.now(UTC) - timedelta(minutes=31)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(pipeline_ui, "_process_is_alive", lambda *_args: True)

    progress, _ = pipeline_ui._load_job_state(job_id)

    assert progress["status"] == "stalled"
    with pytest.raises(JobAlreadyRunningError):
        pipeline_ui._launch_worker(job_id, "resume")


def test_fresh_heartbeat_restores_stalled_worker_to_running(tmp_path, monkeypatch):
    job_id = "d" * 64
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "stalled",
                "worker_pid": 1234,
                "updated_at": (datetime.now(UTC) - timedelta(minutes=31)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (job_dir / pipeline_ui._HEARTBEAT_NAME).write_text(
        json.dumps(
            {
                "worker_pid": 1234,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(pipeline_ui, "_process_is_alive", lambda *_args: True)

    progress, _ = pipeline_ui._load_job_state(job_id)

    assert progress["status"] == "running"


def test_resume_without_manifest_launches_worker_with_saved_staging_inputs(
    tmp_path,
    monkeypatch,
):
    job_id = "e" * 64
    staging_dir = tmp_path / ".pending" / "job-recovery"
    staging_dir.mkdir(parents=True)
    video_path = staging_dir / "input.mp4"
    calibration_path = staging_dir / "calibration.json"
    video_path.write_bytes(b"video")
    calibration_path.write_text("{}", encoding="utf-8")
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "progress.json").write_text(
        json.dumps({"staging_dir": str(staging_dir)}),
        encoding="utf-8",
    )
    launched = {}

    def fake_launch(job, mode, **kwargs):
        launched.update(job_id=job, mode=mode, **kwargs)

    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(pipeline_ui, "_launch_worker", fake_launch)

    pipeline_ui._resume_job(job_id)

    assert launched == {
        "job_id": job_id,
        "mode": "resume",
        "video_path": video_path,
        "calibration_path": calibration_path,
        "staging_dir": staging_dir,
    }


def test_start_job_uses_hash_as_job_directory_before_worker_launch(
    tmp_path,
    monkeypatch,
):
    source_video = tmp_path / "upload.mp4"
    source_video.write_bytes(b"video bytes")
    jobs_root = tmp_path / "jobs"
    metadata = SimpleNamespace(width=640, height=360)
    session_state = {
        "calibration_points": [(1, 1), (10, 1), (10, 10), (1, 10)],
        "calibration_court_points": [(0, 0), (36, 0), (36, 78), (0, 78)],
        "calibration_preset": "doubles_corners",
    }
    launched = {}

    class FakeProcess:
        pid = 4321

        def poll(self):
            return None

    def fake_popen(command, **kwargs):
        launched["command"] = command
        launched["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(
        pipeline_ui,
        "_windows_process_creation_time",
        lambda _process_id: 987654,
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", jobs_root)
    monkeypatch.setattr(pipeline_ui, "WORKER_PATH", tmp_path / "run_pipeline.py")
    monkeypatch.setattr(pipeline_ui, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pipeline_ui, "st", SimpleNamespace(session_state=session_state))
    monkeypatch.setattr(pipeline_ui.subprocess, "Popen", fake_popen)
    pipeline_ui._ACTIVE_WORKERS.clear()

    job_id = pipeline_ui._start_new_job(
        source_video,
        np.eye(3),
        metadata,
        "upload.mp4",
    )

    expected_id = hashlib.sha256(b"video bytes").hexdigest()
    assert job_id == expected_id
    assert (jobs_root / expected_id / "progress.json").is_file()
    progress = json.loads(
        (jobs_root / expected_id / "progress.json").read_text(encoding="utf-8")
    )
    staging_index = launched["command"].index("--staging-dir")
    assert progress["staging_dir"] == launched["command"][staging_index + 1]
    assert "--job-id" in launched["command"]
    assert launched["command"][launched["command"].index("--job-id") + 1] == expected_id
    assert launched["kwargs"]["stdout"] is not None
    assert launched["kwargs"]["stderr"] == pipeline_ui.subprocess.STDOUT


def _heatmap_manifest(output="saved-poses.csv", step=4, pose_status="completed"):
    return {
        "configuration": {"parameters": {"pose": {"step": step}}},
        "stages": {
            "ball": {"status": "completed"},
            "pose": {"status": pose_status, "output": output},
            "strokes": {"status": "completed"},
        },
    }


def _streamlit_spy(monkeypatch):
    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append((name, args, kwargs))

    monkeypatch.setattr(
        pipeline_ui,
        "st",
        SimpleNamespace(
            subheader=record("subheader"),
            download_button=record("download"),
            dataframe=record("dataframe"),
            image=record("image"),
            error=record("error"),
            info=record("info"),
        ),
    )
    return calls


def test_completed_results_render_heatmap_after_existing_outputs_and_downloads(
    tmp_path,
    monkeypatch,
):
    job_id = "heatmap-success"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    pose_data = (
        "frame_index,time_sec,side,court_x_ft,court_y_ft\n"
        "0,0.0,near,10,20\n"
        "4,0.1,near,11,21\n"
        "8,0.2,near,12,22\n"
    )
    (job_dir / "saved-poses.csv").write_text(pose_data, encoding="utf-8")
    (job_dir / "pose_detections.csv").write_text(
        "frame_index,side,court_x_ft,court_y_ft\n0,near,10,20\n",
        encoding="utf-8",
    )
    (job_dir / "ball_detections.csv").write_text("frame_index\n0\n", encoding="utf-8")
    (job_dir / "strokes.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    calls = _streamlit_spy(monkeypatch)
    original_read_csv = pipeline_ui.pd.read_csv
    read_paths = []

    def track_read_csv(path, *args, **kwargs):
        read_paths.append(path)
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pipeline_ui.pd, "read_csv", track_read_csv)
    clean_calls = []
    monkeypatch.setattr(
        pipeline_ui,
        "clean_positions",
        lambda data, **kwargs: clean_calls.append((data.copy(), kwargs)) or data,
    )
    monkeypatch.setattr(pipeline_ui, "build_heatmap", lambda *_args, **_kwargs: "map")
    monkeypatch.setattr(
        pipeline_ui,
        "render_heatmap",
        lambda heatmap, **kwargs: (heatmap, kwargs),
    )
    heatmap_inputs = []
    render_heatmap_section = pipeline_ui._render_pose_heatmap

    def capture_heatmap_input(job_dir, manifest, data, read_error=None):
        heatmap_inputs.append(data)
        render_heatmap_section(job_dir, manifest, data, read_error)

    monkeypatch.setattr(pipeline_ui, "_render_pose_heatmap", capture_heatmap_input)

    pipeline_ui._render_results(job_id, _heatmap_manifest())

    assert clean_calls[0][1] == {"frame_step": 4, "fps": 40.0}
    assert clean_calls[0][0]["frame_index"].tolist() == [0, 4, 8]
    assert clean_calls[0][0]["court_x_ft"].tolist() == [10, 11, 12]
    assert [call[0] for call in calls].count("download") == 3
    assert [call[0] for call in calls].count("dataframe") == 2
    pose_dataframe = [call[1][0] for call in calls if call[0] == "dataframe"][-1]
    assert heatmap_inputs == [pose_dataframe]
    assert read_paths.count(job_dir / "saved-poses.csv") == 1
    assert calls[-2][0] == "subheader"
    assert calls[-2][1] == ("Player heatmap",)
    assert calls[-1][0] == "image"


def test_heatmap_uses_fallback_fps_when_timestamps_are_unusable(
    tmp_path,
    monkeypatch,
):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "saved-poses.csv").write_text(
        "frame_index,side,court_x_ft,court_y_ft\n0,near,10,20\n4,near,11,21\n",
        encoding="utf-8",
    )
    calls = _streamlit_spy(monkeypatch)
    clean_calls = []
    monkeypatch.setattr(
        pipeline_ui,
        "clean_positions",
        lambda data, **kwargs: clean_calls.append(kwargs) or data,
    )
    monkeypatch.setattr(pipeline_ui, "build_heatmap", lambda *_args: "map")
    monkeypatch.setattr(
        pipeline_ui, "render_heatmap", lambda *_args, **_kwargs: "image"
    )

    pose_data = pipeline_ui.pd.read_csv(job_dir / "saved-poses.csv")
    pipeline_ui._render_pose_heatmap(job_dir, _heatmap_manifest(), pose_data)

    assert clean_calls == [{"frame_step": 4, "fps": 30.0}]
    assert any(call[0] == "image" for call in calls)


@pytest.mark.parametrize(
    ("output", "contents", "step", "expected_message"),
    [
        ("missing.csv", None, 4, "pose CSV is missing"),
        ("empty.csv", "", 4, "pose CSV is empty"),
        ("bad.csv", "frame_index,side\n0,near\n", 4, "missing required columns"),
        (
            "no-coordinates.csv",
            "frame_index,time_sec,side,court_x_ft,court_y_ft\n0,0,near,,\n",
            4,
            "no usable court coordinates",
        ),
        (
            "valid.csv",
            "frame_index,side,court_x_ft,court_y_ft\n0,near,10,20\n",
            0,
            "sampling step is missing or invalid",
        ),
    ],
)
def test_heatmap_failures_report_message_without_raising(
    tmp_path,
    monkeypatch,
    output,
    contents,
    step,
    expected_message,
):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    if contents is not None:
        (job_dir / output).write_text(contents, encoding="utf-8")
    calls = _streamlit_spy(monkeypatch)
    manifest = _heatmap_manifest(output=output, step=step)
    pose_data = None
    read_error = None
    if contents is not None:
        try:
            pose_data = pipeline_ui.pd.read_csv(job_dir / output)
        except (
            OSError,
            UnicodeDecodeError,
            pipeline_ui.pd.errors.EmptyDataError,
            pipeline_ui.pd.errors.ParserError,
            ValueError,
        ) as error:
            read_error = error

    pipeline_ui._render_pose_heatmap(job_dir, manifest, pose_data, read_error)

    errors = [call[1][0] for call in calls if call[0] == "error"]
    assert any(expected_message in message for message in errors)
    assert not any(call[0] == "image" for call in calls)


def test_heatmap_is_not_attempted_when_pose_stage_is_incomplete(
    tmp_path,
    monkeypatch,
):
    calls = _streamlit_spy(monkeypatch)
    monkeypatch.setattr(
        pipeline_ui,
        "clean_positions",
        lambda *_args, **_kwargs: pytest.fail("heatmap should not be generated"),
    )

    pipeline_ui._render_pose_heatmap(
        tmp_path,
        _heatmap_manifest(pose_status="running"),
        None,
    )

    assert calls == []


def test_heatmap_rejects_pose_output_outside_job_directory(tmp_path, monkeypatch):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    outside_pose = tmp_path / "outside.csv"
    outside_pose.write_text(
        "frame_index,side,court_x_ft,court_y_ft\n0,near,10,20\n",
        encoding="utf-8",
    )
    calls = _streamlit_spy(monkeypatch)

    pipeline_ui._render_pose_heatmap(
        job_dir,
        _heatmap_manifest(output=str(outside_pose)),
        None,
    )

    errors = [call[1][0] for call in calls if call[0] == "error"]
    assert any("pose output path is invalid" in message for message in errors)


def test_unreadable_pose_output_does_not_block_other_downloads(tmp_path, monkeypatch):
    job_id = "unreadable-pose"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "ball_detections.csv").write_text("frame_index\n0\n", encoding="utf-8")
    (job_dir / "pose_detections.csv").write_bytes(b"\xff")
    (job_dir / "strokes.json").write_text("[]", encoding="utf-8")
    original_read_bytes = type(job_dir).read_bytes

    def fail_pose_read(path):
        if path.name == "pose_detections.csv":
            raise OSError("permission denied")
        return original_read_bytes(path)

    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(type(job_dir), "read_bytes", fail_pose_read)
    calls = _streamlit_spy(monkeypatch)

    pipeline_ui._render_results(job_id, _heatmap_manifest(output="pose_detections.csv"))

    downloads = [call[1][0] for call in calls if call[0] == "download"]
    errors = [call[1][0] for call in calls if call[0] == "error"]
    assert downloads == ["Download ball_detections.csv", "Download strokes.json"]
    assert any("Could not read pose detections output" in message for message in errors)
