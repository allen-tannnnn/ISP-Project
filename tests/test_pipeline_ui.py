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
