import hashlib
import json
import os

import pytest

from scripts import run_pipeline


def _skip_overlay_worker(monkeypatch):
    def complete_overlay(
        _job_id,
        _jobs_root,
        _job_dir,
        progress_path,
        _heartbeat_path,
        progress,
        _worker_creation_time,
    ):
        progress.update(
            stage="overlay",
            analysis_status="completed",
            overlay_status="completed",
        )
        run_pipeline._write_progress(progress_path, progress)

    monkeypatch.setattr(run_pipeline, "_run_overlay_worker", complete_overlay)


def test_run_worker_persists_stage_progress_and_completion(tmp_path, monkeypatch):
    jobs_root = tmp_path / "jobs"
    video = tmp_path / "clip.mp4"
    calibration = tmp_path / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "progress.json").write_text(
        json.dumps({"job_id": job_id, "status": "running"}),
        encoding="utf-8",
    )

    def fake_run_pipeline(_video, _calibration, _jobs_root, progress_callback):
        (job_dir / "manifest.json").write_text(
            json.dumps({"stages": {"ball": {"status": "running"}}}),
            encoding="utf-8",
        )
        progress_callback(25, 100, "Processed 25 frames.")
        return {"job_id": job_id}

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fake_run_pipeline)
    _skip_overlay_worker(monkeypatch)

    result = run_pipeline.run_job("run", job_id, jobs_root, video, calibration)

    progress = json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 0
    assert progress["stage"] is None
    assert progress["status"] == "completed"
    assert progress["done"] == progress["total"] == 1
    if os.name == "nt":
        assert progress["worker_creation_time"] == (
            run_pipeline._current_process_creation_time()
        )


def test_worker_persists_failure_details(tmp_path, monkeypatch):
    jobs_root = tmp_path / "jobs"
    video = tmp_path / "clip.mp4"
    calibration = tmp_path / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "progress.json").write_text(
        json.dumps({"job_id": job_id, "status": "running"}),
        encoding="utf-8",
    )

    def fail_pipeline(*_args, **_kwargs):
        raise RuntimeError("model weights unavailable")

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fail_pipeline)

    result = run_pipeline.run_job("run", job_id, jobs_root, video, calibration)

    progress = json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 1
    assert progress["status"] == "failed"
    assert progress["error"] == {
        "type": "RuntimeError",
        "message": "model weights unavailable",
    }


def test_worker_heartbeat_is_written_and_updated_by_progress(tmp_path, monkeypatch):
    jobs_root = tmp_path / "jobs"
    video = tmp_path / "clip.mp4"
    calibration = tmp_path / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)

    def fake_run_pipeline(_video, _calibration, _jobs_root, progress_callback):
        heartbeat_path = job_dir / "worker.heartbeat"
        initial_heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        progress_callback(25, 100, "Processed 25 frames.")
        updated_heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        assert initial_heartbeat["worker_pid"] == run_pipeline.os.getpid()
        assert updated_heartbeat["worker_pid"] == run_pipeline.os.getpid()
        if run_pipeline.os.name == "nt":
            assert initial_heartbeat["worker_creation_time"] == (
                run_pipeline._current_process_creation_time()
            )
        assert updated_heartbeat["updated_at"] >= initial_heartbeat["updated_at"]
        (job_dir / "manifest.json").write_text("{}", encoding="utf-8")
        return {"job_id": job_id}

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fake_run_pipeline)
    _skip_overlay_worker(monkeypatch)

    result = run_pipeline.run_job("run", job_id, jobs_root, video, calibration)

    assert result == 0


def test_resume_without_manifest_runs_from_staged_inputs_and_cleans_them(
    tmp_path,
    monkeypatch,
):
    jobs_root = tmp_path / "jobs"
    staging_dir = jobs_root / ".pending" / "job-recovery"
    staging_dir.mkdir(parents=True)
    video = staging_dir / "input.mp4"
    calibration = staging_dir / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text('{"calibration": true}', encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "running",
                "staging_dir": str(staging_dir),
            }
        ),
        encoding="utf-8",
    )
    called = {}

    def fake_run_pipeline(video_arg, calibration_arg, jobs_root_arg, **kwargs):
        called.update(
            video=video_arg,
            calibration=calibration_arg,
            jobs_root=jobs_root_arg,
            progress_callback=kwargs["progress_callback"],
        )
        (job_dir / "manifest.json").write_text("{}", encoding="utf-8")
        return {"job_id": job_id}

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fake_run_pipeline)
    _skip_overlay_worker(monkeypatch)

    result = run_pipeline.run_job(
        "resume",
        job_id,
        jobs_root,
        video,
        calibration,
        staging_dir,
    )

    assert result == 0
    assert called["video"] == video
    assert called["calibration"] == calibration
    assert called["jobs_root"] == jobs_root
    assert not staging_dir.exists()


def test_pre_manifest_failure_retains_staged_inputs(tmp_path, monkeypatch):
    jobs_root = tmp_path / "jobs"
    staging_dir = jobs_root / ".pending" / "job-recovery"
    staging_dir.mkdir(parents=True)
    video = staging_dir / "input.mp4"
    calibration = staging_dir / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "progress.json").write_text(
        json.dumps({"job_id": job_id, "status": "running"}),
        encoding="utf-8",
    )

    def fail_before_manifest(*_args, **_kwargs):
        raise RuntimeError("failed before manifest creation")

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fail_before_manifest)

    result = run_pipeline.run_job(
        "run",
        job_id,
        jobs_root,
        video,
        calibration,
        staging_dir,
    )

    assert result == 1
    assert staging_dir.is_dir()
    assert video.is_file()
    assert calibration.is_file()
    assert not (job_dir / "manifest.json").exists()


def test_resume_fallback_respects_pipeline_lock(tmp_path):
    jobs_root = tmp_path / "jobs"
    staging_dir = jobs_root / ".pending" / "job-recovery"
    staging_dir.mkdir(parents=True)
    video = staging_dir / "input.mp4"
    calibration = staging_dir / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    progress_path = job_dir / "progress.json"
    progress_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "running",
                "worker_pid": 42,
            }
        ),
        encoding="utf-8",
    )

    with run_pipeline.pipeline._job_lock(job_dir / ".pipeline.lock"):
        result = run_pipeline.run_job(
            "resume",
            job_id,
            jobs_root,
            video,
            calibration,
            staging_dir,
        )

    assert result == 2
    assert json.loads(progress_path.read_text(encoding="utf-8"))["worker_pid"] == 42
    assert not (job_dir / "manifest.json").exists()
    assert staging_dir.is_dir()


def test_worker_does_not_overwrite_progress_when_pipeline_lock_is_held(
    tmp_path,
    monkeypatch,
):
    jobs_root = tmp_path / "jobs"
    video = tmp_path / "clip.mp4"
    calibration = tmp_path / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    progress_path = job_dir / "progress.json"
    original = {"job_id": job_id, "status": "running", "worker_pid": 42}
    progress_path.write_text(json.dumps(original), encoding="utf-8")

    def already_running(*_args, **_kwargs):
        raise run_pipeline.pipeline.JobAlreadyRunningError("locked")

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", already_running)

    result = run_pipeline.run_job("run", job_id, jobs_root, video, calibration)

    assert result == 2
    assert json.loads(progress_path.read_text(encoding="utf-8"))["worker_pid"] == 42


def _overlay_worker_fixture(tmp_path):
    jobs_root = tmp_path / "jobs"
    video = tmp_path / "clip.mp4"
    calibration = tmp_path / "calibration.json"
    video.write_bytes(b"video")
    calibration.write_text("{}", encoding="utf-8")
    job_id = hashlib.sha256(b"video").hexdigest()
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "progress.json").write_text(
        json.dumps({"job_id": job_id, "status": "running"}),
        encoding="utf-8",
    )
    task_dir = job_dir / ".overlay_tasks" / ("a" * 32)
    task_dir.mkdir(parents=True)
    return jobs_root, video, calibration, job_id, job_dir, task_dir


def _install_overlay_worker(monkeypatch, task_dir, job_dir, exit_code):
    task_progress_path = task_dir / "progress.json"
    states_seen = []

    class FakeProcess:
        pid = 12345

        def __init__(self):
            self.poll_count = 0

        def poll(self):
            self.poll_count += 1
            states_seen.append(
                json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
            )
            status = "running" if self.poll_count == 1 else (
                "completed" if exit_code == 0 else "failed"
            )
            task_progress_path.write_text(
                json.dumps(
                    {
                        "status": status,
                        "phase": "rendering" if status == "running" else status,
                        "done": 2 if status == "running" else 1,
                        "total": 2 if status == "running" else 1,
                        "message": f"Overlay {status}.",
                        "error": (
                            {"message": "encoder failed"}
                            if status == "failed"
                            else None
                        ),
                    }
                ),
                encoding="utf-8",
            )
            return None if self.poll_count == 1 else exit_code

    processes = []

    def fake_popen(command, **_kwargs):
        processes.append(command)
        return FakeProcess()

    monkeypatch.setattr(run_pipeline.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run_pipeline.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        run_pipeline.pipeline_overlay,
        "prepare_overlay_task",
        lambda *_args: ("a" * 64, task_dir),
    )
    return processes, states_seen


def test_worker_automatically_launches_overlay_after_analysis(
    tmp_path,
    monkeypatch,
):
    jobs_root, video, calibration, job_id, job_dir, task_dir = (
        _overlay_worker_fixture(tmp_path)
    )
    calls = []

    def fake_run_pipeline(*_args, **_kwargs):
        calls.append("analysis")
        return {"job_id": job_id}

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fake_run_pipeline)
    commands, states_seen = _install_overlay_worker(
        monkeypatch,
        task_dir,
        job_dir,
        exit_code=0,
    )

    result = run_pipeline.run_job("run", job_id, jobs_root, video, calibration)

    progress = json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 0
    assert calls == ["analysis"]
    assert len(commands) == 1
    assert commands[0][1] == str(run_pipeline.OVERLAY_WORKER_PATH)
    assert states_seen[0]["analysis_status"] == "completed"
    assert states_seen[0]["overlay_status"] == "starting"
    assert states_seen[1]["overlay_status"] == "running"
    assert progress["analysis_status"] == "completed"
    assert progress["overlay_status"] == "completed"
    assert progress["status"] == "completed"


def test_overlay_failure_preserves_completed_analysis_results(
    tmp_path,
    monkeypatch,
):
    jobs_root, video, calibration, job_id, job_dir, task_dir = (
        _overlay_worker_fixture(tmp_path)
    )
    analysis_output = job_dir / "ball_detections.csv"

    def fake_run_pipeline(*_args, **_kwargs):
        analysis_output.write_text("frame_index,x,y\n", encoding="utf-8")
        return {"job_id": job_id}

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fake_run_pipeline)
    _install_overlay_worker(monkeypatch, task_dir, job_dir, exit_code=1)

    result = run_pipeline.run_job("run", job_id, jobs_root, video, calibration)

    progress = json.loads((job_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 1
    assert analysis_output.is_file()
    assert progress["analysis_status"] == "completed"
    assert progress["overlay_status"] == "failed"
    assert progress["failure_stage"] == "overlay"
    assert progress["status"] == "failed"
    assert progress["error"]["message"] == "encoder failed"


def test_overlay_retry_does_not_rerun_analysis(tmp_path, monkeypatch):
    jobs_root, _video, _calibration, job_id, job_dir, task_dir = (
        _overlay_worker_fixture(tmp_path)
    )
    progress_path = job_dir / "progress.json"
    progress_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "failed",
                "analysis_status": "completed",
                "overlay_status": "failed",
                "failure_stage": "overlay",
            }
        ),
        encoding="utf-8",
    )

    def fail_if_analysis_runs(*_args, **_kwargs):
        pytest.fail("Overlay retry must not rerun pipeline analysis.")

    monkeypatch.setattr(run_pipeline.pipeline, "run_pipeline", fail_if_analysis_runs)
    commands, _states_seen = _install_overlay_worker(
        monkeypatch,
        task_dir,
        job_dir,
        exit_code=0,
    )

    result = run_pipeline.run_job("overlay", job_id, jobs_root)

    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert result == 0
    assert len(commands) == 1
    assert progress["analysis_status"] == "completed"
    assert progress["overlay_status"] == "completed"
    assert progress["status"] == "completed"


@pytest.mark.parametrize("directory_name", ["not-pending", ".pending/job-../nested"])
def test_worker_rejects_staging_directory_outside_pending_root(
    tmp_path,
    directory_name,
):
    jobs_root = tmp_path / "jobs"
    staging_dir = tmp_path / directory_name

    with pytest.raises(ValueError):
        run_pipeline._safe_staging_dir(staging_dir, jobs_root)
