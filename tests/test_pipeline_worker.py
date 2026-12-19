import hashlib
import json
import os

import pytest

from scripts import run_pipeline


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


@pytest.mark.parametrize("directory_name", ["not-pending", ".pending/job-../nested"])
def test_worker_rejects_staging_directory_outside_pending_root(
    tmp_path,
    directory_name,
):
    jobs_root = tmp_path / "jobs"
    staging_dir = tmp_path / directory_name

    with pytest.raises(ValueError):
        run_pipeline._safe_staging_dir(staging_dir, jobs_root)
