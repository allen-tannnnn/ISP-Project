import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from courtvision import pipeline_overlay
from courtvision.ui import pipeline_ui
from scripts import run_pipeline_overlay


@pytest.mark.parametrize(
    "writer",
    [
        run_pipeline_overlay._write_json_atomic,
        pipeline_ui._write_overlay_progress_atomic,
    ],
)
@pytest.mark.parametrize("winerror", (5, 32, 33))
def test_overlay_progress_writer_retries_transient_replace_errors(
    tmp_path,
    monkeypatch,
    writer,
    winerror,
):
    progress_path = tmp_path / "progress.json"
    progress_path.write_text('{"status": "old"}', encoding="utf-8")
    original_replace = run_pipeline_overlay.os.replace
    replace_calls = []
    delays = []

    def replace_with_transient_errors(source, destination):
        replace_calls.append((source, destination))
        if len(replace_calls) < 3:
            error = PermissionError("temporary sharing violation")
            error.winerror = winerror
            raise error
        original_replace(source, destination)

    monkeypatch.setattr(run_pipeline_overlay.os, "replace", replace_with_transient_errors)
    monkeypatch.setattr(run_pipeline_overlay.time, "sleep", delays.append)

    writer(progress_path, {"status": "updated"})

    assert json.loads(progress_path.read_text(encoding="utf-8")) == {
        "status": "updated"
    }
    assert len(replace_calls) == 3
    assert delays == [0.025, 0.05]


@pytest.mark.parametrize(
    "writer",
    [
        run_pipeline_overlay._write_json_atomic,
        pipeline_ui._write_overlay_progress_atomic,
    ],
)
@pytest.mark.parametrize("winerror", (5, 32, 33))
def test_overlay_progress_writer_propagates_exhausted_replace_errors(
    tmp_path,
    monkeypatch,
    writer,
    winerror,
):
    progress_path = tmp_path / "progress.json"
    original = {"status": "old"}
    progress_path.write_text(json.dumps(original), encoding="utf-8")
    replace_calls = []

    def always_denied(_source, _destination):
        replace_calls.append(True)
        error = PermissionError("access denied")
        error.winerror = winerror
        raise error

    monkeypatch.setattr(run_pipeline_overlay.os, "replace", always_denied)
    monkeypatch.setattr(run_pipeline_overlay.time, "sleep", lambda _delay: None)

    with pytest.raises(PermissionError, match="access denied"):
        writer(progress_path, {"status": "updated"})

    assert len(replace_calls) == pipeline_overlay.OVERLAY_PROGRESS_REPLACE_ATTEMPTS
    assert json.loads(progress_path.read_text(encoding="utf-8")) == original
    assert list(tmp_path.glob(".*.tmp")) == []


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (32, 24),
    )
    if not writer.isOpened():
        raise AssertionError("OpenCV could not create the synthetic MP4 video.")
    try:
        for _ in range(10):
            writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    finally:
        writer.release()


def _prepared_job(tmp_path):
    video_path = tmp_path / "input.mp4"
    _write_video(video_path)
    job_id = pipeline_ui._hash_file(video_path)
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    saved_video = job_dir / "input.mp4"
    saved_video.write_bytes(video_path.read_bytes())

    calibration_sha256 = hashlib.sha256(b"saved calibration").hexdigest()
    output_hashes = {
        name: hashlib.sha256(f"{name} artifact".encode()).hexdigest()
        for name in ("ball", "pose", "strokes")
    }
    manifest = {
        "inputs": {
            "video_file": saved_video.name,
            "video_sha256": job_id,
            "calibration_sha256": calibration_sha256,
        },
        "stages": {
            name: {"status": "completed", "output_sha256": digest}
            for name, digest in output_hashes.items()
        },
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    signature, components, signature_payload = pipeline_ui._pipeline_overlay_signature(
        job_id,
        manifest,
        calibration_sha256,
    )

    ball_track = pd.DataFrame(
        {
            "frame_index": [0, 5],
            "x": [10.0, 20.0],
            "y": [10.0, 15.0],
            "status": ["detected", "detected"],
        }
    )
    bounces = pd.DataFrame(columns=("frame_index", "x_px", "y_px", "call"))
    pose = pd.DataFrame(columns=("frame_index", "time_sec", "side"))
    strokes = []
    task_dir = pipeline_ui._overlay_task_dir(job_dir, signature)
    pipeline_ui._write_overlay_bundle(
        task_dir,
        job_id,
        signature,
        components,
        signature_payload,
        ball_track,
        bounces,
        pose,
        strokes,
    )
    return (
        job_id,
        job_dir,
        task_dir,
        signature,
        video_path,
        ball_track,
        bounces,
        pose,
        strokes,
    )


def test_overlay_worker_renders_prepared_bundle_and_persists_separate_progress(
    tmp_path,
    monkeypatch,
):
    (
        job_id,
        job_dir,
        task_dir,
        signature,
        video_path,
        ball_track,
        bounces,
        pose,
        strokes,
    ) = _prepared_job(tmp_path)
    calls = []
    reported_phases = []

    def fake_render(video, output, **kwargs):
        calls.append((video, kwargs))
        for phase, done, total in (
            ("rendering", 1, 10),
            ("encoding", 0, 10),
        ):
            kwargs["phase_callback"](phase, done, total)
            reported_phases.append(
                json.loads((task_dir / "progress.json").read_text())["phase"]
            )
        Path(output).write_bytes(video_path.read_bytes())
        kwargs["phase_callback"]("complete", 10, 10)
        return {"warning": None}

    monkeypatch.setattr(run_pipeline_overlay, "render_overlay", fake_render)

    result = run_pipeline_overlay.run_job(job_id, tmp_path, signature)

    output_path = job_dir / f"annotated-overlay-{signature}.mp4"
    progress = json.loads((task_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 0
    assert progress["status"] == "completed"
    assert progress["phase"] == "complete"
    assert progress["output_sha256"] == pipeline_ui._hash_file(output_path)
    assert calls[0][0] == job_dir / "input.mp4"
    assert calls[0][1]["ball_df"].equals(ball_track)
    assert calls[0][1]["bounces_df"].equals(bounces)
    assert calls[0][1]["pose_df"].equals(pose)
    assert calls[0][1]["strokes"] == strokes
    assert calls[0][1]["max_duration_s"] is None
    assert calls[0][1]["ffmpeg_timeout_s"] is None
    assert (
        calls[0][1]["max_height"] == pipeline_ui._OVERLAY_RENDER_SETTINGS["max_height"]
    )
    assert progress["signature"] == signature
    assert reported_phases == ["rendering", "encoding"]
    assert not (job_dir / "progress.json").exists()
    assert not (task_dir / "bundle.json").exists()


def test_overlay_worker_preserves_an_existing_valid_output_on_retry(
    tmp_path,
    monkeypatch,
):
    job_id, job_dir, task_dir, signature, video_path, *_ = _prepared_job(tmp_path)
    output_path = job_dir / f"annotated-overlay-{signature}.mp4"
    output_path.write_bytes(video_path.read_bytes())
    original_bytes = output_path.read_bytes()
    (task_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "signature": signature,
                "status": "failed",
                "error": {"message": "previous attempt failed"},
            }
        ),
        encoding="utf-8",
    )

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("A valid completed output must not be overwritten.")

    monkeypatch.setattr(run_pipeline_overlay, "render_overlay", fail_if_called)

    result = run_pipeline_overlay.run_job(job_id, tmp_path, signature)

    progress = json.loads((task_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 0
    assert progress["status"] == "completed"
    assert output_path.read_bytes() == original_bytes


def test_overlay_worker_persists_render_failures(tmp_path, monkeypatch):
    job_id, _job_dir, task_dir, signature, *_ = _prepared_job(tmp_path)

    def fail_render(*_args, **_kwargs):
        raise RuntimeError("encode failed")

    monkeypatch.setattr(run_pipeline_overlay, "render_overlay", fail_render)

    result = run_pipeline_overlay.run_job(job_id, tmp_path, signature)

    progress = json.loads((task_dir / "progress.json").read_text(encoding="utf-8"))
    assert result == 1
    assert progress["status"] == "failed"
    assert progress["error"]["message"] == "encode failed"
    assert (task_dir / "bundle.json").is_file()
