import csv
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from courtvision import pipeline
from courtvision.stages.ball import RESULT_COLUMNS as BALL_COLUMNS
from courtvision.stages.pose import RESULT_COLUMNS as POSE_COLUMNS


@pytest.fixture
def pipeline_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video_path = tmp_path / "clip.mp4"
    calibration_path = tmp_path / "calibration.json"
    jobs_root = tmp_path / "jobs"
    models = {
        "ball_model": tmp_path / "ball.pt",
        "pose_model": tmp_path / "yolov8n-pose.pt",
        "stroke_model": tmp_path / "stroke.pt",
    }
    video_path.write_bytes(b"synthetic video content")
    calibration_path.write_text('{"calibration": 1}', encoding="utf-8")
    for model_path in models.values():
        model_path.write_bytes(model_path.name.encode("utf-8"))
    return {
        "video": video_path,
        "calibration": calibration_path,
        "jobs_root": jobs_root,
        **models,
    }


def _write_valid_output(stage_name, output_path):
    if stage_name == "ball":
        columns = BALL_COLUMNS
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            csv.writer(output_file).writerow(columns)
    elif stage_name == "pose":
        columns = POSE_COLUMNS
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            csv.writer(output_file).writerow(columns)
    else:
        output_path.write_text("[]\n", encoding="utf-8")


def _install_fake_stages(monkeypatch, calls):
    def fake_stage(stage_name, output_index):
        def run(*args, **_kwargs):
            calls.append(stage_name)
            output_path = Path(args[output_index])
            _write_valid_output(stage_name, output_path)
            return {"output_path": output_path, "rows_written": 0}

        return run

    monkeypatch.setattr(pipeline, "run_ball", fake_stage("ball", 1))
    monkeypatch.setattr(pipeline, "run_pose", fake_stage("pose", 2))
    monkeypatch.setattr(pipeline, "run_strokes", fake_stage("strokes", 2))


def _run(inputs, **overrides):
    return pipeline.run_pipeline(
        inputs["video"],
        inputs["calibration"],
        inputs["jobs_root"],
        ball_model=inputs["ball_model"],
        stroke_model=inputs["stroke_model"],
        **overrides,
    )


def _manifest_path(inputs):
    video_hash = hashlib.sha256(inputs["video"].read_bytes()).hexdigest()
    return inputs["jobs_root"] / video_hash / pipeline.MANIFEST_NAME


def test_job_identity_uses_video_content_and_creates_atomic_manifest(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    _install_fake_stages(monkeypatch, calls)

    manifest = _run(pipeline_inputs)

    video_hash = hashlib.sha256(pipeline_inputs["video"].read_bytes()).hexdigest()
    assert manifest["job_id"] == video_hash
    assert _manifest_path(pipeline_inputs).is_file()
    assert json.loads(_manifest_path(pipeline_inputs).read_text(encoding="utf-8"))
    assert not list(_manifest_path(pipeline_inputs).parent.glob(".manifest-*.tmp"))

    same_content_video = pipeline_inputs["video"].with_name("renamed.mp4")
    same_content_video.write_bytes(pipeline_inputs["video"].read_bytes())
    same_content_manifest = pipeline.run_pipeline(
        same_content_video,
        pipeline_inputs["calibration"],
        pipeline_inputs["jobs_root"],
        ball_model=pipeline_inputs["ball_model"],
        stroke_model=pipeline_inputs["stroke_model"],
    )
    assert same_content_manifest["job_id"] == video_hash

    changed_video = pipeline_inputs["video"].with_name("changed.mp4")
    changed_video.write_bytes(b"different video content")
    changed_manifest = pipeline.run_pipeline(
        changed_video,
        pipeline_inputs["calibration"],
        pipeline_inputs["jobs_root"],
        ball_model=pipeline_inputs["ball_model"],
        stroke_model=pipeline_inputs["stroke_model"],
    )
    assert changed_manifest["job_id"] != video_hash
    assert calls == ["ball", "pose", "strokes", "ball", "pose", "strokes"]


def test_inputs_are_persisted_with_verified_hashes(pipeline_inputs, monkeypatch):
    calls = []
    _install_fake_stages(monkeypatch, calls)

    manifest = _run(pipeline_inputs)

    job_dir = _manifest_path(pipeline_inputs).parent
    inputs = manifest["inputs"]
    video_copy = job_dir / inputs["video_file"]
    calibration_copy = job_dir / inputs["calibration_file"]
    assert video_copy.read_bytes() == pipeline_inputs["video"].read_bytes()
    assert calibration_copy.read_bytes() == pipeline_inputs["calibration"].read_bytes()
    assert hashlib.sha256(video_copy.read_bytes()).hexdigest() == inputs["video_sha256"]
    assert (
        hashlib.sha256(calibration_copy.read_bytes()).hexdigest()
        == inputs["calibration_sha256"]
    )


def test_resume_by_job_id_works_without_original_inputs(pipeline_inputs, monkeypatch):
    calls = []
    _install_fake_stages(monkeypatch, calls)
    manifest = _run(pipeline_inputs)
    manifest["stages"]["pose"]["status"] = "failed"
    _manifest_path(pipeline_inputs).write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    pipeline_inputs["video"].unlink()
    pipeline_inputs["calibration"].unlink()

    resumed_manifest = pipeline.resume_pipeline(
        manifest["job_id"], pipeline_inputs["jobs_root"]
    )

    assert calls == ["ball", "pose", "strokes", "pose"]
    assert resumed_manifest["stages"]["pose"]["status"] == "completed"


def test_stages_run_in_order_and_fingerprints_include_all_inputs(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    _install_fake_stages(monkeypatch, calls)

    manifest = _run(pipeline_inputs, ball_step=3)

    assert calls == ["ball", "pose", "strokes"]
    stages = manifest["stages"]
    assert all(stage["status"] == "completed" for stage in stages.values())
    assert (
        stages["ball"]["fingerprint"]["video_sha256"]
        == manifest["inputs"]["video_sha256"]
    )
    assert stages["ball"]["fingerprint"]["calibration_sha256"] is None
    assert (
        stages["ball"]["fingerprint"]["model_sha256"]
        == hashlib.sha256(pipeline_inputs["ball_model"].read_bytes()).hexdigest()
    )
    assert stages["ball"]["fingerprint"]["parameters"]["step"] == 3
    assert stages["ball"]["fingerprint"]["parameter_sha256"]
    assert (
        stages["pose"]["fingerprint"]["calibration_sha256"]
        == manifest["inputs"]["calibration_sha256"]
    )
    assert (
        stages["pose"]["fingerprint"]["model_sha256"]
        == hashlib.sha256(pipeline_inputs["pose_model"].read_bytes()).hexdigest()
    )
    assert stages["strokes"]["fingerprint"]["calibration_sha256"] is None
    assert (
        stages["strokes"]["fingerprint"]["model_sha256"]
        == hashlib.sha256(pipeline_inputs["stroke_model"].read_bytes()).hexdigest()
    )


def test_resume_skips_valid_completed_stages(pipeline_inputs, monkeypatch):
    calls = []
    _install_fake_stages(monkeypatch, calls)

    _run(pipeline_inputs)
    _run(pipeline_inputs)

    assert calls == ["ball", "pose", "strokes"]


def test_running_stage_is_incomplete_and_retried(pipeline_inputs, monkeypatch):
    calls = []
    _install_fake_stages(monkeypatch, calls)
    _run(pipeline_inputs)
    calls.clear()
    manifest_path = _manifest_path(pipeline_inputs)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stages"]["pose"]["status"] = "running"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    resumed_manifest = _run(pipeline_inputs)

    assert calls == ["pose"]
    assert resumed_manifest["stages"]["pose"]["status"] == "completed"


def test_changed_calibration_and_parameters_invalidate_only_affected_stages(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    _install_fake_stages(monkeypatch, calls)
    initial_manifest = _run(pipeline_inputs)
    old_calibration_copy = (
        _manifest_path(pipeline_inputs).parent
        / initial_manifest["inputs"]["calibration_file"]
    )

    pipeline_inputs["calibration"].write_text(
        '{"calibration": 2}',
        encoding="utf-8",
    )
    updated_manifest = _run(pipeline_inputs)
    assert calls == ["ball", "pose", "strokes", "pose"]
    updated_calibration_copy = (
        _manifest_path(pipeline_inputs).parent
        / updated_manifest["inputs"]["calibration_file"]
    )
    assert old_calibration_copy.is_file()
    assert updated_calibration_copy.is_file()
    assert old_calibration_copy != updated_calibration_copy

    _run(pipeline_inputs, ball_step=3)
    assert calls == ["ball", "pose", "strokes", "pose", "ball"]


def test_pose_and_stroke_parameters_invalidate_only_their_stage(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    _install_fake_stages(monkeypatch, calls)
    _run(pipeline_inputs)

    _run(pipeline_inputs, pose_conf=0.35)
    assert calls == ["ball", "pose", "strokes", "pose"]

    _run(pipeline_inputs, pose_conf=0.35, stroke_conf=0.5)
    assert calls == ["ball", "pose", "strokes", "pose", "strokes"]


def test_changed_model_weights_invalidate_only_their_stage(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    _install_fake_stages(monkeypatch, calls)
    _run(pipeline_inputs)

    pipeline_inputs["stroke_model"].write_bytes(b"updated stroke weights")
    _run(pipeline_inputs)

    assert calls == ["ball", "pose", "strokes", "strokes"]


def test_missing_and_corrupt_outputs_are_rerun_selectively(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    _install_fake_stages(monkeypatch, calls)
    _run(pipeline_inputs)
    calls.clear()
    manifest_path = _manifest_path(pipeline_inputs)
    job_dir = manifest_path.parent
    (job_dir / "ball_detections.csv").unlink()
    (job_dir / "strokes.json").write_text("{invalid", encoding="utf-8")

    manifest = _run(pipeline_inputs)

    assert calls == ["ball", "strokes"]
    assert manifest["stages"]["ball"]["status"] == "completed"
    assert manifest["stages"]["strokes"]["status"] == "completed"
    assert manifest["stages"]["pose"]["status"] == "completed"


def test_interrupted_stage_is_incomplete_and_retried(
    pipeline_inputs,
    monkeypatch,
):
    calls = []

    def run_ball(*args, **kwargs):
        calls.append("ball")
        output_path = Path(args[1])
        _write_valid_output("ball", output_path)
        if len(calls) == 1:
            return {
                "output_path": output_path,
                "rows_written": 0,
                "interrupted": True,
            }
        return {
            "output_path": output_path,
            "rows_written": 0,
            "interrupted": False,
        }

    _install_fake_stages(monkeypatch, calls)
    monkeypatch.setattr(pipeline, "run_ball", run_ball)

    with pytest.raises(pipeline.PipelineInterruptedError):
        _run(pipeline_inputs)
    manifest = json.loads(_manifest_path(pipeline_inputs).read_text(encoding="utf-8"))
    assert manifest["stages"]["ball"]["status"] == "interrupted"
    assert (
        "partial output is incomplete" in manifest["stages"]["ball"]["error"]["message"]
    )

    manifest = _run(pipeline_inputs)
    assert calls == ["ball", "ball", "pose", "strokes"]
    assert manifest["stages"]["ball"]["status"] == "completed"


def test_failed_stage_records_error_and_traceback(pipeline_inputs, monkeypatch):
    calls = []

    def fail_ball(*_args, **_kwargs):
        calls.append("ball")
        raise ValueError("model initialization failed")

    _install_fake_stages(monkeypatch, calls)
    monkeypatch.setattr(pipeline, "run_ball", fail_ball)

    with pytest.raises(ValueError, match="model initialization failed"):
        _run(pipeline_inputs)

    manifest = json.loads(_manifest_path(pipeline_inputs).read_text(encoding="utf-8"))
    ball_stage = manifest["stages"]["ball"]
    assert calls == ["ball"]
    assert ball_stage["status"] == "failed"
    assert ball_stage["error"]["type"] == "ValueError"
    assert ball_stage["error"]["message"] == "model initialization failed"
    assert "fail_ball" in ball_stage["error"]["traceback"]
    with pytest.raises(ValueError, match="model initialization failed"):
        _run(pipeline_inputs)
    assert calls == ["ball", "ball"]


def test_stage_is_not_completed_when_its_output_is_invalid(
    pipeline_inputs,
    monkeypatch,
):
    calls = []

    def write_invalid_ball(*args, **_kwargs):
        calls.append("ball")
        output_path = Path(args[1])
        output_path.write_text("invalid,csv\n", encoding="utf-8")
        return {"output_path": output_path}

    _install_fake_stages(monkeypatch, calls)
    monkeypatch.setattr(pipeline, "run_ball", write_invalid_ball)

    with pytest.raises(pipeline.InvalidStageOutputError):
        _run(pipeline_inputs)

    manifest = json.loads(_manifest_path(pipeline_inputs).read_text(encoding="utf-8"))
    assert calls == ["ball"]
    assert manifest["stages"]["ball"]["status"] == "failed"
    assert manifest["stages"]["ball"]["error"]["type"] == "InvalidStageOutputError"


def test_output_validation_accepts_empty_outputs_and_checks_rows(tmp_path):
    ball_path = tmp_path / "ball.csv"
    pose_path = tmp_path / "pose.csv"
    strokes_path = tmp_path / "strokes.json"
    for path, columns in (
        (ball_path, BALL_COLUMNS),
        (pose_path, POSE_COLUMNS),
    ):
        with path.open("w", newline="", encoding="utf-8") as output_file:
            csv.writer(output_file).writerow(columns)
    strokes_path.write_text("[]\n", encoding="utf-8")

    assert pipeline._validate_output(ball_path, "ball", 0)
    assert pipeline._validate_output(pose_path, "pose", 0)
    assert pipeline._validate_output(strokes_path, "strokes", 0)
    assert not pipeline._validate_output(ball_path, "ball", 1)

    with ball_path.open("a", newline="", encoding="utf-8") as output_file:
        csv.writer(output_file).writerow(["0", "0.0", "0", "", "", "", "", "", "", ""])
    assert pipeline._validate_output(ball_path, "ball", 1)
    assert not pipeline._validate_output(ball_path, "ball", 0)

    with ball_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(BALL_COLUMNS)
        writer.writerow(["0", "nan", "0", "", "", "", "", "", "", ""])
    assert not pipeline._validate_output(ball_path, "ball", 1)

    strokes_path.write_text(
        json.dumps(
            [
                {
                    "stroke": "forehand",
                    "start_frame": 0,
                    "peak_frame": 0,
                    "end_frame": 0,
                    "timestamp_sec": 0.0,
                    "conf": "0.8",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert not pipeline._validate_output(strokes_path, "strokes", 1)


def test_concurrent_run_for_same_job_fails_fast(
    pipeline_inputs,
    monkeypatch,
):
    calls = []
    entered_stage = threading.Event()
    release_stage = threading.Event()
    _install_fake_stages(monkeypatch, calls)

    def blocked_ball(*args, **_kwargs):
        calls.append("ball")
        entered_stage.set()
        if not release_stage.wait(timeout=10):
            raise TimeoutError("test did not release the ball stage")
        output_path = Path(args[1])
        _write_valid_output("ball", output_path)
        return {"output_path": output_path, "rows_written": 0}

    monkeypatch.setattr(pipeline, "run_ball", blocked_ball)

    with ThreadPoolExecutor(max_workers=1) as executor:
        worker = executor.submit(_run, pipeline_inputs)
        try:
            assert entered_stage.wait(timeout=10)
            with pytest.raises(
                pipeline.JobAlreadyRunningError,
                match="already running",
            ):
                _run(pipeline_inputs)
        finally:
            release_stage.set()
        worker.result(timeout=10)

    assert calls == ["ball", "pose", "strokes"]
