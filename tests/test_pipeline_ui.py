import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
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


def test_saved_job_selection_defaults_to_latest_and_preserves_user_choice(
    tmp_path,
    monkeypatch,
):
    older_job = tmp_path / "older-job"
    latest_job = tmp_path / "latest-job"
    invalid_job = tmp_path / "invalid-job"
    older_job.mkdir()
    latest_job.mkdir()
    invalid_job.mkdir()
    for job_dir, updated_at in (
        (older_job, "2026-01-01T10:00:00+00:00"),
        (latest_job, "2026-01-02T10:00:00+00:00"),
    ):
        (job_dir / "progress.json").write_text(
            json.dumps(
                {
                    "job_id": job_dir.name,
                    "status": "completed",
                    "updated_at": updated_at,
                }
            ),
            encoding="utf-8",
        )
    (invalid_job / "progress.json").write_text("{invalid", encoding="utf-8")
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)

    session_state = {}
    options_seen = []
    selected_jobs = []
    status_jobs = []

    def selectbox(_label, *, options, format_func, key):
        options_seen.append(list(options))
        selected_jobs.append(session_state[key])
        return session_state[key]

    monkeypatch.setattr(
        pipeline_ui,
        "st",
        SimpleNamespace(
            subheader=lambda *_args: None,
            caption=lambda *_args: None,
            button=lambda *_args, **_kwargs: False,
            info=lambda *_args: None,
            selectbox=selectbox,
            session_state=session_state,
        ),
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_render_job_status",
        lambda job_id: status_jobs.append(job_id),
    )

    pipeline_ui.render_pipeline_ui(None, None, None)

    assert session_state["pipeline_job_selection"] == "latest-job"
    assert options_seen[-1] == ["latest-job", "older-job"]
    assert selected_jobs[-1] == status_jobs[-1] == "latest-job"

    session_state["pipeline_job_selection"] = "older-job"
    pipeline_ui.render_pipeline_ui(None, None, None)

    assert selected_jobs[-1] == status_jobs[-1] == "older-job"


def test_saved_job_selection_handles_only_invalid_job_data(tmp_path, monkeypatch):
    invalid_job = tmp_path / "invalid-job"
    invalid_job.mkdir()
    (invalid_job / "progress.json").write_text("{invalid", encoding="utf-8")
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    info_messages = []
    session_state = {}
    monkeypatch.setattr(
        pipeline_ui,
        "st",
        SimpleNamespace(
            subheader=lambda *_args: None,
            caption=lambda *_args: None,
            button=lambda *_args, **_kwargs: False,
            info=lambda message: info_messages.append(message),
            session_state=session_state,
        ),
    )

    pipeline_ui.render_pipeline_ui(None, None, None)

    assert info_messages == ["No saved processing jobs yet."]
    assert "pipeline_job_selection" not in session_state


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
    assert pipeline_ui._pid_state(4321) is pipeline_ui._ProcessState.UNKNOWN


def test_windows_access_denied_process_query_is_unknown(monkeypatch):
    monkeypatch.setattr(pipeline_ui.os, "name", "nt")
    monkeypatch.setattr(
        pipeline_ui,
        "_windows_process_creation_time",
        lambda _process_id: (_ for _ in ()).throw(
            PermissionError(5, "Access is denied.")
        ),
    )

    assert pipeline_ui._pid_state(4321, 987654) is pipeline_ui._ProcessState.UNKNOWN
    assert pipeline_ui._pid_is_alive(4321, 987654)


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


def test_overlay_retry_respects_existing_overlay_worker_lock(
    tmp_path,
    monkeypatch,
):
    job_id = "overlay-retry-lock"
    signature = "a" * 64
    job_dir = tmp_path / job_id
    task_dir = pipeline_ui._overlay_task_dir(job_dir, signature)
    task_dir.mkdir(parents=True)
    (job_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "failed",
                "overlay_signature": signature,
            }
        ),
        encoding="utf-8",
    )
    (task_dir / "worker.lock").write_text(
        json.dumps({"worker_pid": os.getpid()}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(
        pipeline_ui.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail(
            "Must not launch another pipeline worker while overlay lock is held."
        ),
    )

    with pytest.raises(JobAlreadyRunningError):
        pipeline_ui._launch_worker(job_id, "overlay")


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
            warning=record("warning"),
            video=record("video"),
            progress=record("progress"),
            button=lambda *args, **kwargs: (
                calls.append(("button", args, kwargs)) or False
            ),
            session_state={},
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
        read_paths.append(path.getvalue().replace(b"\r\n", b"\n"))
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
    assert read_paths.count(pose_data.encode()) == 1
    subheaders = [call[1][0] for call in calls if call[0] == "subheader"]
    assert subheaders[-3:] == [
        "Player heatmap",
        "Bounce map",
        "Annotated overlay",
    ]
    image_index = next(index for index, call in enumerate(calls) if call[0] == "image")
    assert image_index < next(
        index
        for index, call in enumerate(calls)
        if call[0] == "subheader" and call[1][0] == "Bounce map"
    )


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


_BOUNCE_CSV = (
    "frame_index,time_sec,detected,confidence,center_x_px,center_y_px,"
    "bbox_x1,bbox_y1,bbox_x2,bbox_y2\n"
    "0,0,1,0.9,10,20,5,15,15,25\n"
)


def _valid_saved_calibration():
    court_points = [(0.0, 0.0), (36.0, 0.0), (36.0, 78.0), (0.0, 78.0)]
    return json.dumps(
        pipeline_ui.calibration_to_dict(
            court_points,
            court_points,
            np.eye(3),
            "doubles_corners",
            (36, 78),
        )
    ).encode()


def _write_bounce_job(
    tmp_path,
    *,
    ball_contents=_BOUNCE_CSV,
    calibration_contents=None,
    write_calibration=True,
):
    job_id = "bounce-job"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    if ball_contents is not None:
        ball_bytes = (
            ball_contents.encode("utf-8")
            if isinstance(ball_contents, str)
            else ball_contents
        )
        (job_dir / "ball_detections.csv").write_bytes(ball_bytes)
    else:
        ball_bytes = b""

    calibration_bytes = (
        _valid_saved_calibration()
        if calibration_contents is None
        else calibration_contents
    )
    if write_calibration:
        (job_dir / "calibration-job.json").write_bytes(calibration_bytes)

    manifest = {
        "inputs": {
            "calibration_file": "calibration-job.json",
            "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        },
        "stages": {
            "ball": {
                "status": "completed",
                "output": "ball_detections.csv",
                "output_sha256": hashlib.sha256(ball_bytes).hexdigest(),
            }
        },
    }
    return job_id, job_dir, manifest


def test_pipeline_bounce_map_reuses_ball_dataframe_and_reads_csv_once(
    tmp_path,
    monkeypatch,
):
    job_id, _job_dir, manifest = _write_bounce_job(tmp_path)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    calls = _streamlit_spy(monkeypatch)
    original_read_csv = pipeline_ui.pd.read_csv
    reads = []
    loaded_data = []
    prepared_inputs = []
    rendered = []

    def track_read_csv(path, *args, **kwargs):
        reads.append(path.getvalue())
        data = original_read_csv(path, *args, **kwargs)
        loaded_data.append(data)
        return data

    mapped_bounces = pipeline_ui.pd.DataFrame()
    monkeypatch.setattr(pipeline_ui.pd, "read_csv", track_read_csv)
    monkeypatch.setattr(
        pipeline_ui,
        "prepare_bounce_map",
        lambda data, _homography, **_kwargs: (
            prepared_inputs.append(data) or data,
            mapped_bounces,
        ),
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_render_bounce_results",
        lambda bounces, **kwargs: rendered.append((bounces, kwargs)),
    )

    pipeline_ui._render_results(job_id, manifest)

    assert reads == [_BOUNCE_CSV.encode()]
    assert prepared_inputs == [loaded_data[0]]
    assert rendered == [
        (
            mapped_bounces,
            {"key_prefix": f"pipeline_{job_id}_"},
        )
    ]
    assert [call[0] for call in calls].count("download") == 1
    assert [call[0] for call in calls].count("dataframe") == 1


def test_pipeline_bounce_results_are_cached_across_renders(tmp_path, monkeypatch):
    job_id, _job_dir, manifest = _write_bounce_job(tmp_path)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    _streamlit_spy(monkeypatch)
    prepare_calls = []
    render_calls = []
    monkeypatch.setattr(
        pipeline_ui,
        "prepare_bounce_map",
        lambda *_args, **_kwargs: (
            prepare_calls.append(True)
            or pipeline_ui.pd.DataFrame(columns=("frame_index", "x", "y", "status")),
            pipeline_ui.pd.DataFrame(),
        ),
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_render_bounce_results",
        lambda *_args, **_kwargs: render_calls.append(True),
    )

    pipeline_ui._render_results(job_id, manifest)
    pipeline_ui._render_results(job_id, manifest)

    assert prepare_calls == [True]
    assert render_calls == [True, True]


@pytest.mark.parametrize(
    ("calibration_contents", "write_calibration", "expected_message"),
    [
        (None, False, "Could not read saved job calibration"),
        (b"{invalid", True, "Could not read saved job calibration"),
        (b"{}", True, "Saved job calibration is invalid"),
    ],
)
def test_pipeline_bounce_map_reports_missing_or_invalid_calibration(
    tmp_path,
    monkeypatch,
    calibration_contents,
    write_calibration,
    expected_message,
):
    job_id, _job_dir, manifest = _write_bounce_job(
        tmp_path,
        calibration_contents=calibration_contents,
        write_calibration=write_calibration,
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    calls = _streamlit_spy(monkeypatch)
    rendered = []
    monkeypatch.setattr(
        pipeline_ui,
        "_render_bounce_results",
        lambda *_args, **_kwargs: rendered.append(True),
    )

    pipeline_ui._render_results(job_id, manifest)

    errors = [call[1][0] for call in calls if call[0] == "error"]
    assert any(expected_message in message for message in errors)
    assert not rendered
    assert [call[0] for call in calls].count("download") == 1
    assert [call[0] for call in calls].count("dataframe") == 1


@pytest.mark.parametrize(
    ("ball_contents", "expected_message"),
    [
        (None, "ball detections are unavailable"),
        (b"\xff", "Could not read ball detections for bounce map"),
        ("wrong_header\n1\n", "missing required columns"),
    ],
)
def test_pipeline_bounce_map_reports_missing_or_invalid_ball_data(
    tmp_path,
    monkeypatch,
    ball_contents,
    expected_message,
):
    job_id, _job_dir, manifest = _write_bounce_job(
        tmp_path,
        ball_contents=ball_contents,
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    calls = _streamlit_spy(monkeypatch)
    rendered = []
    monkeypatch.setattr(
        pipeline_ui,
        "_render_bounce_results",
        lambda *_args, **_kwargs: rendered.append(True),
    )

    pipeline_ui._render_results(job_id, manifest)

    errors = [call[1][0] for call in calls if call[0] == "error"]
    assert any(expected_message in message for message in errors)
    assert not rendered


def test_ball_output_hash_change_invalidates_cached_bounce_results(
    tmp_path,
    monkeypatch,
):
    job_id, _job_dir, manifest = _write_bounce_job(tmp_path)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    _streamlit_spy(monkeypatch)
    prepare_calls = []
    monkeypatch.setattr(
        pipeline_ui,
        "prepare_bounce_map",
        lambda *_args, **_kwargs: (
            prepare_calls.append(True)
            or pipeline_ui.pd.DataFrame(columns=("frame_index", "x", "y", "status")),
            pipeline_ui.pd.DataFrame(),
        ),
    )
    monkeypatch.setattr(
        pipeline_ui, "_render_bounce_results", lambda *_args, **_kwargs: None
    )

    pipeline_ui._render_results(job_id, manifest)
    manifest["stages"]["ball"]["output_sha256"] = "changed-output-hash"
    pipeline_ui._render_results(job_id, manifest)

    assert prepare_calls == [True, True]


def test_failed_bounce_detection_is_not_cached(tmp_path, monkeypatch):
    job_id, _job_dir, manifest = _write_bounce_job(tmp_path)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    calls = _streamlit_spy(monkeypatch)
    prepare_calls = []
    rendered = []

    def prepare(_data, _homography, **_kwargs):
        prepare_calls.append(True)
        if len(prepare_calls) == 1:
            raise ValueError("temporary failure")
        return (
            pipeline_ui.pd.DataFrame(columns=("frame_index", "x", "y", "status")),
            pipeline_ui.pd.DataFrame(),
        )

    monkeypatch.setattr(pipeline_ui, "prepare_bounce_map", prepare)
    monkeypatch.setattr(
        pipeline_ui,
        "_render_bounce_results",
        lambda *_args, **_kwargs: rendered.append(True),
    )

    pipeline_ui._render_results(job_id, manifest)
    pipeline_ui._render_results(job_id, manifest)

    assert prepare_calls == [True, True]
    assert rendered == [True]
    assert any(
        "temporary failure" in call[1][0] for call in calls if call[0] == "error"
    )


def test_bounce_render_failure_does_not_remove_existing_results(
    tmp_path,
    monkeypatch,
):
    job_id, _job_dir, manifest = _write_bounce_job(tmp_path)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    calls = _streamlit_spy(monkeypatch)
    monkeypatch.setattr(
        pipeline_ui,
        "prepare_bounce_map",
        lambda *_args, **_kwargs: (
            pipeline_ui.pd.DataFrame(columns=("frame_index", "x", "y", "status")),
            pipeline_ui.pd.DataFrame(),
        ),
    )

    def fail_render(*_args, **_kwargs):
        raise ValueError("cannot render map")

    monkeypatch.setattr(pipeline_ui, "_render_bounce_results", fail_render)

    pipeline_ui._render_results(job_id, manifest)

    assert [call[0] for call in calls].count("download") == 1
    assert [call[0] for call in calls].count("dataframe") == 1
    assert any(
        "Could not render bounce map: cannot render map" in call[1][0]
        for call in calls
        if call[0] == "error"
    )


def _write_complete_overlay_job(tmp_path):
    video_bytes = b"selected job video"
    job_id = hashlib.sha256(video_bytes).hexdigest()
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "input.mp4").write_bytes(video_bytes)
    calibration_bytes = _valid_saved_calibration()
    (job_dir / "calibration-job.json").write_bytes(calibration_bytes)

    ball_bytes = _BOUNCE_CSV.encode()
    pose_bytes = (
        b"frame_index,time_sec,side,court_x_ft,court_y_ft\n"
        b"0,0.0,near,10,20\n"
        b"4,0.1,near,11,21\n"
    )
    strokes_bytes = b"[]"
    (job_dir / "ball_detections.csv").write_bytes(ball_bytes)
    (job_dir / "pose_detections.csv").write_bytes(pose_bytes)
    (job_dir / "strokes.json").write_bytes(strokes_bytes)
    manifest = {
        "inputs": {
            "video_file": "input.mp4",
            "video_sha256": job_id,
            "calibration_file": "calibration-job.json",
            "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        },
        "stages": {
            "ball": {
                "status": "completed",
                "output": "ball_detections.csv",
                "output_sha256": hashlib.sha256(ball_bytes).hexdigest(),
            },
            "pose": {
                "status": "completed",
                "output": "pose_detections.csv",
                "output_sha256": hashlib.sha256(pose_bytes).hexdigest(),
            },
            "strokes": {
                "status": "completed",
                "output": "strokes.json",
                "output_sha256": hashlib.sha256(strokes_bytes).hexdigest(),
            },
        },
    }
    return job_id, job_dir, manifest


def test_completed_results_pass_prepared_data_to_overlay_bundle_once(
    tmp_path,
    monkeypatch,
):
    job_id, job_dir, manifest = _write_complete_overlay_job(tmp_path)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    _streamlit_spy(monkeypatch)
    monkeypatch.setattr(pipeline_ui, "_render_pose_heatmap", lambda *_args: None)
    monkeypatch.setattr(
        pipeline_ui, "_render_bounce_results", lambda *_args, **_kw: None
    )
    loaded_data = []
    read_csv = pipeline_ui.pd.read_csv

    def track_read_csv(path, *args, **kwargs):
        data = read_csv(path, *args, **kwargs)
        loaded_data.append((path.getvalue(), data))
        return data

    monkeypatch.setattr(pipeline_ui.pd, "read_csv", track_read_csv)
    cleaned_track = pipeline_ui.pd.DataFrame(
        {
            "frame_index": [0],
            "x": [10.0],
            "y": [12.0],
            "status": ["detected"],
        }
    )
    mapped_bounces = pipeline_ui.pd.DataFrame(
        columns=(
            "frame_index",
            "x_px",
            "y_px",
            "call",
            "court_x_ft",
            "court_y_ft",
            "on_court",
        )
    )
    prepared_inputs = []
    monkeypatch.setattr(
        pipeline_ui,
        "prepare_bounce_map",
        lambda data, _homography, **_kwargs: (
            prepared_inputs.append(data) or cleaned_track,
            mapped_bounces,
        ),
    )
    bundles = []
    write_bundle = pipeline_ui._write_overlay_bundle

    def capture_bundle(*args):
        bundles.append(args)
        write_bundle(*args)

    monkeypatch.setattr(pipeline_ui, "_write_overlay_bundle", capture_bundle)

    def launch(job_id_arg, signature, task_dir, *, prepare_bundle):
        prepare_bundle()
        pipeline_ui._write_json_atomic(
            task_dir / "progress.json",
            {
                "job_id": job_id_arg,
                "signature": signature,
                "status": "running",
                "phase": "starting",
                "worker_pid": os.getpid(),
                "updated_at": pipeline_ui._utc_now(),
            },
        )

    monkeypatch.setattr(pipeline_ui, "_launch_overlay_worker", launch)
    monkeypatch.setattr(pipeline_ui, "_overlay_worker_is_alive", lambda *_args: True)

    pipeline_ui._render_results(job_id, manifest)

    assert [contents for contents, _data in loaded_data] == [
        _BOUNCE_CSV.encode(),
        (
            b"frame_index,time_sec,side,court_x_ft,court_y_ft\n"
            b"0,0.0,near,10,20\n"
            b"4,0.1,near,11,21\n"
        ),
    ]
    assert prepared_inputs == [loaded_data[0][1]]
    assert len(bundles) == 1
    assert bundles[0][5] is cleaned_track
    assert bundles[0][6] is mapped_bounces
    assert bundles[0][7] is loaded_data[1][1]
    assert bundles[0][8] == []
    assert (job_dir / ".overlay_tasks").is_dir()


def test_overlay_failure_requires_an_explicit_retry(tmp_path, monkeypatch):
    job_id, job_dir, manifest = _write_complete_overlay_job(tmp_path)
    calls = _streamlit_spy(monkeypatch)
    calibration_sha256 = manifest["inputs"]["calibration_sha256"]
    signature, _components, _payload = pipeline_ui._pipeline_overlay_signature(
        job_id,
        manifest,
        calibration_sha256,
    )
    task_dir = pipeline_ui._overlay_task_dir(job_dir, signature)
    task_dir.mkdir(parents=True)
    pipeline_ui._write_json_atomic(
        task_dir / "progress.json",
        {
            "job_id": job_id,
            "signature": signature,
            "status": "failed",
            "error": {"message": "encoder failed"},
        },
    )
    cleaned_track = pipeline_ui.pd.DataFrame(
        columns=("frame_index", "x", "y", "status")
    )
    bounces = pipeline_ui.pd.DataFrame(columns=("frame_index", "x_px", "y_px", "call"))
    pose = pipeline_ui.pd.DataFrame()
    launches = []
    monkeypatch.setattr(
        pipeline_ui,
        "_launch_overlay_worker",
        lambda *_args, **_kwargs: launches.append(True),
    )

    pipeline_ui._render_pipeline_overlay(
        job_id,
        job_dir,
        manifest,
        cleaned_track,
        bounces,
        pose,
        [],
        calibration_sha256,
        ball_read_error=None,
        pose_read_error=None,
        strokes_read_error=None,
    )
    pipeline_ui._render_pipeline_overlay(
        job_id,
        job_dir,
        manifest,
        cleaned_track,
        bounces,
        pose,
        [],
        calibration_sha256,
        ball_read_error=None,
        pose_read_error=None,
        strokes_read_error=None,
    )
    assert launches == []
    assert [call[0] for call in calls].count("button") == 2

    monkeypatch.setattr(
        pipeline_ui.st,
        "button",
        lambda *_args, **_kwargs: True,
    )
    pipeline_ui._render_pipeline_overlay(
        job_id,
        job_dir,
        manifest,
        cleaned_track,
        bounces,
        pose,
        [],
        calibration_sha256,
        ball_read_error=None,
        pose_read_error=None,
        strokes_read_error=None,
    )
    assert launches == [True]


def test_managed_overlay_is_not_started_from_streamlit(tmp_path, monkeypatch):
    job_id, job_dir, manifest = _write_complete_overlay_job(tmp_path)
    calls = _streamlit_spy(monkeypatch)
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)
    (job_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "running",
                "analysis_status": "completed",
                "overlay_status": "preparing",
                "message": "Preparing from the background worker.",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_launch_overlay_worker",
        lambda *_args, **_kwargs: pytest.fail(
            "Managed overlay rendering must not start from Streamlit."
        ),
    )

    pipeline_ui._render_pipeline_overlay(
        job_id,
        job_dir,
        manifest,
        pipeline_ui.pd.DataFrame(),
        pipeline_ui.pd.DataFrame(),
        pipeline_ui.pd.DataFrame(),
        [],
        manifest["inputs"]["calibration_sha256"],
        ball_read_error=None,
        pose_read_error=None,
        strokes_read_error=None,
    )

    assert any(
        call[0] == "info" and call[1][0] == "Preparing from the background worker."
        for call in calls
    )


def test_overlay_worker_death_is_marked_failed_before_retry(tmp_path, monkeypatch):
    job_id = "overlay-worker-death"
    signature = hashlib.sha256(b"overlay signature").hexdigest()
    task_dir = pipeline_ui._overlay_task_dir(tmp_path / job_id, signature)
    task_dir.mkdir(parents=True)
    old_time = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    (task_dir / "heartbeat.json").write_text(
        json.dumps({"worker_pid": 1234, "updated_at": old_time}),
        encoding="utf-8",
    )
    (task_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "signature": signature,
                "status": "running",
                "worker_pid": 1234,
                "updated_at": old_time,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_pid_state",
        lambda *_args: pipeline_ui._ProcessState.DEAD,
    )

    progress = pipeline_ui._load_overlay_task(job_id, signature, task_dir)

    assert progress["status"] == "failed"
    assert progress["error"]["type"] == "WorkerInterrupted"


def test_stale_overlay_worker_is_not_retried_while_still_alive(
    tmp_path,
    monkeypatch,
):
    job_id = "overlay-worker-stale"
    signature = hashlib.sha256(b"stale overlay signature").hexdigest()
    task_dir = pipeline_ui._overlay_task_dir(tmp_path / job_id, signature)
    task_dir.mkdir(parents=True)
    old_time = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    (task_dir / "heartbeat.json").write_text(
        json.dumps({"worker_pid": 1234, "updated_at": old_time}),
        encoding="utf-8",
    )
    (task_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "signature": signature,
                "status": "running",
                "worker_pid": 1234,
                "updated_at": old_time,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_pid_state",
        lambda *_args: pipeline_ui._ProcessState.ALIVE,
    )

    progress = pipeline_ui._load_overlay_task(job_id, signature, task_dir)

    assert progress["status"] == "stalled"
    assert progress["worker_pid"] == 1234
    persisted_progress = json.loads(
        (task_dir / "progress.json").read_text(encoding="utf-8")
    )
    assert persisted_progress["status"] == "running"
    with pytest.raises(pipeline_ui.JobAlreadyRunningError):
        pipeline_ui._launch_overlay_worker(job_id, signature, task_dir)
    persisted_progress = json.loads(
        (task_dir / "progress.json").read_text(encoding="utf-8")
    )
    assert persisted_progress["status"] == "running"


def test_malformed_worker_lock_is_removed_when_persisted_owner_is_dead(
    tmp_path,
    monkeypatch,
):
    job_id = "overlay-malformed-lock"
    signature = hashlib.sha256(b"malformed lock signature").hexdigest()
    task_dir = pipeline_ui._overlay_task_dir(tmp_path / job_id, signature)
    task_dir.mkdir(parents=True)
    worker_lock = task_dir / "worker.lock"
    worker_lock.write_text('{"worker_pid":', encoding="utf-8")
    (task_dir / "heartbeat.json").write_text(
        json.dumps(
            {
                "worker_pid": 1234,
                "worker_creation_time": 5678,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (task_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "signature": signature,
                "status": "running",
                "worker_pid": 1234,
                "worker_creation_time": 5678,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pipeline_ui,
        "_pid_state",
        lambda *_args: pipeline_ui._ProcessState.DEAD,
    )

    progress = pipeline_ui._load_overlay_task(job_id, signature, task_dir)

    assert progress["status"] == "failed"
    assert worker_lock.exists()

    class FakeProcess:
        pid = 9876

        def poll(self):
            return None

    monkeypatch.setattr(
        pipeline_ui.subprocess,
        "Popen",
        lambda *_args, **_kwargs: FakeProcess(),
    )
    pipeline_ui._ACTIVE_OVERLAY_WORKERS.clear()
    pipeline_ui._launch_overlay_worker(job_id, signature, task_dir)
    assert not worker_lock.exists()
    pipeline_ui._ACTIVE_OVERLAY_WORKERS.clear()


def test_unverifiable_malformed_lock_owner_cannot_be_retried(
    tmp_path,
    monkeypatch,
):
    job_id = "overlay-unknown-lock-owner"
    signature = hashlib.sha256(b"unknown lock owner").hexdigest()
    task_dir = pipeline_ui._overlay_task_dir(tmp_path / job_id, signature)
    task_dir.mkdir(parents=True)
    worker_lock = task_dir / "worker.lock"
    worker_lock.write_text("{", encoding="utf-8")
    (task_dir / "heartbeat.json").write_text(
        json.dumps(
            {
                "worker_pid": 4321,
                "worker_creation_time": 987654,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (task_dir / "progress.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "signature": signature,
                "status": "running",
                "worker_pid": 4321,
                "worker_creation_time": 987654,
                "updated_at": datetime.now(UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline_ui.os, "name", "nt")
    monkeypatch.setattr(
        pipeline_ui,
        "_windows_process_creation_time",
        lambda _process_id: (_ for _ in ()).throw(
            PermissionError(5, "Access is denied.")
        ),
    )
    pipeline_ui._ACTIVE_OVERLAY_WORKERS.clear()
    monkeypatch.setattr(
        pipeline_ui.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("must not launch another worker"),
    )

    progress = pipeline_ui._load_overlay_task(job_id, signature, task_dir)
    assert progress["status"] == "stalled"
    assert progress["recovery_state"] == "unknown"
    assert worker_lock.exists()
    persisted_progress = json.loads(
        (task_dir / "progress.json").read_text(encoding="utf-8")
    )
    assert persisted_progress["status"] == "running"

    with pytest.raises(pipeline_ui.JobAlreadyRunningError):
        pipeline_ui._launch_overlay_worker(job_id, signature, task_dir)
    persisted_progress = json.loads(
        (task_dir / "progress.json").read_text(encoding="utf-8")
    )
    assert persisted_progress["status"] == "running"


def test_concurrent_overlay_launch_prepares_bundle_only_under_launch_lock(
    tmp_path,
    monkeypatch,
):
    job_id = "overlay-concurrent-launch"
    signature = hashlib.sha256(b"concurrent overlay launch").hexdigest()
    task_dir = pipeline_ui._overlay_task_dir(tmp_path / job_id, signature)
    first_preparing = threading.Event()
    finish_first_prepare = threading.Event()
    second_prepared = []

    class FakeProcess:
        pid = 9876

    def fake_prepare_first():
        (task_dir / "bundle.json").write_text("first", encoding="utf-8")
        first_preparing.set()
        if not finish_first_prepare.wait(timeout=5):
            raise AssertionError("Timed out waiting to finish the first preparation.")

    monkeypatch.setattr(
        pipeline_ui.subprocess,
        "Popen",
        lambda *_args, **_kwargs: FakeProcess(),
    )
    pipeline_ui._ACTIVE_OVERLAY_WORKERS.clear()
    with ThreadPoolExecutor(max_workers=1) as executor:
        first_launch = executor.submit(
            pipeline_ui._launch_overlay_worker,
            job_id,
            signature,
            task_dir,
            prepare_bundle=fake_prepare_first,
        )
        try:
            assert first_preparing.wait(timeout=5)
            with pytest.raises(pipeline_ui.JobAlreadyRunningError):
                pipeline_ui._launch_overlay_worker(
                    job_id,
                    signature,
                    task_dir,
                    prepare_bundle=lambda: second_prepared.append(True),
                )
        finally:
            finish_first_prepare.set()
        first_launch.result(timeout=5)
        pipeline_ui._ACTIVE_OVERLAY_WORKERS.clear()

    assert second_prepared == []
    assert (task_dir / "bundle.json").read_text(encoding="utf-8") == "first"


def test_existing_overlay_worker_lock_prevents_bundle_preparation(
    tmp_path,
    monkeypatch,
):
    job_id = "overlay-existing-worker-lock"
    signature = hashlib.sha256(b"existing overlay worker lock").hexdigest()
    task_dir = pipeline_ui._overlay_task_dir(tmp_path / job_id, signature)
    task_dir.mkdir(parents=True)
    worker_lock = task_dir / "worker.lock"
    worker_lock.write_text(
        json.dumps({"worker_pid": os.getpid()}),
        encoding="utf-8",
    )
    bundle_path = task_dir / "bundle.json"
    bundle_path.write_text("existing bundle", encoding="utf-8")
    prepared = []
    monkeypatch.setattr(
        pipeline_ui.subprocess,
        "Popen",
        lambda *_args, **_kwargs: pytest.fail("must not launch another worker"),
    )
    pipeline_ui._ACTIVE_OVERLAY_WORKERS.clear()

    with pytest.raises(pipeline_ui.JobAlreadyRunningError):
        pipeline_ui._launch_overlay_worker(
            job_id,
            signature,
            task_dir,
            prepare_bundle=lambda: prepared.append(True),
        )

    assert prepared == []
    assert worker_lock.exists()
    assert bundle_path.read_text(encoding="utf-8") == "existing bundle"


def test_overlay_signature_changes_with_artifacts_and_settings(
    tmp_path,
    monkeypatch,
):
    job_id, _job_dir, manifest = _write_complete_overlay_job(tmp_path)
    calibration_sha256 = manifest["inputs"]["calibration_sha256"]
    initial_signature, _components, _payload = pipeline_ui._pipeline_overlay_signature(
        job_id,
        manifest,
        calibration_sha256,
    )

    changed_manifest = json.loads(json.dumps(manifest))
    changed_manifest["stages"]["pose"]["output_sha256"] = "changed-pose-hash"
    artifact_signature, _components, _payload = pipeline_ui._pipeline_overlay_signature(
        job_id,
        changed_manifest,
        calibration_sha256,
    )
    changed_settings = dict(pipeline_ui._OVERLAY_RENDER_SETTINGS)
    changed_settings["max_height"] += 1
    monkeypatch.setattr(pipeline_ui, "_OVERLAY_RENDER_SETTINGS", changed_settings)
    settings_signature, _components, _payload = pipeline_ui._pipeline_overlay_signature(
        job_id,
        manifest,
        calibration_sha256,
    )

    assert artifact_signature != initial_signature
    assert settings_signature != initial_signature


def test_overlay_ui_displays_signature_matched_completed_video(
    tmp_path,
    monkeypatch,
):
    job_id, job_dir, manifest = _write_complete_overlay_job(tmp_path)
    calls = _streamlit_spy(monkeypatch)
    calibration_sha256 = manifest["inputs"]["calibration_sha256"]
    signature, _components, _payload = pipeline_ui._pipeline_overlay_signature(
        job_id,
        manifest,
        calibration_sha256,
    )
    output_path = job_dir / f"annotated-overlay-{signature}.mp4"
    output_path.write_bytes(b"rendered video")
    task_dir = pipeline_ui._overlay_task_dir(job_dir, signature)
    task_dir.mkdir(parents=True)
    pipeline_ui._write_json_atomic(
        task_dir / "progress.json",
        {
            "job_id": job_id,
            "signature": signature,
            "status": "completed",
            "output_size": output_path.stat().st_size,
            "output_mtime_ns": output_path.stat().st_mtime_ns,
            "output_sha256": pipeline_ui._hash_file(output_path),
        },
    )
    monkeypatch.setattr(pipeline_ui, "JOBS_ROOT", tmp_path)

    pipeline_ui._render_pipeline_overlay(
        job_id,
        job_dir,
        manifest,
        pipeline_ui.pd.DataFrame(),
        pipeline_ui.pd.DataFrame(),
        pipeline_ui.pd.DataFrame(),
        [],
        calibration_sha256,
        ball_read_error=None,
        pose_read_error=None,
        strokes_read_error=None,
    )

    assert [call[0] for call in calls if call[0] == "video"]
    download = next(call for call in calls if call[0] == "download")
    assert download[1][0] == "Download annotated video"
    assert download[2]["data"]() == b"rendered video"
