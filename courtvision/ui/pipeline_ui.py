"""Streamlit controls for starting and monitoring resumable pipeline jobs."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from courtvision.analysis import (
    HEATMAP_MARGIN_X_FT,
    HEATMAP_MARGIN_Y_FT,
    build_heatmap,
    clean_positions,
    render_heatmap,
)
from courtvision.ball_tracking import bounces_to_court
from courtvision.calibration import (
    calibration_from_dict,
    calibration_to_dict,
    get_reference_points,
)
from courtvision.pipeline import JobAlreadyRunningError
from courtvision.ui.bounce_ui import (
    _prepare_bounce_data,
    _render_bounce_results,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JOBS_ROOT = PROJECT_ROOT / "data" / "jobs"
WORKER_PATH = PROJECT_ROOT / "scripts" / "run_pipeline.py"
OVERLAY_WORKER_PATH = PROJECT_ROOT / "scripts" / "run_pipeline_overlay.py"
_PROGRESS_NAME = "progress.json"
_LOG_NAME = "worker.log"
_HEARTBEAT_NAME = "worker.heartbeat"
_OVERLAY_TASKS_DIR = ".overlay_tasks"
_OVERLAY_LAUNCH_STALE_SECONDS = 60
_OVERLAY_RENDER_SETTINGS = {
    "max_height": 720,
    "trail_s": 0.3,
    "bounce_hold_s": 1.0,
    "max_duration_s": None,
    "ffmpeg_timeout_s": None,
}
_OVERLAY_TASK_VERSION = 1
_HEARTBEAT_STALE_SECONDS = 30 * 60
_PIPELINE_BOUNCE_CACHE_KEY = "pipeline_bounce_map_cache"
_ACTIVE_WORKERS: dict[str, subprocess.Popen] = {}
_ACTIVE_WORKERS_LOCK = threading.Lock()
_ACTIVE_OVERLAY_WORKERS: dict[tuple[str, str], subprocess.Popen] = {}
_ACTIVE_OVERLAY_WORKERS_LOCK = threading.Lock()


class _ProcessState(Enum):
    ALIVE = "alive"
    DEAD = "dead"
    UNKNOWN = "unknown"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        while True:
            chunk = input_file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, data: dict[str, object]) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".progress-",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(data, output_file, indent=2, sort_keys=True)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        value = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ValueError(f"Could not parse {path.name}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain a JSON object.")
    return value


def _process_is_alive(job_id: str, progress: dict[str, object]) -> bool:
    with _ACTIVE_WORKERS_LOCK:
        process = _ACTIVE_WORKERS.get(job_id)
    if process is not None:
        return process.poll() is None

    process_id = progress.get("worker_pid")
    creation_time = progress.get("worker_creation_time")
    if os.name == "nt" and type(creation_time) is not int:
        heartbeat = _read_json(JOBS_ROOT / job_id / _HEARTBEAT_NAME)
        if heartbeat is not None and heartbeat.get("worker_pid") == process_id:
            creation_time = heartbeat.get("worker_creation_time")
    return _pid_is_alive(
        process_id,
        creation_time,
    )


def _windows_process_creation_time(process_id: int) -> int | None:
    import ctypes
    from ctypes import wintypes

    class FileTime(ctypes.Structure):
        _fields_ = (
            ("low", wintypes.DWORD),
            ("high", wintypes.DWORD),
        )

    process_query_limited_information = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
    )
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id,
    )
    if not handle:
        error_code = ctypes.get_last_error()
        if error_code == 5:
            raise PermissionError(error_code, ctypes.FormatError(error_code))
        if error_code == 87:
            return None
        raise OSError(error_code, ctypes.FormatError(error_code))
    try:
        creation_time = FileTime()
        exit_time = FileTime()
        kernel_time = FileTime()
        user_time = FileTime()
        if not kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation_time),
            ctypes.byref(exit_time),
            ctypes.byref(kernel_time),
            ctypes.byref(user_time),
        ):
            error_code = ctypes.get_last_error()
            if error_code == 5:
                raise PermissionError(error_code, ctypes.FormatError(error_code))
            raise OSError(error_code, ctypes.FormatError(error_code))
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            error_code = ctypes.get_last_error()
            raise OSError(error_code, ctypes.FormatError(error_code))
        if exit_code.value != 259:
            return None
        return (creation_time.high << 32) | creation_time.low
    finally:
        kernel32.CloseHandle(handle)


def _pid_state(
    process_id: object,
    creation_time: object = None,
) -> _ProcessState:
    if type(process_id) is not int or process_id <= 0:
        return _ProcessState.UNKNOWN
    if os.name == "nt":
        try:
            actual_creation_time = _windows_process_creation_time(process_id)
        except OSError:
            return _ProcessState.UNKNOWN
        if actual_creation_time is None:
            return _ProcessState.DEAD
        if type(creation_time) is not int or creation_time <= 0:
            return _ProcessState.UNKNOWN
        return (
            _ProcessState.ALIVE
            if actual_creation_time == creation_time
            else _ProcessState.DEAD
        )

    try:
        os.kill(process_id, 0)
    except PermissionError:
        return _ProcessState.ALIVE
    except ProcessLookupError:
        return _ProcessState.DEAD
    except OSError:
        return _ProcessState.UNKNOWN
    return _ProcessState.ALIVE


def _pid_is_alive(process_id: object, creation_time: object = None) -> bool:
    return _pid_state(process_id, creation_time) is not _ProcessState.DEAD


def _heartbeat_is_stale(job_dir: Path, progress: dict[str, object]) -> bool:
    heartbeat = _read_json(job_dir / _HEARTBEAT_NAME)
    timestamp = None
    if heartbeat is not None and heartbeat.get("worker_pid") == progress.get(
        "worker_pid"
    ):
        timestamp = heartbeat.get("updated_at")
    if not isinstance(timestamp, str):
        timestamp = progress.get("updated_at")
    if not isinstance(timestamp, str):
        return False
    try:
        updated_at = datetime.fromisoformat(timestamp)
    except ValueError:
        return False
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    age = (datetime.now(UTC) - updated_at).total_seconds()
    return age > _HEARTBEAT_STALE_SECONDS


def _manifest_stage(manifest: dict[str, object] | None) -> str | None:
    if manifest is None:
        return None
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        return None
    running_stages = [
        name
        for name, stage in stages.items()
        if isinstance(name, str)
        and isinstance(stage, dict)
        and stage.get("status") == "running"
    ]
    return running_stages[0] if len(running_stages) == 1 else None


def _manifest_failure(
    manifest: dict[str, object] | None,
) -> tuple[str, dict[str, object]] | None:
    if manifest is None:
        return None
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        return None
    for name, stage in stages.items():
        if (
            isinstance(name, str)
            and isinstance(stage, dict)
            and stage.get("status") == "failed"
        ):
            error = stage.get("error")
            return name, error if isinstance(error, dict) else {}
    return None


def _load_job_state(job_id: str) -> tuple[dict[str, object], dict[str, object] | None]:
    job_dir = JOBS_ROOT / job_id
    progress = _read_json(job_dir / _PROGRESS_NAME) or {
        "job_id": job_id,
        "status": "starting",
        "message": "Waiting for the worker to initialize.",
    }
    manifest = _read_json(job_dir / "manifest.json")

    if progress.get("status") in ("running", "stalled"):
        if not _process_is_alive(job_id, progress):
            failure = _manifest_failure(manifest)
            if failure is None:
                status = "interrupted"
                message = (
                    "The worker exited before reporting completion. "
                    "Resume to retry any incomplete stage."
                )
                error = {
                    "type": "WorkerInterrupted",
                    "message": "The worker process is no longer running.",
                }
                failed_stage = _manifest_stage(manifest)
            else:
                failed_stage, error = failure
                status = "failed"
                message = f"The {failed_stage} stage failed."
            progress = {
                **progress,
                "status": status,
                "stage": failed_stage or progress.get("stage"),
                "message": message,
                "error": error,
                "updated_at": _utc_now(),
                "finished_at": _utc_now(),
            }
            _write_json_atomic(job_dir / _PROGRESS_NAME, progress)
        elif _heartbeat_is_stale(job_dir, progress):
            progress.update(
                status="stalled",
                message=(
                    "The worker is still running but has not reported progress "
                    "for at least 30 minutes. No duplicate worker was started."
                ),
            )
            _write_json_atomic(job_dir / _PROGRESS_NAME, progress)
        elif progress.get("status") == "stalled":
            progress.update(
                status="running",
                message="The worker has reported progress again.",
            )
            _write_json_atomic(job_dir / _PROGRESS_NAME, progress)

    stage = _manifest_stage(manifest)
    if stage is not None:
        if progress.get("stage") != stage:
            progress["done"] = 0
            progress["total"] = 0
            progress["message"] = f"Starting {stage} stage."
        progress["stage"] = stage
    return progress, manifest


def _job_ids() -> list[str]:
    if not JOBS_ROOT.is_dir():
        return []
    return sorted(
        (
            directory.name
            for directory in JOBS_ROOT.iterdir()
            if directory.is_dir()
            and not directory.name.startswith(".")
            and (
                (directory / _PROGRESS_NAME).is_file()
                or (directory / "manifest.json").is_file()
            )
        ),
        reverse=True,
    )


def _job_label(job_id: str) -> str:
    try:
        progress, manifest = _load_job_state(job_id)
    except (OSError, ValueError):
        return f"{job_id[:12]} · status unavailable"
    status = progress.get("status", "unknown")
    label = progress.get("display_name")
    if not isinstance(label, str) and manifest is not None:
        inputs = manifest.get("inputs")
        source_path = inputs.get("video_path") if isinstance(inputs, dict) else None
        if isinstance(source_path, str):
            label = Path(source_path).name
    title = f"{label} · " if isinstance(label, str) and label else ""
    return f"{title}{job_id[:12]} · {status}"


def _launch_worker(
    job_id: str,
    mode: str,
    *,
    video_path: Path | None = None,
    calibration_path: Path | None = None,
    staging_dir: Path | None = None,
    display_name: str | None = None,
) -> None:
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    with _ACTIVE_WORKERS_LOCK:
        existing_process = _ACTIVE_WORKERS.get(job_id)
        if existing_process is not None and existing_process.poll() is None:
            raise JobAlreadyRunningError(f"Job is already running: {job_id}")

        old_progress = _read_json(job_dir / _PROGRESS_NAME) or {}
        if old_progress.get("status") in ("running", "stalled") and _process_is_alive(
            job_id,
            old_progress,
        ):
            raise JobAlreadyRunningError(f"Job is already running: {job_id}")
        started_at = _utc_now()
        progress = {
            **old_progress,
            "job_id": job_id,
            "display_name": display_name or old_progress.get("display_name"),
            "status": "running",
            "stage": "starting",
            "done": 0,
            "total": 0,
            "message": "Starting worker.",
            "attempt_started_at": started_at,
            "updated_at": started_at,
            "worker_pid": None,
            "worker_creation_time": None,
            "error": None,
        }
        if staging_dir is not None:
            progress["staging_dir"] = str(staging_dir)
        progress.pop("finished_at", None)
        heartbeat_path = job_dir / _HEARTBEAT_NAME
        try:
            heartbeat_path.unlink()
        except FileNotFoundError:
            pass
        _write_json_atomic(job_dir / _PROGRESS_NAME, progress)

        command = [
            sys.executable,
            str(WORKER_PATH),
            mode,
            "--job-id",
            job_id,
            "--jobs-root",
            str(JOBS_ROOT),
        ]
        if video_path is not None:
            command.extend(("--video", str(video_path)))
        if calibration_path is not None:
            command.extend(("--calibration", str(calibration_path)))
        if staging_dir is not None:
            command.extend(("--staging-dir", str(staging_dir)))

        log_file = (job_dir / _LOG_NAME).open("ab")
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
            )
        except OSError as error:
            log_file.close()
            progress.update(
                status="failed",
                message=f"Could not start the worker: {error}",
                error={"type": type(error).__name__, "message": str(error)},
                updated_at=_utc_now(),
            )
            _write_json_atomic(job_dir / _PROGRESS_NAME, progress)
            raise
        else:
            log_file.close()
            _ACTIVE_WORKERS[job_id] = process
            try:
                latest_progress = _read_json(job_dir / _PROGRESS_NAME) or progress
                latest_progress.update(
                    worker_pid=process.pid,
                    updated_at=_utc_now(),
                )
                _write_json_atomic(job_dir / _PROGRESS_NAME, latest_progress)
            except OSError as error:
                st.warning(
                    "The worker started, but its process information could not be saved. "
                    f"Worker tracking will use this app session: {error}"
                )


def _start_new_job(
    video_path: str | Path | None,
    homography,
    metadata,
    video_name: str | None,
) -> str:
    if video_path is None or homography is None or metadata is None:
        raise ValueError("Upload a video and complete court calibration first.")
    source_path = Path(video_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Uploaded video is no longer available: {source_path}")

    calibration_points = st.session_state.get("calibration_points")
    if not isinstance(calibration_points, (list, tuple)) or len(calibration_points) < 4:
        raise ValueError("Select all four court corners before processing.")
    preset = st.session_state.get("calibration_preset")
    if not isinstance(preset, str):
        raise TypeError("The calibration preset is missing.")
    court_points = st.session_state.get("calibration_court_points")
    if court_points is None:
        court_points = get_reference_points(preset)
    calibration_document = calibration_to_dict(
        calibration_points[:4],
        court_points[:4],
        homography,
        preset,
        (metadata.width, metadata.height),
        video_name=video_name or source_path.name,
    )

    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    staging_root = JOBS_ROOT / ".pending"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix="job-", dir=staging_root))
    staged_video = staging_dir / "input.mp4"
    staged_calibration = staging_dir / "calibration.json"
    job_id = None
    try:
        shutil.copyfile(source_path, staged_video)
        staged_calibration.write_text(
            json.dumps(calibration_document, indent=2) + "\n",
            encoding="utf-8",
        )
        job_id = _hash_file(staged_video)
        _launch_worker(
            job_id,
            "run",
            video_path=staged_video,
            calibration_path=staged_calibration,
            staging_dir=staging_dir,
            display_name=video_name or source_path.name,
        )
    except Exception:
        preserve_staging = False
        if job_id is not None and not (JOBS_ROOT / job_id / "manifest.json").is_file():
            try:
                progress = _read_json(JOBS_ROOT / job_id / _PROGRESS_NAME) or {}
            except (OSError, TypeError, ValueError):
                progress = {}
            preserve_staging = progress.get("staging_dir") == str(staging_dir)
        if staging_dir.exists() and not preserve_staging:
            shutil.rmtree(staging_dir)
        raise
    return job_id


def _resume_job(job_id: str) -> None:
    job_dir = JOBS_ROOT / job_id
    manifest_path = job_dir / "manifest.json"
    if manifest_path.is_file():
        _launch_worker(job_id, "resume")
        return

    progress = _read_json(job_dir / _PROGRESS_NAME) or {}
    staging_value = progress.get("staging_dir")
    if not isinstance(staging_value, str):
        raise FileNotFoundError(
            "This job has no manifest or recoverable staged inputs. "
            "Start processing again from the uploaded video."
        )
    staging_dir = Path(staging_value)
    video_path = staging_dir / "input.mp4"
    calibration_path = staging_dir / "calibration.json"
    if (
        not staging_dir.is_dir()
        or not video_path.is_file()
        or not calibration_path.is_file()
    ):
        raise FileNotFoundError(
            "The staged inputs needed to recover this job are missing. "
            "Start processing again from the uploaded video."
        )
    _launch_worker(
        job_id,
        "resume",
        video_path=video_path,
        calibration_path=calibration_path,
        staging_dir=staging_dir,
    )


def _elapsed_seconds(progress: dict[str, object]) -> float | None:
    started_at = progress.get("attempt_started_at")
    if not isinstance(started_at, str):
        return None
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    finished_at = progress.get("finished_at")
    if isinstance(finished_at, str):
        try:
            finished = datetime.fromisoformat(finished_at)
        except ValueError:
            finished = datetime.now(UTC)
    else:
        finished = datetime.now(UTC)
    if finished.tzinfo is None:
        finished = finished.replace(tzinfo=UTC)
    return max(0.0, (finished - started).total_seconds())


def _infer_pose_fps(data: pd.DataFrame) -> float:
    if not {"frame_index", "time_sec"}.issubset(data.columns):
        return 30.0

    frame_indices = pd.to_numeric(data["frame_index"], errors="coerce")
    timestamps = pd.to_numeric(data["time_sec"], errors="coerce")
    valid = np.isfinite(frame_indices) & np.isfinite(timestamps)
    if not valid.any():
        return 30.0

    samples = pd.DataFrame(
        {
            "frame_index": frame_indices[valid],
            "time_sec": timestamps[valid],
        }
    )
    samples = (
        samples.groupby("frame_index", as_index=False)["time_sec"]
        .median()
        .sort_values("frame_index", kind="stable")
    )
    frame_differences = samples["frame_index"].diff().to_numpy(dtype=np.float64)
    time_differences = samples["time_sec"].diff().to_numpy(dtype=np.float64)
    valid_differences = (
        np.isfinite(frame_differences)
        & np.isfinite(time_differences)
        & (frame_differences > 0)
        & (time_differences > 0)
    )
    if not valid_differences.any():
        return 30.0

    estimates = (
        frame_differences[valid_differences] / time_differences[valid_differences]
    )
    estimates = estimates[
        np.isfinite(estimates) & (estimates >= 1) & (estimates <= 240)
    ]
    if not estimates.size:
        return 30.0
    return float(np.median(estimates))


def _pose_output_path(
    job_dir: Path,
    manifest: dict[str, object],
) -> tuple[Path | None, str | None]:
    stages = manifest.get("stages")
    pose_stage = stages.get("pose") if isinstance(stages, dict) else None
    if not isinstance(pose_stage, dict) or pose_stage.get("status") != "completed":
        return None, None

    output = pose_stage.get("output")
    if not isinstance(output, str) or not output:
        return None, "Could not generate player heatmap: pose output path is missing."
    try:
        job_directory = job_dir.resolve()
        pose_path = (job_dir / output).resolve()
        pose_path.relative_to(job_directory)
    except (OSError, ValueError):
        return None, "Could not generate player heatmap: pose output path is invalid."
    if not pose_path.is_file():
        return (
            None,
            f"Could not generate player heatmap: pose CSV is missing ({output}).",
        )
    return pose_path, None


def _render_pose_heatmap(
    job_dir: Path,
    manifest: dict[str, object],
    data: pd.DataFrame | None,
    read_error: Exception | None = None,
) -> None:
    pose_path, path_error = _pose_output_path(job_dir, manifest)
    if path_error is not None:
        st.error(path_error)
        return
    if pose_path is None:
        return
    if isinstance(read_error, pd.errors.EmptyDataError):
        st.error("Could not generate player heatmap: pose CSV is empty.")
        return
    if read_error is not None:
        st.error(f"Could not read pose CSV for player heatmap: {read_error}")
        return
    if data is None:
        st.error("Could not read pose CSV for player heatmap: CSV data is unavailable.")
        return
    if data.empty:
        st.error("Could not generate player heatmap: pose CSV contains no detections.")
        return

    required_columns = {"frame_index", "side", "court_x_ft", "court_y_ft"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        st.error(
            "Could not generate player heatmap: pose CSV is missing required "
            "columns: " + ", ".join(sorted(missing_columns))
        )
        return

    configuration = manifest.get("configuration")
    parameters = (
        configuration.get("parameters") if isinstance(configuration, dict) else None
    )
    pose_parameters = parameters.get("pose") if isinstance(parameters, dict) else None
    frame_step = (
        pose_parameters.get("step") if isinstance(pose_parameters, dict) else None
    )
    if (
        isinstance(frame_step, bool)
        or not isinstance(frame_step, int)
        or frame_step < 1
    ):
        st.error(
            "Could not generate player heatmap: pose sampling step is missing or invalid."
        )
        return

    frame_indices = pd.to_numeric(data["frame_index"], errors="coerce")
    court_x = pd.to_numeric(data["court_x_ft"], errors="coerce")
    court_y = pd.to_numeric(data["court_y_ft"], errors="coerce")
    valid_frames = (
        np.isfinite(frame_indices)
        & (frame_indices >= 0)
        & (frame_indices == np.floor(frame_indices))
    )
    valid_sides = data["side"].isin(("near", "far"))
    valid_rows = valid_frames & valid_sides
    usable_coordinates = valid_rows & np.isfinite(court_x) & np.isfinite(court_y)
    if not usable_coordinates.any():
        st.error(
            "Could not generate player heatmap: pose CSV has no usable court "
            "coordinates."
        )
        return

    positions = data.loc[valid_rows].copy()
    positions["frame_index"] = frame_indices.loc[valid_rows].astype(int)
    positions["court_x_ft"] = court_x.loc[valid_rows]
    positions["court_y_ft"] = court_y.loc[valid_rows]
    fps = _infer_pose_fps(data)

    try:
        cleaned_positions = clean_positions(
            positions,
            frame_step=frame_step,
            fps=fps,
        )
        heatmap_data = build_heatmap(cleaned_positions)
        heatmap_image = render_heatmap(
            heatmap_data,
            margin_x_ft=HEATMAP_MARGIN_X_FT,
            margin_y_ft=HEATMAP_MARGIN_Y_FT,
        )
    except (TypeError, ValueError) as error:
        st.error(f"Could not generate player heatmap: {error}")
        return

    st.subheader("Player heatmap")
    st.image(heatmap_image, use_container_width=True)


def _load_job_homography(
    job_dir: Path,
    manifest: dict[str, object],
) -> tuple[np.ndarray, str]:
    inputs = manifest.get("inputs")
    calibration_name = (
        inputs.get("calibration_file") if isinstance(inputs, dict) else None
    )
    expected_sha256 = (
        inputs.get("calibration_sha256") if isinstance(inputs, dict) else None
    )
    if (
        not isinstance(calibration_name, str)
        or not calibration_name
        or Path(calibration_name).name != calibration_name
        or calibration_name in (".", "..")
    ):
        raise ValueError("Job manifest has no valid saved calibration filename.")
    if not isinstance(expected_sha256, str) or not expected_sha256:
        raise ValueError("Job manifest has no saved calibration SHA-256.")

    calibration_path = job_dir / calibration_name
    if calibration_path.is_symlink():
        raise ValueError("Saved calibration must be a regular job file.")
    try:
        calibration_path = calibration_path.resolve()
        calibration_path.relative_to(job_dir.resolve())
    except (OSError, ValueError) as error:
        raise ValueError(
            "Saved calibration path is outside the job directory."
        ) from error

    try:
        contents = calibration_path.read_bytes()
        actual_sha256 = hashlib.sha256(contents).hexdigest()
        calibration_data = json.loads(contents.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read saved job calibration: {error}") from error
    if actual_sha256 != expected_sha256:
        raise ValueError("Saved job calibration SHA-256 does not match the manifest.")
    try:
        homography = calibration_from_dict(calibration_data)["H"]
    except (TypeError, ValueError) as error:
        raise ValueError(f"Saved job calibration is invalid: {error}") from error
    return homography, actual_sha256


def _render_pipeline_bounce_map(
    job_id: str,
    job_dir: Path,
    manifest: dict[str, object],
    ball_data: pd.DataFrame | None,
    ball_read_error: Exception | None,
) -> tuple[pd.DataFrame, pd.DataFrame, str] | None:
    st.subheader("Bounce map")
    if ball_read_error is not None:
        st.error(f"Could not read ball detections for bounce map: {ball_read_error}")
        return None
    if ball_data is None:
        st.error("Could not generate bounce map: ball detections are unavailable.")
        return None

    stages = manifest.get("stages")
    ball_stage = stages.get("ball") if isinstance(stages, dict) else None
    ball_sha256 = (
        ball_stage.get("output_sha256") if isinstance(ball_stage, dict) else None
    )
    if not isinstance(ball_sha256, str) or not ball_sha256:
        st.error("Could not generate bounce map: ball output SHA-256 is missing.")
        return None

    try:
        homography, calibration_sha256 = _load_job_homography(job_dir, manifest)
    except (OSError, TypeError, ValueError) as error:
        st.error(f"Could not load calibration for bounce map: {error}")
        return None

    court_type = "singles"
    band_ft = 1.0
    cache_signature = (
        job_id,
        ball_sha256,
        calibration_sha256,
        court_type,
        band_ft,
    )
    cache = st.session_state.get(_PIPELINE_BOUNCE_CACHE_KEY)
    if (
        isinstance(cache, dict)
        and cache.get("signature") == cache_signature
        and isinstance(cache.get("bounces"), pd.DataFrame)
        and isinstance(cache.get("ball_track"), pd.DataFrame)
    ):
        bounces = cache["bounces"]
        ball_track = cache["ball_track"]
    else:
        try:
            ball_track, candidates = _prepare_bounce_data(ball_data)
            bounces = bounces_to_court(
                candidates,
                homography,
                court_type=court_type,
                band_ft=band_ft,
            )
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not generate bounce map: {error}")
            return None
        st.session_state[_PIPELINE_BOUNCE_CACHE_KEY] = {
            "signature": cache_signature,
            "ball_track": ball_track,
            "bounces": bounces,
        }

    try:
        _render_bounce_results(
            bounces,
            key_prefix=f"pipeline_{job_id}_",
        )
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Could not render bounce map: {error}")
    return ball_track, bounces, calibration_sha256


def _pipeline_overlay_signature(
    job_id: str,
    manifest: dict[str, object],
    calibration_sha256: str,
) -> tuple[str, dict[str, str], dict[str, object]]:
    inputs = manifest.get("inputs")
    stages = manifest.get("stages")
    if not isinstance(inputs, dict) or not isinstance(stages, dict):
        raise TypeError("Pipeline manifest inputs and stages must be objects.")

    components = {
        "video_sha256": inputs.get("video_sha256"),
        "calibration_sha256": calibration_sha256,
    }
    for stage_name in ("ball", "pose", "strokes"):
        stage = stages.get(stage_name)
        if not isinstance(stage, dict) or stage.get("status") != "completed":
            raise ValueError(f"The {stage_name} pipeline stage is not completed.")
        components[f"{stage_name}_sha256"] = stage.get("output_sha256")
    if components["video_sha256"] != job_id or any(
        not isinstance(value, str) or not value for value in components.values()
    ):
        raise ValueError("Pipeline manifest is missing a valid input or output hash.")

    signature_data: dict[str, object] = {
        "task_version": _OVERLAY_TASK_VERSION,
        "job_id": job_id,
        "components": components,
        "mapping": {"court_type": "singles", "band_ft": 1.0},
        "rendering": _OVERLAY_RENDER_SETTINGS,
    }
    encoded = json.dumps(
        signature_data,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), components, signature_data


def _write_overlay_bundle(
    task_dir: Path,
    job_id: str,
    signature: str,
    components: dict[str, str],
    signature_payload: dict[str, object],
    ball_track: pd.DataFrame,
    bounces: pd.DataFrame,
    pose: pd.DataFrame,
    strokes: list[dict[str, object]],
) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = task_dir / "bundle.json"
    if bundle_path.is_file():
        try:
            bundle = _read_json(bundle_path)
        except (OSError, TypeError, ValueError):
            bundle = None
        bundle_hashes = bundle.get("file_sha256") if bundle is not None else None
        bundle_valid = isinstance(bundle_hashes, dict) and all(
            (task_dir / filename).is_file()
            and bundle_hashes.get(key) == _hash_file(task_dir / filename)
            for key, filename in (
                ("ball_track", "ball-track.csv"),
                ("bounces", "bounces.csv"),
                ("pose", "pose.csv"),
                ("strokes", "strokes.json"),
            )
        )
        if (
            bundle is not None
            and bundle.get("signature") == signature
            and bundle.get("job_id") == job_id
            and bundle.get("components") == components
            and bundle.get("signature_payload") == signature_payload
            and bundle_valid
        ):
            return

    frames = {
        "ball_track": ball_track,
        "bounces": bounces,
        "pose": pose,
    }
    file_hashes = {}
    for key, data in frames.items():
        path = task_dir / f"{key.replace('_', '-')}.csv"
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=task_dir,
                prefix=".overlay-input-",
                suffix=".tmp",
                delete=False,
            ) as output_file:
                temporary_path = Path(output_file.name)
                data.to_csv(output_file, index=False)
                output_file.flush()
                os.fsync(output_file.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        file_hashes[key] = _hash_file(path)

    strokes_path = task_dir / "strokes.json"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=task_dir,
            prefix=".overlay-input-",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(strokes, output_file)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, strokes_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    file_hashes["strokes"] = _hash_file(strokes_path)

    _write_json_atomic(
        bundle_path,
        {
            "job_id": job_id,
            "signature": signature,
            "components": components,
            "signature_payload": signature_payload,
            "file_sha256": file_hashes,
        },
    )


def _overlay_task_dir(job_dir: Path, signature: str) -> Path:
    return job_dir / _OVERLAY_TASKS_DIR / signature[:32]


def _overlay_worker_state(
    job_id: str,
    signature: str,
    task_dir: Path,
    progress: dict[str, object],
) -> _ProcessState:
    with _ACTIVE_OVERLAY_WORKERS_LOCK:
        process = _ACTIVE_OVERLAY_WORKERS.get((job_id, signature))
    if process is not None:
        return _ProcessState.ALIVE if process.poll() is None else _ProcessState.DEAD

    worker_pid = progress.get("worker_pid")
    creation_time = progress.get("worker_creation_time")
    if os.name == "nt" and type(creation_time) is not int:
        try:
            heartbeat = _read_json(task_dir / "heartbeat.json")
        except (OSError, TypeError, ValueError):
            heartbeat = None
        if heartbeat is not None and heartbeat.get("worker_pid") == worker_pid:
            creation_time = heartbeat.get("worker_creation_time")
    return _pid_state(worker_pid, creation_time)


def _overlay_worker_is_alive(
    job_id: str,
    signature: str,
    task_dir: Path,
    progress: dict[str, object],
) -> bool:
    return (
        _overlay_worker_state(job_id, signature, task_dir, progress)
        is not _ProcessState.DEAD
    )


def _overlay_worker_is_stale(task_dir: Path, progress: dict[str, object]) -> bool:
    try:
        heartbeat = _read_json(task_dir / "heartbeat.json")
    except (OSError, TypeError, ValueError):
        heartbeat = None
    timestamp = (
        heartbeat.get("updated_at")
        if heartbeat is not None
        and heartbeat.get("worker_pid") == progress.get("worker_pid")
        else progress.get("updated_at")
    )
    if not isinstance(timestamp, str):
        return False
    try:
        updated_at = datetime.fromisoformat(timestamp)
    except ValueError:
        return False
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    return (datetime.now(UTC) - updated_at).total_seconds() > _HEARTBEAT_STALE_SECONDS


def _overlay_launch_state(task_dir: Path) -> _ProcessState:
    launch_lock = task_dir / "launch.lock"
    if not launch_lock.is_file():
        return _ProcessState.DEAD
    try:
        owner = _read_json(launch_lock)
    except (OSError, TypeError, ValueError):
        if time.time() - launch_lock.stat().st_mtime < _OVERLAY_LAUNCH_STALE_SECONDS:
            return _ProcessState.ALIVE
        return _ProcessState.UNKNOWN
    worker_pid = owner.get("worker_pid")
    if worker_pid == os.getpid():
        return _ProcessState.ALIVE
    return _pid_state(worker_pid, owner.get("worker_creation_time"))


def _overlay_worker_lock_state(
    task_dir: Path,
    progress: dict[str, object],
) -> _ProcessState:
    worker_lock = task_dir / "worker.lock"
    if not worker_lock.is_file():
        return _ProcessState.DEAD
    try:
        lock_owner = _read_json(worker_lock)
    except (OSError, TypeError, ValueError):
        lock_owner = None
    if lock_owner is not None:
        return _pid_state(
            lock_owner.get("worker_pid"),
            lock_owner.get("worker_creation_time"),
        )

    identities: list[tuple[int, object]] = []
    for data in (progress,):
        worker_pid = data.get("worker_pid")
        if type(worker_pid) is int and worker_pid > 0:
            identity = (worker_pid, data.get("worker_creation_time"))
            if identity not in identities:
                identities.append(identity)
    try:
        heartbeat = _read_json(task_dir / "heartbeat.json")
    except (OSError, TypeError, ValueError):
        heartbeat = None
    if heartbeat is not None:
        worker_pid = heartbeat.get("worker_pid")
        if type(worker_pid) is int and worker_pid > 0:
            identity = (worker_pid, heartbeat.get("worker_creation_time"))
            if identity not in identities:
                identities.append(identity)
    if not identities:
        return _ProcessState.UNKNOWN

    states = {
        _pid_state(worker_pid, creation_time)
        for worker_pid, creation_time in identities
    }
    if _ProcessState.ALIVE in states:
        return _ProcessState.ALIVE
    if _ProcessState.UNKNOWN in states:
        return _ProcessState.UNKNOWN
    return _ProcessState.DEAD


def _recover_stale_overlay_worker_lock(
    task_dir: Path,
    progress: dict[str, object],
) -> _ProcessState:
    worker_lock = task_dir / "worker.lock"
    state = _overlay_worker_lock_state(task_dir, progress)
    if state is _ProcessState.DEAD and worker_lock.is_file():
        worker_lock.unlink()
    return state


def _load_overlay_task(
    job_id: str,
    signature: str,
    task_dir: Path,
) -> dict[str, object] | None:
    progress_path = task_dir / "progress.json"
    try:
        progress = _read_json(progress_path)
    except (OSError, TypeError, ValueError):
        return None
    if progress is None or progress.get("signature") != signature:
        return None
    status = progress.get("status")
    if status == "starting":
        launch_state = _overlay_launch_state(task_dir)
        if launch_state is _ProcessState.ALIVE:
            return progress
        if launch_state is _ProcessState.UNKNOWN:
            progress.update(
                status="stalled",
                message=(
                    "The launcher may still be active, but its process identity "
                    "cannot be verified. Retry is disabled."
                ),
                recovery_state=_ProcessState.UNKNOWN.value,
            )
            _write_json_atomic(progress_path, progress)
            return progress
        updated_at = progress.get("updated_at")
        try:
            started = datetime.fromisoformat(updated_at)
        except (TypeError, ValueError):
            started = None
        if started is None:
            is_stale = True
        else:
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            is_stale = (
                datetime.now(UTC) - started
            ).total_seconds() > _OVERLAY_LAUNCH_STALE_SECONDS
        if not is_stale:
            return progress
        progress.update(
            status="failed",
            phase="failed",
            message="Overlay worker did not start.",
            error={
                "type": "WorkerStartInterrupted",
                "message": "Retry the overlay render to start a new worker.",
            },
            updated_at=_utc_now(),
        )
        _write_json_atomic(progress_path, progress)
        return progress
    if status not in ("running", "stalled"):
        return progress

    if (
        type(progress.get("worker_pid")) is not int
        and _overlay_launch_state(task_dir) is _ProcessState.ALIVE
    ):
        progress["status"] = "starting"
        return progress
    worker_state = _overlay_worker_state(job_id, signature, task_dir, progress)
    if worker_state is _ProcessState.DEAD:
        lock_state = _overlay_worker_lock_state(task_dir, progress)
        if lock_state is not _ProcessState.DEAD:
            progress.update(
                status="stalled",
                message=(
                    "The worker lock is present, but its owner is alive or "
                    "cannot be verified. Retry is disabled."
                ),
                recovery_state=lock_state.value,
            )
            _write_json_atomic(progress_path, progress)
            return progress
        progress.update(
            status="failed",
            phase="failed",
            message="Overlay worker exited before reporting completion.",
            error={
                "type": "WorkerInterrupted",
                "message": "Retry the overlay render to start a new worker.",
            },
            updated_at=_utc_now(),
        )
        _write_json_atomic(progress_path, progress)
    elif worker_state is _ProcessState.UNKNOWN:
        progress.update(
            status="stalled",
            message=(
                "The worker may still be running, but its process identity "
                "cannot be verified. Retry is disabled."
            ),
            recovery_state=_ProcessState.UNKNOWN.value,
        )
        _write_json_atomic(progress_path, progress)
    elif _overlay_worker_is_stale(task_dir, progress):
        progress.update(
            status="stalled",
            message="Overlay worker is alive but has not reported progress recently.",
        )
        _write_json_atomic(progress_path, progress)
    elif progress.get("status") == "stalled":
        progress.update(
            status="running",
            message="Overlay worker is reporting progress again.",
        )
        _write_json_atomic(progress_path, progress)
    return progress


def _launch_overlay_worker(
    job_id: str,
    signature: str,
    task_dir: Path,
    *,
    prepare_bundle: Callable[[], None] | None = None,
) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    launch_lock = task_dir / "launch.lock"
    try:
        descriptor = os.open(launch_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        try:
            owner = _read_json(launch_lock)
        except (OSError, TypeError, ValueError):
            owner = None
        lock_is_live = owner is not None and (
            owner.get("worker_pid") == os.getpid()
            or _pid_is_alive(
                owner.get("worker_pid"),
                owner.get("worker_creation_time"),
            )
        )
        lock_is_unverifiable = owner is None
        if lock_is_live or lock_is_unverifiable:
            raise JobAlreadyRunningError(
                "An overlay launcher is active or its lock owner cannot be verified."
            ) from error
        launch_lock.unlink(missing_ok=True)
        descriptor = os.open(launch_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)

    try:
        try:
            launcher_creation_time = (
                _windows_process_creation_time(os.getpid()) if os.name == "nt" else None
            )
        except OSError:
            launcher_creation_time = None
        lock_data = {
            "worker_pid": os.getpid(),
            "worker_creation_time": launcher_creation_time,
        }
        os.write(descriptor, json.dumps(lock_data).encode("utf-8"))
        with _ACTIVE_OVERLAY_WORKERS_LOCK:
            active = _ACTIVE_OVERLAY_WORKERS.get((job_id, signature))
            if active is not None and active.poll() is None:
                raise JobAlreadyRunningError("Overlay render is already running.")

            progress_path = task_dir / "progress.json"
            progress = _read_json(progress_path) or {}
            if type(progress.get("worker_pid")) is int:
                worker_pid = progress.get("worker_pid")
                creation_time = progress.get("worker_creation_time")
                if os.name == "nt" and type(creation_time) is not int:
                    try:
                        heartbeat = _read_json(task_dir / "heartbeat.json")
                    except (OSError, TypeError, ValueError):
                        heartbeat = None
                    if (
                        heartbeat is not None
                        and heartbeat.get("worker_pid") == worker_pid
                    ):
                        creation_time = heartbeat.get("worker_creation_time")
                worker_state = _pid_state(worker_pid, creation_time)
                if worker_state is not _ProcessState.DEAD:
                    if worker_state is _ProcessState.UNKNOWN:
                        progress.update(
                            status="stalled",
                            phase="starting",
                            message=(
                                "The previous worker may still be running, but "
                                "its identity cannot be verified. Retry is disabled."
                            ),
                            recovery_state=worker_state.value,
                            updated_at=_utc_now(),
                        )
                        _write_json_atomic(progress_path, progress)
                    raise JobAlreadyRunningError(
                        "The previous overlay worker is active or cannot be verified."
                    )
            lock_state = _recover_stale_overlay_worker_lock(task_dir, progress)
            if lock_state is not _ProcessState.DEAD:
                message = (
                    "The existing worker is still active; retry is disabled."
                    if lock_state is _ProcessState.ALIVE
                    else (
                        "The existing worker lock cannot be verified safely. "
                        "Retry is disabled until its owner is confirmed dead."
                    )
                )
                progress.update(
                    status="stalled",
                    phase="starting",
                    message=message,
                    recovery_state=lock_state.value,
                    updated_at=_utc_now(),
                )
                _write_json_atomic(progress_path, progress)
                raise JobAlreadyRunningError(
                    "An overlay worker is active or its lock owner cannot be verified."
                )
            if prepare_bundle is not None:
                prepare_bundle()
            progress.update(
                job_id=job_id,
                signature=signature,
                status="running",
                phase="starting",
                done=0,
                total=0,
                message="Starting overlay worker.",
                worker_pid=None,
                worker_creation_time=None,
                updated_at=_utc_now(),
                error=None,
            )
            _write_json_atomic(progress_path, progress)
            log_file = (task_dir / "worker.log").open("ab")
            command = [
                sys.executable,
                str(OVERLAY_WORKER_PATH),
                "--job-id",
                job_id,
                "--signature",
                signature,
                "--jobs-root",
                str(JOBS_ROOT),
            ]
            try:
                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    creationflags=(
                        subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                    ),
                )
            except OSError:
                log_file.close()
                raise
            log_file.close()
            _ACTIVE_OVERLAY_WORKERS[(job_id, signature)] = process
            progress = _read_json(progress_path) or progress
            progress.update(
                worker_pid=process.pid,
                worker_creation_time=(
                    _windows_process_creation_time(process.pid)
                    if os.name == "nt"
                    else None
                ),
                updated_at=_utc_now(),
            )
            _write_json_atomic(progress_path, progress)
    except OSError as error:
        progress_path = task_dir / "progress.json"
        progress = _read_json(progress_path) or {}
        progress.update(
            status="failed",
            phase="failed",
            message=f"Could not start overlay worker: {error}",
            error={"type": type(error).__name__, "message": str(error)},
            updated_at=_utc_now(),
        )
        _write_json_atomic(progress_path, progress)
        raise
    finally:
        os.close(descriptor)
        launch_lock.unlink(missing_ok=True)


def _render_pipeline_overlay(
    job_id: str,
    job_dir: Path,
    manifest: dict[str, object],
    ball_track: pd.DataFrame | None,
    bounces: pd.DataFrame | None,
    pose: pd.DataFrame | None,
    strokes: list[dict[str, object]] | None,
    calibration_sha256: str | None,
    *,
    ball_read_error: Exception | None,
    pose_read_error: Exception | None,
    strokes_read_error: Exception | None,
) -> None:
    st.subheader("Annotated overlay")
    if ball_read_error is not None or ball_track is None:
        detail = f": {ball_read_error}" if ball_read_error else ""
        st.error(f"Could not prepare the ball track for overlay{detail}")
        return
    if pose_read_error is not None or pose is None:
        detail = f": {pose_read_error}" if pose_read_error else ""
        st.error(f"Could not prepare pose detections for overlay{detail}")
        return
    if strokes_read_error is not None or strokes is None:
        detail = f": {strokes_read_error}" if strokes_read_error else ""
        st.error(f"Could not prepare stroke events for overlay{detail}")
        return
    if bounces is None or calibration_sha256 is None:
        st.error("Could not prepare mapped bounce results for overlay.")
        return

    try:
        signature, components, signature_payload = _pipeline_overlay_signature(
            job_id,
            manifest,
            calibration_sha256,
        )
    except ValueError as error:
        st.error(f"Could not identify overlay inputs: {error}")
        return

    task_dir = _overlay_task_dir(job_dir, signature)
    output_path = job_dir / f"annotated-overlay-{signature}.mp4"
    progress = _load_overlay_task(job_id, signature, task_dir)

    def prepare_bundle() -> None:
        _write_overlay_bundle(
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

    if progress is None:
        try:
            _launch_overlay_worker(
                job_id,
                signature,
                task_dir,
                prepare_bundle=prepare_bundle,
            )
        except (OSError, TypeError, ValueError, JobAlreadyRunningError) as error:
            st.error(f"Could not start overlay rendering: {error}")
            return
        progress = _load_overlay_task(job_id, signature, task_dir)

    status = progress.get("status") if progress is not None else "unknown"
    if status == "completed":
        expected_size = progress.get("output_size")
        expected_mtime = progress.get("output_mtime_ns")
        output_stat = output_path.stat() if output_path.is_file() else None
        if (
            output_stat is None
            or output_stat.st_size <= 0
            or output_stat.st_size != expected_size
            or output_stat.st_mtime_ns != expected_mtime
        ):
            progress.update(
                status="failed",
                phase="failed",
                message="The completed overlay output is missing or incomplete.",
                error={
                    "type": "IncompleteOverlay",
                    "message": "Retry the overlay render to regenerate the output.",
                },
                updated_at=_utc_now(),
            )
            _write_json_atomic(task_dir / "progress.json", progress)
            status = "failed"
    if status in ("running", "stalled", "starting"):
        phase = progress.get("phase", "starting")
        done = progress.get("done")
        total = progress.get("total")
        st.info(str(progress.get("message", "Overlay rendering is in progress.")))
        if type(done) is int and type(total) is int and total > 0:
            if phase == "rendering":
                st.progress(min(0.9, max(0.0, 0.9 * done / total)))
                st.caption(f"Rendering: {done:,} / {total:,} frames")
            elif phase == "encoding":
                st.progress(0.9)
                st.caption("Encoding the complete video.")
            elif phase == "complete":
                st.progress(1.0)
        if status == "stalled":
            st.warning(str(progress.get("message", "Retry is disabled.")))
        return

    if status == "failed":
        error = progress.get("error")
        if isinstance(error, dict):
            st.error(
                f"Overlay rendering failed: {error.get('message', 'Unknown error.')}"
            )
        worker_alive = _overlay_worker_is_alive(
            job_id,
            signature,
            task_dir,
            progress,
        )
        if worker_alive:
            st.info(
                "The previous worker is alive or its identity cannot be verified; "
                "retry is disabled."
            )
        if st.button(
            "Retry overlay rendering",
            key=f"pipeline_overlay_retry_{job_id}",
            disabled=worker_alive,
        ):
            try:
                _launch_overlay_worker(
                    job_id,
                    signature,
                    task_dir,
                    prepare_bundle=prepare_bundle,
                )
            except (OSError, TypeError, ValueError, JobAlreadyRunningError) as error:
                st.error(f"Could not retry overlay rendering: {error}")
        return

    if (
        status != "completed"
        or progress.get("signature") != signature
        or not output_path.is_file()
        or output_path.stat().st_size <= 0
    ):
        st.error("Overlay task did not produce a completed video.")
        return

    warning = progress.get("warning")
    if isinstance(warning, str) and warning:
        st.warning(warning)
    st.video(str(output_path))
    st.download_button(
        "Download annotated video",
        data=lambda: output_path.read_bytes(),
        file_name=output_path.name,
        mime="video/mp4",
        key=f"pipeline_overlay_download_{job_id}",
    )


def _render_results(job_id: str, manifest: dict[str, object] | None) -> None:
    job_dir = JOBS_ROOT / job_id
    stages = manifest.get("stages") if manifest is not None else None
    if not isinstance(stages, dict):
        return

    outputs = (
        ("ball", "ball_detections.csv", "Ball detections"),
        ("pose", "pose_detections.csv", "Pose detections"),
        ("strokes", "strokes.json", "Stroke events"),
    )
    ball_data = None
    ball_read_error = None
    pose_data = None
    pose_read_error = None
    stroke_events = None
    strokes_read_error = None
    for stage_name, filename, label in outputs:
        stage = stages.get(stage_name)
        path = job_dir / filename
        if not isinstance(stage, dict) or stage.get("status") != "completed":
            continue
        if stage_name == "pose":
            recorded_pose_path, _ = _pose_output_path(job_dir, manifest)
            if recorded_pose_path is not None:
                path = recorded_pose_path
        if not path.is_file():
            st.error(f"{label} output is missing: {filename}")
            continue
        st.subheader(label)
        try:
            content = path.read_bytes()
        except OSError as error:
            st.error(f"Could not read {label.lower()} output: {error}")
            if stage_name == "ball":
                ball_read_error = error
            elif stage_name == "pose":
                pose_read_error = error
            else:
                strokes_read_error = error
            continue
        st.download_button(
            f"Download {filename}",
            data=content,
            file_name=filename,
            mime="application/json" if filename.endswith(".json") else "text/csv",
            key=f"pipeline_download_{job_id}_{stage_name}",
        )
        if filename.endswith(".csv"):
            try:
                data = pd.read_csv(io.BytesIO(content))
            except (
                OSError,
                UnicodeDecodeError,
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                ValueError,
            ) as error:
                st.error(f"Could not read {label.lower()}: {error}")
                if stage_name == "ball":
                    ball_read_error = error
                elif stage_name == "pose":
                    pose_read_error = error
            else:
                st.dataframe(data, use_container_width=True)
                if stage_name == "ball":
                    ball_data = data
                elif stage_name == "pose":
                    pose_data = data
        else:
            try:
                events = json.loads(content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                st.error(f"Could not read {label.lower()}: {error}")
                strokes_read_error = error
            else:
                if isinstance(events, list):
                    stroke_events = events
                else:
                    strokes_read_error = ValueError(
                        "Stroke events must be a JSON list."
                    )
                if events:
                    st.dataframe(pd.DataFrame(events), use_container_width=True)
                else:
                    st.info("No stroke events were detected.")

    pose_stage = stages.get("pose")
    if isinstance(pose_stage, dict) and pose_stage.get("status") == "completed":
        _render_pose_heatmap(job_dir, manifest, pose_data, pose_read_error)
    ball_stage = stages.get("ball")
    if isinstance(ball_stage, dict) and ball_stage.get("status") == "completed":
        bounce_data = _render_pipeline_bounce_map(
            job_id,
            job_dir,
            manifest,
            ball_data,
            ball_read_error,
        )
    else:
        bounce_data = None

    if all(
        isinstance(stages.get(name), dict) and stages[name].get("status") == "completed"
        for name in ("ball", "pose", "strokes")
    ):
        cleaned_track = None
        mapped_bounces = None
        calibration_sha256 = None
        if bounce_data is not None:
            cleaned_track, mapped_bounces, calibration_sha256 = bounce_data
        _render_pipeline_overlay(
            job_id,
            job_dir,
            manifest,
            cleaned_track,
            mapped_bounces,
            pose_data,
            stroke_events,
            calibration_sha256,
            ball_read_error=ball_read_error,
            pose_read_error=pose_read_error,
            strokes_read_error=strokes_read_error,
        )


def _render_worker_log(job_id: str) -> None:
    log_path = JOBS_ROOT / job_id / _LOG_NAME
    if not log_path.is_file():
        return
    try:
        log_contents = log_path.read_bytes().decode("utf-8", errors="replace")
    except OSError as error:
        st.error(f"Could not read worker log: {error}")
        return
    if log_contents.strip():
        with st.expander("Worker log"):
            st.code(log_contents[-8000:])


@st.fragment(run_every=2)
def _render_job_status(job_id: str) -> None:
    try:
        progress, manifest = _load_job_state(job_id)
    except (OSError, ValueError) as error:
        st.error(f"Could not read job status: {error}")
        return

    status = progress.get("status", "unknown")
    stage = progress.get("stage")
    if isinstance(stage, str) and stage != "starting":
        st.write(f"**Stage:** {stage}")
    st.write(f"**Status:** {status}")
    message = progress.get("message")
    if isinstance(message, str) and message:
        st.caption(message)

    done = progress.get("done")
    total = progress.get("total")
    if (
        status != "completed"
        and isinstance(stage, str)
        and type(done) is int
        and type(total) is int
        and total > 0
    ):
        st.progress(min(1.0, max(0.0, done / total)))
        st.caption(f"{done:,} / {total:,} frames in this stage")
    elif status == "completed":
        st.progress(1.0)

    elapsed = _elapsed_seconds(progress)
    if elapsed is not None:
        st.metric("Elapsed this attempt", f"{elapsed:.1f} sec")

    if status == "interrupted":
        st.warning(
            "This worker was interrupted. The pipeline will retry its incomplete stage."
        )
        if st.button("Resume", key=f"pipeline_resume_{job_id}"):
            try:
                _resume_job(job_id)
            except (OSError, ValueError, JobAlreadyRunningError) as error:
                st.error(f"Could not resume job: {error}")
    elif status == "stalled":
        st.warning(
            "The worker is still alive but has not reported progress for at least "
            "30 minutes. It was not terminated or restarted. Resume after it exits."
        )
    elif status == "failed":
        error = progress.get("error")
        if isinstance(error, dict):
            st.error(
                f"{error.get('type', 'ProcessingError')}: "
                f"{error.get('message', 'Processing failed.')}"
            )
        if st.button("Resume", key=f"pipeline_resume_{job_id}"):
            try:
                _resume_job(job_id)
            except (OSError, ValueError, JobAlreadyRunningError) as error:
                st.error(f"Could not resume job: {error}")
    elif status == "completed":
        _render_results(job_id, manifest)

    _render_worker_log(job_id)


def render_pipeline_ui(
    video_path: str | Path | None,
    homography,
    metadata,
    video_name: str | None = None,
) -> None:
    """Render the integrated pipeline action and saved-job status."""
    st.subheader("Process video")
    st.caption("Runs ball detection, pose extraction, and stroke extraction.")
    can_process = (
        video_path is not None and homography is not None and metadata is not None
    )
    if st.button("Process", key="pipeline_process", disabled=not can_process):
        try:
            job_id = _start_new_job(video_path, homography, metadata, video_name)
        except (OSError, ValueError, JobAlreadyRunningError) as error:
            st.error(f"Could not start processing: {error}")
        else:
            st.session_state["pipeline_job_selection"] = job_id

    jobs = _job_ids()
    if not jobs:
        st.info("No saved processing jobs yet.")
        return

    selected_job = st.selectbox(
        "Saved jobs",
        options=jobs,
        format_func=_job_label,
        key="pipeline_job_selection",
    )
    _render_job_status(selected_job)
