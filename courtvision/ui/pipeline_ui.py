"""Streamlit controls for starting and monitoring resumable pipeline jobs."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import UTC, datetime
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
    _detect_bounce_candidates,
    _render_bounce_results,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JOBS_ROOT = PROJECT_ROOT / "data" / "jobs"
WORKER_PATH = PROJECT_ROOT / "scripts" / "run_pipeline.py"
_PROGRESS_NAME = "progress.json"
_LOG_NAME = "worker.log"
_HEARTBEAT_NAME = "worker.heartbeat"
_HEARTBEAT_STALE_SECONDS = 30 * 60
_PIPELINE_BOUNCE_CACHE_KEY = "pipeline_bounce_map_cache"
_ACTIVE_WORKERS: dict[str, subprocess.Popen] = {}
_ACTIVE_WORKERS_LOCK = threading.Lock()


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
        if error_code in (5, 87):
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
            if error_code == 87:
                return None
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


def _pid_is_alive(
    process_id: object,
    creation_time: object = None,
) -> bool:
    if type(process_id) is not int or process_id <= 0:
        return False
    if os.name == "nt":
        if type(creation_time) is not int or creation_time <= 0:
            return False
        return _windows_process_creation_time(process_id) == creation_time

    try:
        os.kill(process_id, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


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
) -> None:
    st.subheader("Bounce map")
    if ball_read_error is not None:
        st.error(f"Could not read ball detections for bounce map: {ball_read_error}")
        return
    if ball_data is None:
        st.error("Could not generate bounce map: ball detections are unavailable.")
        return

    stages = manifest.get("stages")
    ball_stage = stages.get("ball") if isinstance(stages, dict) else None
    ball_sha256 = (
        ball_stage.get("output_sha256") if isinstance(ball_stage, dict) else None
    )
    if not isinstance(ball_sha256, str) or not ball_sha256:
        st.error("Could not generate bounce map: ball output SHA-256 is missing.")
        return

    try:
        homography, calibration_sha256 = _load_job_homography(job_dir, manifest)
    except (OSError, TypeError, ValueError) as error:
        st.error(f"Could not load calibration for bounce map: {error}")
        return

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
    ):
        bounces = cache["bounces"]
    else:
        try:
            candidates = _detect_bounce_candidates(ball_data)
            bounces = bounces_to_court(
                candidates,
                homography,
                court_type=court_type,
                band_ft=band_ft,
            )
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not generate bounce map: {error}")
            return
        st.session_state[_PIPELINE_BOUNCE_CACHE_KEY] = {
            "signature": cache_signature,
            "bounces": bounces,
        }

    try:
        _render_bounce_results(
            bounces,
            key_prefix=f"pipeline_{job_id}_",
        )
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Could not render bounce map: {error}")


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
                data = pd.read_csv(path)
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
            else:
                if events:
                    st.dataframe(pd.DataFrame(events), use_container_width=True)
                else:
                    st.info("No stroke events were detected.")

    pose_stage = stages.get("pose")
    if isinstance(pose_stage, dict) and pose_stage.get("status") == "completed":
        _render_pose_heatmap(job_dir, manifest, pose_data, pose_read_error)
    ball_stage = stages.get("ball")
    if isinstance(ball_stage, dict) and ball_stage.get("status") == "completed":
        _render_pipeline_bounce_map(
            job_id,
            job_dir,
            manifest,
            ball_data,
            ball_read_error,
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
