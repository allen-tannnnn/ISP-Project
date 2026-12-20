"""Run, resume, or render an overlay for a pipeline job in a separate process."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtvision import pipeline, pipeline_overlay

OVERLAY_WORKER_PATH = Path(__file__).resolve().with_name("run_pipeline_overlay.py")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _current_process_creation_time() -> int:
    import ctypes
    from ctypes import wintypes

    class FileTime(ctypes.Structure):
        _fields_ = (
            ("low", wintypes.DWORD),
            ("high", wintypes.DWORD),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
        ctypes.POINTER(FileTime),
    )
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    creation_time = FileTime()
    exit_time = FileTime()
    kernel_time = FileTime()
    user_time = FileTime()
    if not kernel32.GetProcessTimes(
        kernel32.GetCurrentProcess(),
        ctypes.byref(creation_time),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        error_code = ctypes.get_last_error()
        raise OSError(error_code, ctypes.FormatError(error_code))
    return (creation_time.high << 32) | creation_time.low


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        while True:
            chunk = input_file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_progress(path: Path, progress: dict[str, object]) -> None:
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
            json.dump(progress, output_file, indent=2, sort_keys=True)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _write_heartbeat(path: Path, creation_time: int | None) -> None:
    _write_progress(
        path,
        {
            "worker_pid": os.getpid(),
            "worker_creation_time": creation_time,
            "updated_at": _utc_now(),
        },
    )


def _current_stage(job_dir: Path) -> str | None:
    manifest_path = job_dir / pipeline.MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        return None
    running = [
        name
        for name, stage in stages.items()
        if isinstance(name, str)
        and isinstance(stage, dict)
        and stage.get("status") == "running"
    ]
    return running[0] if len(running) == 1 else None


def _read_progress(path: Path) -> dict[str, object]:
    try:
        progress = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        progress = {}
    if not isinstance(progress, dict):
        raise TypeError(f"{path.name} must contain a JSON object.")
    return progress


def _safe_staging_dir(path: Path | None, jobs_root: Path) -> Path | None:
    if path is None:
        return None
    pending_root = (jobs_root / ".pending").resolve()
    resolved_path = path.resolve()
    if resolved_path.parent != pending_root or not resolved_path.name.startswith(
        "job-"
    ):
        raise ValueError(
            "Staging directory must be a generated child of data/jobs/.pending."
        )
    return resolved_path


def _run_overlay_worker(
    job_id: str,
    jobs_root: Path,
    job_dir: Path,
    progress_path: Path,
    heartbeat_path: Path,
    progress: dict[str, object],
    worker_creation_time: int | None,
) -> None:
    progress.update(
        status="running",
        stage="overlay",
        analysis_status="completed",
        overlay_status="preparing",
        overlay_phase="preparing",
        message="Preparing annotated-video inputs.",
        updated_at=_utc_now(),
        error=None,
        failure_stage=None,
    )
    _write_progress(progress_path, progress)

    _write_heartbeat(heartbeat_path, worker_creation_time)
    signature, task_dir = pipeline_overlay.prepare_overlay_task(job_id, jobs_root)
    _write_heartbeat(heartbeat_path, worker_creation_time)
    task_progress_path = task_dir / "progress.json"
    command = [
        sys.executable,
        str(OVERLAY_WORKER_PATH),
        "--job-id",
        job_id,
        "--signature",
        signature,
        "--jobs-root",
        str(jobs_root),
    ]

    with (job_dir / "worker.log").open("ab") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=(
                subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            ),
        )

    progress.update(
        overlay_status="starting",
        overlay_signature=signature,
        overlay_worker_pid=process.pid,
        message="Starting annotated-video rendering.",
        updated_at=_utc_now(),
    )
    _write_progress(progress_path, progress)

    while True:
        task_progress = _read_progress(task_progress_path)
        task_status = task_progress.get("status")
        if task_status in ("starting", "running", "stalled", "completed", "failed"):
            progress["overlay_status"] = task_status
        else:
            progress["overlay_status"] = "starting"
        progress.update(
            status="running",
            stage="overlay",
            analysis_status="completed",
            overlay_phase=task_progress.get("phase", "starting"),
            overlay_done=task_progress.get("done", 0),
            overlay_total=task_progress.get("total", 0),
            done=task_progress.get("done", 0),
            total=task_progress.get("total", 0),
            message=task_progress.get(
                "message",
                "Annotated-video rendering is starting.",
            ),
            updated_at=_utc_now(),
        )
        _write_heartbeat(heartbeat_path, worker_creation_time)
        _write_progress(progress_path, progress)

        return_code = process.poll()
        if return_code is not None:
            break
        time.sleep(0.5)

    task_progress = _read_progress(task_progress_path)
    if return_code != 0 or task_progress.get("status") != "completed":
        error = task_progress.get("error")
        if isinstance(error, dict):
            message = error.get("message", "Overlay worker did not complete.")
        elif return_code == 2:
            message = "Another overlay worker already owns this task."
        else:
            message = "Overlay worker did not produce a completed result."
        raise RuntimeError(str(message))

    progress.update(
        status="running",
        stage="overlay",
        analysis_status="completed",
        overlay_status="completed",
        overlay_phase="complete",
        overlay_done=1,
        overlay_total=1,
        message="Annotated-video rendering completed.",
        updated_at=_utc_now(),
        error=None,
    )
    _write_progress(progress_path, progress)


def run_job(
    mode: str,
    job_id: str,
    jobs_root: Path,
    video_path: Path | None = None,
    calibration_path: Path | None = None,
    staging_dir: Path | None = None,
) -> int:
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    progress_path = job_dir / "progress.json"
    heartbeat_path = job_dir / "worker.heartbeat"
    progress = _read_progress(progress_path)
    if not progress:
        progress = {
            "job_id": job_id,
            "status": "running",
            "worker_pid": os.getpid(),
            "stage": "starting",
            "done": 0,
            "total": 0,
            "message": "Worker started.",
            "attempt_started_at": _utc_now(),
            "updated_at": _utc_now(),
            "error": None,
        }
        _write_progress(progress_path, progress)
    worker_creation_time = None
    if os.name == "nt":
        try:
            worker_creation_time = _current_process_creation_time()
        except OSError as error:
            print(
                f"Could not read worker process identity: {error}",
                file=sys.stderr,
            )

    def report_progress(done: int, total: int, message: str) -> None:
        _write_heartbeat(heartbeat_path, worker_creation_time)
        current_stage = _current_stage(job_dir)
        current_progress = _read_progress(progress_path)
        if not current_progress:
            current_progress = progress
        current_progress.update(
            status="running",
            worker_pid=os.getpid(),
            worker_creation_time=worker_creation_time,
            job_id=job_id,
            error=None,
        )
        current_progress.update(
            stage=current_stage or current_progress.get("stage", "processing"),
            done=done,
            total=total,
            message=message,
            updated_at=_utc_now(),
        )
        _write_progress(progress_path, current_progress)

    try:
        _write_heartbeat(heartbeat_path, worker_creation_time)
        if mode in ("run", "resume"):
            progress.update(
                analysis_status="running",
                overlay_status="pending",
                failure_stage=None,
            )
            _write_progress(progress_path, progress)
        if mode == "run":
            if video_path is None or calibration_path is None:
                raise ValueError("Run mode requires video and calibration paths.")
            actual_job_id = _hash_file(video_path)
            if actual_job_id != job_id:
                raise ValueError(
                    "The staged video content does not match the requested job ID."
                )
            result = pipeline.run_pipeline(
                video_path,
                calibration_path,
                jobs_root,
                progress_callback=report_progress,
            )
        elif mode == "resume":
            manifest_path = job_dir / pipeline.MANIFEST_NAME
            if manifest_path.is_file():
                result = pipeline.resume_pipeline(
                    job_id,
                    jobs_root,
                    progress_callback=report_progress,
                )
            else:
                if video_path is None or calibration_path is None:
                    raise FileNotFoundError(
                        "No job manifest or staged inputs are available to resume."
                    )
                actual_job_id = _hash_file(video_path)
                if actual_job_id != job_id:
                    raise ValueError(
                        "The staged video content does not match the requested job ID."
                    )
                result = pipeline.run_pipeline(
                    video_path,
                    calibration_path,
                    jobs_root,
                    progress_callback=report_progress,
                )
        elif mode == "overlay":
            progress.update(
                analysis_status="completed",
                overlay_status="preparing",
                failure_stage=None,
            )
            _write_progress(progress_path, progress)
            _run_overlay_worker(
                job_id,
                jobs_root,
                job_dir,
                progress_path,
                heartbeat_path,
                progress,
                worker_creation_time,
            )
            result = {"job_id": job_id}
        else:
            raise ValueError(f"Unsupported worker mode: {mode}")

        if mode in ("run", "resume"):
            progress = _read_progress(progress_path) or progress
            progress.update(
                status="running",
                stage="overlay",
                analysis_status="completed",
                overlay_status="preparing",
                failure_stage=None,
                message="Analysis completed. Preparing annotated-video rendering.",
                updated_at=_utc_now(),
            )
            _write_progress(progress_path, progress)
            _run_overlay_worker(
                job_id,
                jobs_root,
                job_dir,
                progress_path,
                heartbeat_path,
                progress,
                worker_creation_time,
            )
    except pipeline.JobAlreadyRunningError as error:
        print(f"Job is already running: {error}", file=sys.stderr)
        return 2
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        AttributeError,
    ) as error:
        progress = _read_progress(progress_path) or progress
        overlay_failed = progress.get("stage") == "overlay" or progress.get(
            "overlay_status"
        ) in ("preparing", "starting", "running", "stalled", "failed")
        progress.update(
            status="failed",
            worker_pid=os.getpid(),
            worker_creation_time=worker_creation_time,
            analysis_status=(
                "completed" if overlay_failed else "failed"
            ),
            overlay_status="failed" if overlay_failed else progress.get(
                "overlay_status",
                "pending",
            ),
            failure_stage="overlay" if overlay_failed else "analysis",
            message=(
                "Overlay rendering failed."
                if overlay_failed
                else "Processing failed."
            ),
            updated_at=_utc_now(),
            finished_at=_utc_now(),
            error={"type": type(error).__name__, "message": str(error)},
        )
        _write_progress(progress_path, progress)
        traceback.print_exc()
        return 1
    else:
        progress = _read_progress(progress_path) or progress
        progress.update(
            status="completed",
            worker_pid=os.getpid(),
            worker_creation_time=worker_creation_time,
            analysis_status="completed",
            overlay_status="completed",
            failure_stage=None,
            stage=None,
            done=1,
            total=1,
            message="Analysis and overlay processing completed.",
            updated_at=_utc_now(),
            finished_at=_utc_now(),
            error=None,
        )
        progress["job_id"] = result["job_id"]
        _write_progress(progress_path, progress)
        return 0
    finally:
        if (
            staging_dir is not None
            and staging_dir.exists()
            and (job_dir / pipeline.MANIFEST_NAME).is_file()
        ):
            shutil.rmtree(staging_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "resume", "overlay"))
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--jobs-root", type=Path, default=Path("data/jobs"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    args = parser.parse_args(argv)

    jobs_root = args.jobs_root.resolve()
    try:
        staging_dir = _safe_staging_dir(args.staging_dir, jobs_root)
        return run_job(
            args.mode,
            args.job_id,
            jobs_root,
            args.video,
            args.calibration,
            staging_dir,
        )
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
