"""Render a completed pipeline job's prepared overlay inputs in a worker process."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import pandas as pd

from courtvision.overlay import render_overlay
from courtvision.pipeline import _job_input_path
from courtvision.pipeline_overlay import (
    OVERLAY_BUNDLE_FILES as _BUNDLE_FILES,
)
from courtvision.pipeline_overlay import (
    overlay_output_path,
    overlay_task_dir,
    replace_overlay_progress,
)
from scripts.run_pipeline import _current_process_creation_time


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
            prefix=".overlay-progress-",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(data, output_file, indent=2, sort_keys=True)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        replace_overlay_progress(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain a JSON object.")
    return value


def _video_is_readable(path: Path) -> bool:
    capture = cv2.VideoCapture(str(path))
    try:
        if (
            not capture.isOpened()
            or int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) <= 0
        ):
            return False
        ok, frame = capture.read()
        return ok and frame is not None
    finally:
        capture.release()


def _load_inputs(
    job_id: str,
    job_dir: Path,
    task_dir: Path,
    signature: str,
) -> tuple[
    Path,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[dict[str, object]],
    dict[str, object],
]:
    manifest = _read_json(job_dir / "manifest.json")
    inputs = manifest.get("inputs")
    stages = manifest.get("stages")
    if not isinstance(inputs, dict) or not isinstance(stages, dict):
        raise TypeError("Pipeline manifest inputs and stages must be objects.")
    if inputs.get("video_sha256") != job_id:
        raise ValueError("Pipeline manifest video hash does not match the job ID.")

    video_path = _job_input_path(job_dir, inputs.get("video_file"))
    if not video_path.is_file():
        raise FileNotFoundError("Saved job video is missing.")

    bundle = _read_json(task_dir / "bundle.json")
    if bundle.get("job_id") != job_id or bundle.get("signature") != signature:
        raise ValueError("Prepared overlay bundle does not match this job task.")

    signature_payload = bundle.get("signature_payload")
    if not isinstance(signature_payload, dict):
        raise TypeError("Prepared overlay bundle signature data must be an object.")
    signature_digest = hashlib.sha256(
        json.dumps(
            signature_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if (
        signature_digest != signature
        or signature_payload.get("job_id") != job_id
        or signature_payload.get("components") != bundle.get("components")
    ):
        raise ValueError("Prepared overlay bundle signature is invalid.")
    rendering_settings = signature_payload.get("rendering")
    if not isinstance(rendering_settings, dict):
        raise TypeError("Overlay rendering settings must be an object.")
    if (
        rendering_settings.get("max_duration_s") is not None
        or rendering_settings.get("ffmpeg_timeout_s") is not None
    ):
        raise ValueError("Overlay task does not have the full-length render policy.")

    components = bundle.get("components")
    if not isinstance(components, dict):
        raise TypeError("Prepared overlay bundle source hashes must be an object.")
    expected_components = {
        "video_sha256": inputs.get("video_sha256"),
        "calibration_sha256": inputs.get("calibration_sha256"),
    }
    for stage_name in ("ball", "pose", "strokes"):
        stage = stages.get(stage_name)
        if not isinstance(stage, dict) or stage.get("status") != "completed":
            raise ValueError(f"The {stage_name} pipeline stage is not completed.")
        expected_components[f"{stage_name}_sha256"] = stage.get("output_sha256")
    if any(
        not isinstance(value, str) or not value
        for value in expected_components.values()
    ):
        raise ValueError("Pipeline manifest is missing an artifact SHA-256.")
    if any(components.get(key) != value for key, value in expected_components.items()):
        raise ValueError("Prepared overlay bundle does not match the job artifacts.")

    file_hashes = bundle.get("file_sha256")
    if not isinstance(file_hashes, dict):
        raise TypeError("Prepared overlay bundle file hashes must be an object.")
    contents = {}
    for key, filename in _BUNDLE_FILES.items():
        path = task_dir / filename
        data = path.read_bytes()
        if file_hashes.get(key) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Prepared overlay input checksum mismatch: {filename}")
        contents[key] = data

    ball_track = pd.read_csv(io.BytesIO(contents["ball_track"]))
    bounces = pd.read_csv(io.BytesIO(contents["bounces"]))
    pose = pd.read_csv(io.BytesIO(contents["pose"]))
    strokes = json.loads(contents["strokes"].decode("utf-8"))
    if not isinstance(strokes, list):
        raise TypeError("Prepared stroke events must be a JSON list.")
    return video_path, ball_track, bounces, pose, strokes, rendering_settings


def run_job(job_id: str, jobs_root: Path, signature: str) -> int:
    if not re.fullmatch(r"[a-f0-9]{64}", job_id):
        raise ValueError("Job ID must be a SHA-256 hash.")
    if not re.fullmatch(r"[a-f0-9]{64}", signature):
        raise ValueError("Overlay signature must be a SHA-256 hash.")

    job_dir = jobs_root / job_id
    task_dir = overlay_task_dir(job_dir, signature)
    task_dir.mkdir(parents=True, exist_ok=True)
    progress_path = task_dir / "progress.json"
    heartbeat_path = task_dir / "heartbeat.json"
    lock_path = task_dir / "worker.lock"
    try:
        lock_descriptor = os.open(
            lock_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )
    except FileExistsError:
        return 2

    lock_owned = True
    try:
        creation_time = _current_process_creation_time() if os.name == "nt" else None
        os.write(
            lock_descriptor,
            json.dumps(
                {
                    "worker_pid": os.getpid(),
                    "worker_creation_time": creation_time,
                }
            ).encode("utf-8"),
        )
        os.close(lock_descriptor)
        state = {
            "job_id": job_id,
            "signature": signature,
            "status": "running",
            "phase": "starting",
            "done": 0,
            "total": 0,
            "message": "Starting overlay render.",
            "worker_pid": os.getpid(),
            "worker_creation_time": creation_time,
            "updated_at": _utc_now(),
        }
        _write_json_atomic(progress_path, state)

        stop_heartbeat = threading.Event()

        def update_heartbeat() -> None:
            while not stop_heartbeat.wait(5):
                _write_json_atomic(
                    heartbeat_path,
                    {
                        "worker_pid": os.getpid(),
                        "worker_creation_time": creation_time,
                        "updated_at": _utc_now(),
                    },
                )

        heartbeat_thread = threading.Thread(
            target=update_heartbeat,
            name="pipeline-overlay-heartbeat",
            daemon=True,
        )
        _write_json_atomic(
            heartbeat_path,
            {
                "worker_pid": os.getpid(),
                "worker_creation_time": creation_time,
                "updated_at": _utc_now(),
            },
        )
        heartbeat_thread.start()
        try:
            output_path = overlay_output_path(job_dir, signature)
            if output_path.is_file() and _video_is_readable(output_path):
                state.update(
                    status="completed",
                    phase="complete",
                    done=1,
                    total=1,
                    output_path=output_path.name,
                    output_sha256=_hash_file(output_path),
                    output_size=output_path.stat().st_size,
                    output_mtime_ns=output_path.stat().st_mtime_ns,
                    message="Using the existing completed overlay.",
                    updated_at=_utc_now(),
                )
                _write_json_atomic(progress_path, state)
                for filename in (*_BUNDLE_FILES.values(), "bundle.json"):
                    (task_dir / filename).unlink(missing_ok=True)
                return 0

            (
                video_path,
                ball_track,
                bounces,
                pose,
                strokes,
                rendering_settings,
            ) = _load_inputs(
                job_id,
                job_dir,
                task_dir,
                signature,
            )
            frame_progress = {"last_update": 0.0, "last_percent": -1}

            def report_phase(phase: str, done: int, total: int) -> None:
                now = time.monotonic()
                percent = round(100 * done / total) if total else 0
                if (
                    phase != state.get("phase")
                    or phase == "complete"
                    or done == total
                    or percent != frame_progress["last_percent"]
                    or now - frame_progress["last_update"] >= 1.0
                ):
                    state.update(
                        phase=phase,
                        done=done,
                        total=total,
                        message={
                            "rendering": "Rendering annotated video frames.",
                            "encoding": "Encoding the completed video.",
                            "complete": "Overlay rendering completed.",
                        }.get(phase, phase),
                        updated_at=_utc_now(),
                    )
                    _write_json_atomic(progress_path, state)
                    frame_progress["last_update"] = now
                    frame_progress["last_percent"] = percent

            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".overlay-{signature}-",
                suffix=".mp4",
                dir=job_dir,
            )
            os.close(file_descriptor)
            temporary_output = Path(temporary_name)
            try:
                result = render_overlay(
                    video_path,
                    temporary_output,
                    ball_df=ball_track,
                    bounces_df=bounces,
                    pose_df=pose,
                    strokes=strokes,
                    max_height=rendering_settings["max_height"],
                    trail_s=rendering_settings["trail_s"],
                    bounce_hold_s=rendering_settings["bounce_hold_s"],
                    phase_callback=report_phase,
                    max_duration_s=rendering_settings["max_duration_s"],
                    ffmpeg_timeout_s=rendering_settings["ffmpeg_timeout_s"],
                )
                if not _video_is_readable(temporary_output):
                    raise RuntimeError("Rendered overlay is not a readable video.")
                if output_path.is_file() and _video_is_readable(output_path):
                    temporary_output.unlink()
                else:
                    os.replace(temporary_output, output_path)
            finally:
                if temporary_output.exists():
                    temporary_output.unlink()

            state.update(
                status="completed",
                phase="complete",
                done=1,
                total=1,
                output_path=output_path.name,
                output_sha256=_hash_file(output_path),
                output_size=output_path.stat().st_size,
                output_mtime_ns=output_path.stat().st_mtime_ns,
                message="Overlay rendering completed.",
                warning=result.get("warning"),
                updated_at=_utc_now(),
            )
            _write_json_atomic(progress_path, state)
            for filename in (*_BUNDLE_FILES.values(), "bundle.json"):
                (task_dir / filename).unlink(missing_ok=True)
            return 0
        except Exception as error:  # noqa: BLE001 - persist task failures for the UI.
            state.update(
                status="failed",
                phase="failed",
                message="Overlay rendering failed.",
                error={"type": type(error).__name__, "message": str(error)},
                updated_at=_utc_now(),
            )
            _write_json_atomic(progress_path, state)
            return 1
        finally:
            stop_heartbeat.set()
            heartbeat_thread.join(timeout=1)
    finally:
        if lock_owned:
            lock_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--signature", required=True)
    parser.add_argument("--jobs-root", type=Path, default=Path("data/jobs"))
    args = parser.parse_args(argv)
    try:
        return run_job(
            args.job_id,
            args.jobs_root.resolve(),
            args.signature,
        )
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
