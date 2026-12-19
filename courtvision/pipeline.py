"""Resumable orchestration for CourtVision processing stages."""

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from courtvision.stages.ball import RESULT_COLUMNS as BALL_COLUMNS
from courtvision.stages.ball import run_ball
from courtvision.stages.pose import RESULT_COLUMNS as POSE_COLUMNS
from courtvision.stages.pose import run_pose
from courtvision.stages.strokes import run_strokes

MANIFEST_VERSION = 1
MANIFEST_NAME = "manifest.json"
POSE_MODEL_PATH = Path("yolov8n-pose.pt")
_HASH_CHUNK_SIZE = 1024 * 1024
_ACTIVE_JOBS: set[str] = set()
_ACTIVE_JOBS_LOCK = threading.Lock()


class ManifestError(ValueError):
    """Raised when a job manifest cannot be read or is unsupported."""


class InvalidStageOutputError(RuntimeError):
    """Raised when a processing stage produces an invalid output."""


class PipelineInterruptedError(RuntimeError):
    """Raised when a processing stage returns an interrupted result."""

    def __init__(self, stage: str):
        super().__init__(
            f"The {stage} stage was interrupted; its partial output is incomplete."
        )
        self.stage = stage


class JobAlreadyRunningError(RuntimeError):
    """Raised when another run already owns this video's job."""


@dataclass(frozen=True)
class _PipelineOptions:
    ball_model: Path
    stroke_model: Path
    ball_step: int
    ball_conf: float
    ball_imgsz: int
    ball_start_s: float | None
    ball_end_s: float | None
    pose_step: int
    pose_conf: float
    pose_imgsz: int
    stroke_conf: float
    stroke_merge_gap_frames: int
    stroke_device: str | None
    progress_callback: Callable[[int, int, str], None] | None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        while True:
            chunk = input_file.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hash_model(path: Path) -> str:
    if path.is_file():
        return _hash_file(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Model weights not found: {path}")

    digest = hashlib.sha256()
    files = sorted(file_path for file_path in path.rglob("*") if file_path.is_file())
    if not files:
        raise ValueError(f"Model directory contains no files: {path}")
    for file_path in files:
        relative_path = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        digest.update(bytes.fromhex(_hash_file(file_path)))
    return digest.hexdigest()


def _hash_json(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_manifest(manifest_path: Path, manifest: dict[str, object]) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=".manifest-",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(manifest, output_file, indent=2, sort_keys=True)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


@contextmanager
def _job_lock(lock_path: Path) -> Iterator[None]:
    job_key = str(lock_path.parent.resolve())
    with _ACTIVE_JOBS_LOCK:
        if job_key in _ACTIVE_JOBS:
            raise JobAlreadyRunningError(f"Job is already running: {lock_path.parent}")
        _ACTIVE_JOBS.add(job_key)

    lock_file = None
    lock_acquired = False
    try:
        lock_file = lock_path.open("a+b")
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise JobAlreadyRunningError(
                    f"Job is already running: {lock_path.parent}"
                ) from error
        else:
            import fcntl

            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise JobAlreadyRunningError(
                    f"Job is already running: {lock_path.parent}"
                ) from error
        lock_acquired = True
        yield
    finally:
        try:
            if lock_file is not None:
                try:
                    if lock_acquired:
                        if os.name == "nt":
                            import msvcrt

                            lock_file.seek(0)
                            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_file.close()
        finally:
            with _ACTIVE_JOBS_LOCK:
                _ACTIVE_JOBS.discard(job_key)


def _copy_input(source: Path, destination: Path, expected_hash: str) -> None:
    if source.resolve() == destination.resolve():
        if _hash_file(destination) != expected_hash:
            raise ValueError(f"Input hash changed while persisting: {source}")
        return

    if destination.is_file() and _hash_file(destination) == expected_hash:
        return

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}-",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            with source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output_file)
            output_file.flush()
            os.fsync(output_file.fileno())

        if _hash_file(temporary_path) != expected_hash:
            raise ValueError(f"Input hash changed while persisting: {source}")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    if _hash_file(destination) != expected_hash:
        raise ValueError(f"Persisted input hash does not match: {destination}")


def _job_input_path(job_dir: Path, name: object) -> Path:
    if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
        raise ManifestError(f"Invalid job input path: {name!r}")
    input_path = job_dir / name
    if input_path.is_symlink():
        raise ManifestError(f"Job input must be a regular file: {input_path}")
    return input_path


def _load_manifest(manifest_path: Path, video_hash: str) -> dict[str, object]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestError(
            f"Could not read job manifest {manifest_path}: {error}"
        ) from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("version") != MANIFEST_VERSION
        or manifest.get("job_id") != video_hash
        or not isinstance(manifest.get("stages"), dict)
    ):
        raise ManifestError(f"Unsupported or invalid job manifest: {manifest_path}")
    return manifest


def _is_finite_number(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _is_finite_json_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _validate_ball_row(row: list[str], columns: list[str]) -> bool:
    values = dict(zip(columns, row))
    try:
        if int(values["frame_index"]) < 0:
            return False
    except ValueError:
        return False
    if not _is_finite_number(values["time_sec"]) or float(values["time_sec"]) < 0:
        return False

    detection_values = [
        values[name]
        for name in (
            "confidence",
            "center_x_px",
            "center_y_px",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
        )
    ]
    if values["detected"] == "0":
        return all(value == "" for value in detection_values)
    if values["detected"] != "1" or not all(
        _is_finite_number(value) for value in detection_values
    ):
        return False
    confidence = float(values["confidence"])
    return 0 <= confidence <= 1


def _validate_pose_row(row: list[str], columns: list[str]) -> bool:
    values = dict(zip(columns, row))
    try:
        if int(values["frame_index"]) < 0:
            return False
    except ValueError:
        return False
    if (
        not _is_finite_number(values["time_sec"])
        or float(values["time_sec"]) < 0
        or not values["side"]
        or not values["foot_source"]
        or not _is_finite_number(values["court_x_ft"])
        or not _is_finite_number(values["court_y_ft"])
    ):
        return False

    for index in range(6, len(row), 3):
        keypoint = row[index : index + 3]
        if all(value == "" for value in keypoint):
            continue
        if len(keypoint) != 3 or not all(
            _is_finite_number(value) for value in keypoint
        ):
            return False
        confidence = float(keypoint[2])
        if not 0 <= confidence <= 1:
            return False
    return True


def _validate_csv(
    path: Path,
    expected_columns: list[str],
    stage_name: str,
    expected_rows: int,
) -> bool:
    if type(expected_rows) is not int or expected_rows < 0:
        return False
    with path.open("r", newline="", encoding="utf-8") as input_file:
        reader = csv.reader(input_file)
        try:
            if next(reader) != expected_columns:
                return False
        except StopIteration:
            return False
        row_count = 0
        for row in reader:
            if len(row) != len(expected_columns):
                return False
            valid = (
                _validate_ball_row(row, expected_columns)
                if stage_name == "ball"
                else _validate_pose_row(row, expected_columns)
            )
            if not valid:
                return False
            row_count += 1
        return row_count == expected_rows


def _validate_strokes(path: Path, expected_rows: int) -> bool:
    with path.open("r", encoding="utf-8") as input_file:
        events = json.load(input_file)
    if (
        not isinstance(events, list)
        or type(expected_rows) is not int
        or expected_rows < 0
        or len(events) != expected_rows
    ):
        return False
    required_fields = {
        "stroke",
        "start_frame",
        "peak_frame",
        "end_frame",
        "timestamp_sec",
        "conf",
    }
    return all(
        isinstance(event, dict)
        and required_fields.issubset(event)
        and isinstance(event["stroke"], str)
        and event["stroke"]
        and type(event["start_frame"]) is int
        and type(event["peak_frame"]) is int
        and type(event["end_frame"]) is int
        and event["start_frame"] >= 0
        and event["start_frame"] <= event["peak_frame"] <= event["end_frame"]
        and _is_finite_json_number(event["timestamp_sec"])
        and event["timestamp_sec"] >= 0
        and _is_finite_json_number(event["conf"])
        and 0 <= event["conf"] <= 1
        for event in events
    )


def _validate_output(path: Path, stage_name: str, expected_rows: int) -> bool:
    if not path.is_file():
        return False
    if stage_name == "ball":
        return _validate_csv(path, BALL_COLUMNS, stage_name, expected_rows)
    if stage_name == "pose":
        return _validate_csv(path, POSE_COLUMNS, stage_name, expected_rows)
    return _validate_strokes(path, expected_rows)


def _stage_fingerprint(
    video_hash: str,
    calibration_hash: str | None,
    model_hash: str,
    parameters: dict[str, object],
) -> dict[str, object]:
    components = {
        "video_sha256": video_hash,
        "calibration_sha256": calibration_hash,
        "model_sha256": model_hash,
        "parameters": parameters,
        "parameter_sha256": _hash_json(parameters),
    }
    return {
        **components,
        "fingerprint_sha256": _hash_json(components),
    }


def _stage_is_reusable(
    job_dir: Path,
    stage: dict[str, object],
    stage_name: str,
    fingerprint: dict[str, object],
) -> tuple[bool, str | None]:
    if stage.get("status") != "completed":
        return False, None
    if stage.get("fingerprint") != fingerprint:
        return False, "Stage inputs changed."

    output_path = job_dir / str(stage.get("output"))
    if not output_path.is_file():
        return False, f"Stage output is missing: {output_path.name}"
    result = stage.get("result")
    expected_rows = result.get("rows_written") if isinstance(result, dict) else None
    if type(expected_rows) is not int or expected_rows < 0:
        return False, f"Stage result is incomplete: {stage_name}"
    try:
        if _hash_file(output_path) != stage.get("output_sha256"):
            return False, f"Stage output checksum changed: {output_path.name}"
        if not _validate_output(output_path, stage_name, expected_rows):
            return False, f"Stage output is invalid: {output_path.name}"
    except (OSError, UnicodeDecodeError, csv.Error, json.JSONDecodeError) as error:
        return False, f"Could not validate {output_path.name}: {error}"
    return True, None


def _record_stage_error(
    stage: dict[str, object],
    status: str,
    error: BaseException,
) -> None:
    stage["status"] = status
    stage["finished_at"] = _utc_now()
    stage["error"] = {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": traceback.format_exc(),
    }


def _options_to_manifest(options: _PipelineOptions) -> dict[str, object]:
    return {
        "ball_model": str(options.ball_model.resolve()),
        "stroke_model": str(options.stroke_model.resolve()),
        "parameters": {
            "ball": {
                "step": options.ball_step,
                "conf": options.ball_conf,
                "imgsz": options.ball_imgsz,
                "start_s": options.ball_start_s,
                "end_s": options.ball_end_s,
            },
            "pose": {
                "step": options.pose_step,
                "conf": options.pose_conf,
                "imgsz": options.pose_imgsz,
            },
            "strokes": {
                "conf": options.stroke_conf,
                "merge_gap_frames": options.stroke_merge_gap_frames,
                "device": options.stroke_device,
            },
        },
    }


def _options_from_manifest(
    manifest: dict[str, object],
    progress_callback: Callable[[int, int, str], None] | None,
) -> _PipelineOptions:
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict):
        raise ManifestError("Job manifest does not contain pipeline configuration.")
    parameters = configuration.get("parameters")
    if not isinstance(parameters, dict):
        raise ManifestError("Job manifest pipeline parameters are invalid.")
    ball = parameters.get("ball")
    pose = parameters.get("pose")
    strokes = parameters.get("strokes")
    ball_model = configuration.get("ball_model")
    stroke_model = configuration.get("stroke_model")
    if (
        not isinstance(ball, dict)
        or not isinstance(pose, dict)
        or not isinstance(strokes, dict)
        or not isinstance(ball_model, str)
        or not isinstance(stroke_model, str)
    ):
        raise ManifestError("Job manifest pipeline configuration is invalid.")
    try:
        return _PipelineOptions(
            ball_model=Path(ball_model),
            stroke_model=Path(stroke_model),
            ball_step=ball["step"],
            ball_conf=ball["conf"],
            ball_imgsz=ball["imgsz"],
            ball_start_s=ball["start_s"],
            ball_end_s=ball["end_s"],
            pose_step=pose["step"],
            pose_conf=pose["conf"],
            pose_imgsz=pose["imgsz"],
            stroke_conf=strokes["conf"],
            stroke_merge_gap_frames=strokes["merge_gap_frames"],
            stroke_device=strokes["device"],
            progress_callback=progress_callback,
        )
    except (KeyError, TypeError) as error:
        raise ManifestError(
            "Job manifest pipeline configuration is incomplete."
        ) from error


def _video_filename(video_path: Path) -> str:
    suffix = video_path.suffix
    if not suffix or not suffix[1:].isalnum():
        suffix = ".video"
    return f"input_video{suffix}"


def _initial_manifest(video_hash: str) -> dict[str, object]:
    now = _utc_now()
    return {
        "version": MANIFEST_VERSION,
        "job_id": video_hash,
        "created_at": now,
        "updated_at": now,
        "inputs": {},
        "stages": {},
    }


def _process_job(
    video_path: Path,
    calibration_path: Path,
    source_video_path: str | Path,
    source_calibration_path: str | Path,
    job_dir: Path,
    manifest_path: Path,
    manifest: dict[str, object],
    video_hash: str,
    calibration_hash: str,
    options: _PipelineOptions,
) -> dict[str, object]:
    manifest["inputs"] = {
        "video_path": str(source_video_path),
        "video_file": video_path.name,
        "video_sha256": video_hash,
        "calibration_path": str(source_calibration_path),
        "calibration_file": calibration_path.name,
        "calibration_sha256": calibration_hash,
    }
    manifest["configuration"] = _options_to_manifest(options)
    stage_configs = [
        (
            "ball",
            "ball_detections.csv",
            {
                "video_sha256": video_hash,
                "calibration_sha256": None,
                "model_sha256": _hash_model(options.ball_model),
                "parameters": {
                    "step": options.ball_step,
                    "conf": options.ball_conf,
                    "imgsz": options.ball_imgsz,
                    "start_s": options.ball_start_s,
                    "end_s": options.ball_end_s,
                },
            },
            lambda output_path: run_ball(
                video_path,
                output_path,
                options.ball_step,
                options.ball_conf,
                options.ball_imgsz,
                options.ball_model,
                start_s=options.ball_start_s,
                end_s=options.ball_end_s,
                progress_callback=options.progress_callback,
                force=True,
            ),
        ),
        (
            "pose",
            "pose_detections.csv",
            {
                "video_sha256": video_hash,
                "calibration_sha256": calibration_hash,
                "model_sha256": _hash_model(POSE_MODEL_PATH),
                "parameters": {
                    "step": options.pose_step,
                    "conf": options.pose_conf,
                    "imgsz": options.pose_imgsz,
                },
            },
            lambda output_path: run_pose(
                video_path,
                calibration_path,
                output_path,
                options.pose_step,
                options.pose_conf,
                options.pose_imgsz,
                progress_callback=options.progress_callback,
                force=True,
            ),
        ),
        (
            "strokes",
            "strokes.json",
            {
                "video_sha256": video_hash,
                "calibration_sha256": None,
                "model_sha256": _hash_model(options.stroke_model),
                "parameters": {
                    "conf": options.stroke_conf,
                    "merge_gap_frames": options.stroke_merge_gap_frames,
                    "device": options.stroke_device,
                },
            },
            lambda output_path: run_strokes(
                video_path,
                options.stroke_model,
                output_path,
                options.stroke_conf,
                options.stroke_merge_gap_frames,
                device=options.stroke_device,
                progress_callback=options.progress_callback,
                force=True,
            ),
        ),
    ]

    manifest["updated_at"] = _utc_now()
    _write_manifest(manifest_path, manifest)
    stages = manifest["stages"]
    for name, output_name, components, run_stage in stage_configs:
        fingerprint = _stage_fingerprint(
            components["video_sha256"],
            components["calibration_sha256"],
            components["model_sha256"],
            components["parameters"],
        )
        stage = stages.get(name)
        if not isinstance(stage, dict):
            stage = {
                "status": "pending",
                "output": output_name,
                "last_error": None,
            }
            stages[name] = stage

        stage["output"] = output_name
        reusable, invalid_reason = _stage_is_reusable(
            job_dir,
            stage,
            name,
            fingerprint,
        )
        if reusable:
            continue
        if stage.get("status") == "running":
            invalid_reason = "Previous execution ended while this stage was running."
        if stage.get("error") is not None:
            stage["last_error"] = stage["error"]
        elif invalid_reason is not None:
            stage["last_error"] = {
                "type": "IncompleteOutput",
                "message": invalid_reason,
            }
        stage["status"] = "pending"
        stage["fingerprint"] = fingerprint
        stage["error"] = (
            {"type": "IncompleteOutput", "message": invalid_reason}
            if invalid_reason
            else None
        )
        manifest["updated_at"] = _utc_now()
        _write_manifest(manifest_path, manifest)

        stage["status"] = "running"
        stage["started_at"] = _utc_now()
        stage["finished_at"] = None
        stage["error"] = None
        stage.pop("output_sha256", None)
        stage.pop("result", None)
        manifest["updated_at"] = _utc_now()
        _write_manifest(manifest_path, manifest)

        output_path = job_dir / output_name
        try:
            result = run_stage(output_path)
            if result.get("interrupted", False):
                raise PipelineInterruptedError(name)
            rows_written = result.get("rows_written")
            if (
                type(rows_written) is not int
                or rows_written < 0
                or not _validate_output(output_path, name, rows_written)
            ):
                raise InvalidStageOutputError(
                    f"The {name} stage produced an invalid output: {output_path}"
                )
            stage["status"] = "completed"
            stage["finished_at"] = _utc_now()
            stage["output_sha256"] = _hash_file(output_path)
            stage["result"] = {
                key: str(value) if isinstance(value, Path) else value
                for key, value in result.items()
            }
            stage["error"] = None
        except PipelineInterruptedError as error:
            _record_stage_error(stage, "interrupted", error)
            manifest["updated_at"] = _utc_now()
            _write_manifest(manifest_path, manifest)
            raise
        except KeyboardInterrupt as error:
            _record_stage_error(stage, "interrupted", error)
            manifest["updated_at"] = _utc_now()
            _write_manifest(manifest_path, manifest)
            raise
        except Exception as error:
            _record_stage_error(stage, "failed", error)
            manifest["updated_at"] = _utc_now()
            _write_manifest(manifest_path, manifest)
            raise

        manifest["updated_at"] = _utc_now()
        _write_manifest(manifest_path, manifest)

    return manifest


def run_pipeline(
    video: str | Path,
    calibration: str | Path,
    jobs_root: str | Path = "data/jobs",
    *,
    ball_model: str | Path = "models/best.pt",
    stroke_model: str | Path = "models/strokedetection.pt",
    ball_step: int = 2,
    ball_conf: float = 0.15,
    ball_imgsz: int = 1280,
    ball_start_s: float | None = None,
    ball_end_s: float | None = None,
    pose_step: int = 4,
    pose_conf: float = 0.3,
    pose_imgsz: int = 960,
    stroke_conf: float = 0.45,
    stroke_merge_gap_frames: int = 18,
    stroke_device: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    """Run or resume all processing stages in the job for this video content."""
    video_path = Path(video)
    calibration_path = Path(calibration)
    video_hash = _hash_file(video_path)
    calibration_hash = _hash_file(calibration_path)
    options = _PipelineOptions(
        ball_model=Path(ball_model).resolve(),
        stroke_model=Path(stroke_model).resolve(),
        ball_step=ball_step,
        ball_conf=ball_conf,
        ball_imgsz=ball_imgsz,
        ball_start_s=ball_start_s,
        ball_end_s=ball_end_s,
        pose_step=pose_step,
        pose_conf=pose_conf,
        pose_imgsz=pose_imgsz,
        stroke_conf=stroke_conf,
        stroke_merge_gap_frames=stroke_merge_gap_frames,
        stroke_device=stroke_device,
        progress_callback=progress_callback,
    )
    job_dir = Path(jobs_root) / video_hash
    job_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = job_dir / MANIFEST_NAME
    with _job_lock(job_dir / ".pipeline.lock"):
        manifest = (
            _load_manifest(manifest_path, video_hash)
            if manifest_path.exists()
            else _initial_manifest(video_hash)
        )
        inputs = manifest.get("inputs")
        input_manifest = inputs if isinstance(inputs, dict) else {}
        video_name = input_manifest.get("video_file", _video_filename(video_path))
        calibration_name = f"calibration-{calibration_hash}.json"
        video_copy = _job_input_path(job_dir, video_name)
        calibration_copy = _job_input_path(job_dir, calibration_name)
        _copy_input(video_path, video_copy, video_hash)
        _copy_input(calibration_path, calibration_copy, calibration_hash)
        return _process_job(
            video_copy,
            calibration_copy,
            video_path,
            calibration_path,
            job_dir,
            manifest_path,
            manifest,
            video_hash,
            calibration_hash,
            options,
        )


def resume_pipeline(
    job_id: str | Path,
    jobs_root: str | Path = "data/jobs",
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    """Resume a job by its video hash or job directory without source files."""
    job_path = Path(job_id)
    if job_path.is_dir():
        job_dir = job_path
    else:
        if job_path.name != str(job_id):
            raise ValueError("Pass a video hash or an existing job directory.")
        job_dir = Path(jobs_root) / job_path
    if not job_dir.is_dir():
        raise FileNotFoundError(f"Pipeline job not found: {job_dir}")

    video_hash = job_dir.name
    manifest_path = job_dir / MANIFEST_NAME
    with _job_lock(job_dir / ".pipeline.lock"):
        manifest = _load_manifest(manifest_path, video_hash)
        inputs = manifest.get("inputs")
        if not isinstance(inputs, dict):
            raise ManifestError("Job manifest does not contain input metadata.")
        video_path = _job_input_path(job_dir, inputs.get("video_file"))
        calibration_path = _job_input_path(job_dir, inputs.get("calibration_file"))
        expected_calibration_hash = inputs.get("calibration_sha256")
        if inputs.get("video_sha256") != video_hash or not isinstance(
            expected_calibration_hash, str
        ):
            raise ManifestError("Job manifest input hashes are invalid.")
        try:
            if _hash_file(video_path) != video_hash:
                raise ManifestError("Persisted video hash does not match the job ID.")
            if _hash_file(calibration_path) != expected_calibration_hash:
                raise ManifestError(
                    "Persisted calibration hash does not match manifest."
                )
        except OSError as error:
            raise ManifestError(
                f"Could not read persisted job inputs: {error}"
            ) from error

        options = _options_from_manifest(manifest, progress_callback)
        return _process_job(
            video_path,
            calibration_path,
            inputs.get("video_path", video_path),
            inputs.get("calibration_path", calibration_path),
            job_dir,
            manifest_path,
            manifest,
            video_hash,
            expected_calibration_hash,
            options,
        )
