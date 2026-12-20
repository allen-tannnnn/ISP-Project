"""Prepare and persist the inputs for a pipeline job's annotated overlay."""

import hashlib
import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from courtvision.ball_tracking import (
    bounces_to_court,
    prepare_bounce_data,
)
from courtvision.calibration import calibration_from_dict
from courtvision.overlay import validate_pose_df, validate_strokes
from courtvision.pipeline import _job_input_path

OVERLAY_TASKS_DIR = ".overlay_tasks"
OVERLAY_RENDER_SETTINGS = {
    "max_height": 720,
    "trail_s": 0.3,
    "bounce_hold_s": 1.0,
    "max_duration_s": None,
    "ffmpeg_timeout_s": None,
}
OVERLAY_TASK_VERSION = 1
OVERLAY_PROGRESS_REPLACE_ATTEMPTS = 5
OVERLAY_PROGRESS_RETRY_DELAY_SECONDS = 0.025
_TRANSIENT_WINDOWS_REPLACE_ERRORS = frozenset((5, 32, 33))
OVERLAY_BUNDLE_FILES = {
    "ball_track": "ball-track.csv",
    "bounces": "bounces.csv",
    "pose": "pose.csv",
    "strokes": "strokes.json",
}


def replace_overlay_progress(source: Path, destination: Path) -> None:
    for attempt in range(OVERLAY_PROGRESS_REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
        except OSError as error:
            if (
                getattr(error, "winerror", None)
                not in _TRANSIENT_WINDOWS_REPLACE_ERRORS
                or attempt + 1 == OVERLAY_PROGRESS_REPLACE_ATTEMPTS
            ):
                raise
            time.sleep(OVERLAY_PROGRESS_RETRY_DELAY_SECONDS * (2**attempt))
        else:
            return


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_job_homography(
    job_dir: Path,
    manifest: dict[str, object],
) -> tuple[np.ndarray, str]:
    """Load the job calibration after checking its path and manifest hash."""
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


def prepare_bounce_map(
    ball_data: pd.DataFrame,
    homography: np.ndarray,
    *,
    court_type: str = "singles",
    band_ft: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean ball detections and map detected bounce events onto the court."""
    ball_track, candidates = prepare_bounce_data(ball_data)
    bounces = bounces_to_court(
        candidates,
        homography,
        court_type=court_type,
        band_ft=band_ft,
    )
    return ball_track, bounces


def pipeline_overlay_signature(
    job_id: str,
    manifest: dict[str, object],
    calibration_sha256: str,
    *,
    rendering_settings: dict[str, object] | None = None,
    task_version: int = OVERLAY_TASK_VERSION,
) -> tuple[str, dict[str, str], dict[str, object]]:
    """Return the existing job-specific signature and its signed components."""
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
        "task_version": task_version,
        "job_id": job_id,
        "components": components,
        "mapping": {"court_type": "singles", "band_ft": 1.0},
        "rendering": (
            OVERLAY_RENDER_SETTINGS
            if rendering_settings is None
            else rendering_settings
        ),
    }
    encoded = json.dumps(
        signature_data,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), components, signature_data


def overlay_task_dir(job_dir: Path, signature: str) -> Path:
    return job_dir / OVERLAY_TASKS_DIR / signature[:32]


def overlay_output_path(job_dir: Path, signature: str) -> Path:
    return job_dir / f"annotated-overlay-{signature}.mp4"


def write_overlay_bundle(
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
    """Write the existing checksummed bundle, reusing it only when intact."""
    task_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = task_dir / "bundle.json"
    if bundle_path.is_file():
        try:
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            bundle = None
        bundle_hashes = bundle.get("file_sha256") if isinstance(bundle, dict) else None
        bundle_valid = isinstance(bundle_hashes, dict) and all(
            (task_dir / filename).is_file()
            and bundle_hashes.get(key) == _hash_file(task_dir / filename)
            for key, filename in OVERLAY_BUNDLE_FILES.items()
        )
        if (
            isinstance(bundle, dict)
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
        path = task_dir / OVERLAY_BUNDLE_FILES[key]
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

    strokes_path = task_dir / OVERLAY_BUNDLE_FILES["strokes"]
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


def prepare_overlay_task(
    job_id: str,
    jobs_root: str | Path,
) -> tuple[str, Path]:
    """Verify persisted job artifacts and prepare its overlay worker bundle."""
    job_dir = Path(jobs_root) / job_id
    try:
        manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read pipeline job manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise TypeError("Pipeline job manifest must be an object.")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or inputs.get("video_sha256") != job_id:
        raise ValueError("Pipeline manifest video hash does not match the job ID.")
    try:
        video_path = _job_input_path(job_dir, inputs.get("video_file"))
        if _hash_file(video_path) != job_id:
            raise ValueError("Persisted video hash does not match the job ID.")
    except OSError as error:
        raise ValueError(f"Could not verify the saved job video: {error}") from error

    homography, calibration_sha256 = load_job_homography(job_dir, manifest)
    artifacts = {}
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        raise TypeError("Pipeline manifest stages must be an object.")
    for stage_name in ("ball", "pose", "strokes"):
        stage = stages.get(stage_name)
        if not isinstance(stage, dict) or stage.get("status") != "completed":
            raise ValueError(f"The {stage_name} pipeline stage is not completed.")
        output_name = stage.get("output")
        expected_sha256 = stage.get("output_sha256")
        if (
            not isinstance(output_name, str)
            or not output_name
            or Path(output_name).name != output_name
            or output_name in (".", "..")
        ):
            raise ValueError(f"The {stage_name} output path is invalid.")
        if not isinstance(expected_sha256, str) or not expected_sha256:
            raise ValueError(f"The {stage_name} output SHA-256 is missing.")
        output_path = job_dir / output_name
        if output_path.is_symlink():
            raise ValueError(f"The {stage_name} output must be a regular job file.")
        try:
            output_path = output_path.resolve()
            output_path.relative_to(job_dir.resolve())
            contents = output_path.read_bytes()
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not read the {stage_name} output: {error}") from error
        if hashlib.sha256(contents).hexdigest() != expected_sha256:
            raise ValueError(f"The {stage_name} output SHA-256 does not match.")
        artifacts[stage_name] = contents

    ball_data = pd.read_csv(io.BytesIO(artifacts["ball"]))
    pose_data = pd.read_csv(io.BytesIO(artifacts["pose"]))
    validate_pose_df(pose_data)
    strokes_data = json.loads(artifacts["strokes"].decode("utf-8"))
    if not isinstance(strokes_data, list):
        raise TypeError("Prepared stroke events must be a JSON list.")
    validate_strokes(strokes_data)
    ball_track, bounces = prepare_bounce_map(ball_data, homography)
    signature, components, signature_payload = pipeline_overlay_signature(
        job_id,
        manifest,
        calibration_sha256,
    )
    task_dir = overlay_task_dir(job_dir, signature)
    write_overlay_bundle(
        task_dir,
        job_id,
        signature,
        components,
        signature_payload,
        ball_track,
        bounces,
        pose_data,
        strokes_data,
    )
    return signature, task_dir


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
