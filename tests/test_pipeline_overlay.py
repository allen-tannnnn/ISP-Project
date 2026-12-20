import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from courtvision import pipeline_overlay
from courtvision.calibration import calibration_to_dict
from courtvision.stages.ball import RESULT_COLUMNS as BALL_COLUMNS
from courtvision.stages.pose import RESULT_COLUMNS as POSE_COLUMNS


def _saved_calibration() -> bytes:
    points = [(0.0, 0.0), (36.0, 0.0), (36.0, 78.0), (0.0, 78.0)]
    document = calibration_to_dict(
        points,
        points,
        np.eye(3),
        "doubles_corners",
        (36, 78),
    )
    return json.dumps(document).encode("utf-8")


def _write_job(tmp_path: Path) -> tuple[str, Path, dict[str, object]]:
    video_bytes = b"video bytes"
    video_hash = hashlib.sha256(video_bytes).hexdigest()
    job_dir = tmp_path / video_hash
    job_dir.mkdir()
    (job_dir / "input.mp4").write_bytes(video_bytes)
    calibration_bytes = _saved_calibration()
    (job_dir / "calibration.json").write_bytes(calibration_bytes)

    outputs = {
        "ball": ("ball_detections.csv", pd.DataFrame(columns=BALL_COLUMNS)),
        "pose": ("pose_detections.csv", pd.DataFrame(columns=POSE_COLUMNS)),
        "strokes": ("strokes.json", []),
    }
    stages = {}
    for name, (filename, data) in outputs.items():
        if isinstance(data, pd.DataFrame):
            contents = data.to_csv(index=False).encode("utf-8")
        else:
            contents = json.dumps(data).encode("utf-8")
        (job_dir / filename).write_bytes(contents)
        stages[name] = {
            "status": "completed",
            "output": filename,
            "output_sha256": hashlib.sha256(contents).hexdigest(),
        }

    manifest = {
        "inputs": {
            "video_file": "input.mp4",
            "video_sha256": video_hash,
            "calibration_file": "calibration.json",
            "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        },
        "stages": stages,
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return video_hash, job_dir, manifest


def test_pipeline_overlay_signature_matches_the_existing_payload():
    job_id = "a" * 64
    calibration_hash = "b" * 64
    manifest = {
        "inputs": {"video_sha256": job_id},
        "stages": {
            name: {"status": "completed", "output_sha256": f"{index:x}" * 64}
            for index, name in enumerate(("ball", "pose", "strokes"), start=1)
        },
    }
    components = {
        "video_sha256": job_id,
        "calibration_sha256": calibration_hash,
        "ball_sha256": "1" * 64,
        "pose_sha256": "2" * 64,
        "strokes_sha256": "3" * 64,
    }
    payload = {
        "task_version": 1,
        "job_id": job_id,
        "components": components,
        "mapping": {"court_type": "singles", "band_ft": 1.0},
        "rendering": {
            "max_height": 720,
            "trail_s": 0.3,
            "bounce_hold_s": 1.0,
            "max_duration_s": None,
            "ffmpeg_timeout_s": None,
        },
    }
    expected_signature = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    signature, actual_components, actual_payload = (
        pipeline_overlay.pipeline_overlay_signature(
            job_id,
            manifest,
            calibration_hash,
        )
    )

    assert signature == expected_signature
    assert actual_components == components
    assert actual_payload == payload


def test_load_job_homography_verifies_calibration_hash(tmp_path):
    calibration_bytes = _saved_calibration()
    (tmp_path / "calibration.json").write_bytes(calibration_bytes)
    manifest = {
        "inputs": {
            "calibration_file": "calibration.json",
            "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        }
    }

    homography, actual_hash = pipeline_overlay.load_job_homography(
        tmp_path,
        manifest,
    )

    np.testing.assert_allclose(homography, np.eye(3))
    assert actual_hash == manifest["inputs"]["calibration_sha256"]

    manifest["inputs"]["calibration_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        pipeline_overlay.load_job_homography(tmp_path, manifest)


def test_prepare_bounce_map_reuses_ball_tracking_and_mapping(monkeypatch):
    ball_data = pd.DataFrame({"frame_index": [0]})
    homography = np.eye(3)
    ball_track = pd.DataFrame({"status": ["detected"]})
    candidates = pd.DataFrame({"frame_index": [1]})
    mapped_bounces = pd.DataFrame({"call": ["in"]})
    calls = []

    def prepare(data):
        calls.append(("prepare", data))
        return ball_track, candidates

    def map_bounces(data, matrix, **kwargs):
        calls.append(("map", data, matrix, kwargs))
        return mapped_bounces

    monkeypatch.setattr(pipeline_overlay, "prepare_bounce_data", prepare)
    monkeypatch.setattr(pipeline_overlay, "bounces_to_court", map_bounces)

    actual_track, actual_bounces = pipeline_overlay.prepare_bounce_map(
        ball_data,
        homography,
        court_type="doubles",
        band_ft=0.5,
    )

    assert actual_track is ball_track
    assert actual_bounces is mapped_bounces
    assert calls == [
        ("prepare", ball_data),
        (
            "map",
            candidates,
            homography,
            {"court_type": "doubles", "band_ft": 0.5},
        ),
    ]


def test_prepare_overlay_task_verifies_stage_hashes_and_writes_bundle(tmp_path):
    job_id, job_dir, manifest = _write_job(tmp_path)

    signature, task_dir = pipeline_overlay.prepare_overlay_task(job_id, tmp_path)

    bundle = json.loads((task_dir / "bundle.json").read_text(encoding="utf-8"))
    assert task_dir == pipeline_overlay.overlay_task_dir(job_dir, signature)
    assert bundle["signature"] == signature
    for key, filename in pipeline_overlay.OVERLAY_BUNDLE_FILES.items():
        contents = (task_dir / filename).read_bytes()
        assert bundle["file_sha256"][key] == hashlib.sha256(contents).hexdigest()

    ball_output = job_dir / manifest["stages"]["ball"]["output"]
    ball_output.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="ball output SHA-256 does not match"):
        pipeline_overlay.prepare_overlay_task(job_id, tmp_path)
