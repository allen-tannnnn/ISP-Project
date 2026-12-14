import csv

import cv2
import numpy as np
import pytest

from scripts import extract_impact_frames


@pytest.fixture
def tiny_video(tmp_path):
    video_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (32, 24),
    )
    if not writer.isOpened():
        pytest.fail("OpenCV could not create the synthetic video.")
    try:
        for frame_index in range(10):
            frame = np.full(
                (24, 32, 3),
                (frame_index * 15, 20, 40),
                dtype=np.uint8,
            )
            writer.write(frame)
    finally:
        writer.release()
    return video_path


def test_extracts_unique_impact_frames_and_writes_index(tmp_path, tiny_video, capsys):
    frames_path = tmp_path / "hits.csv"
    frames_path.write_text(
        "frame_index,shot_type\n"
        "3,forehand\n"
        "0,serve\n"
        "3,backhand\n"
        "8,volley\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "impact_frames"

    result = extract_impact_frames.main(
        [
            "--video",
            str(tiny_video),
            "--frames",
            str(frames_path),
            "--out",
            str(output_dir),
            "--offsets",
            "-1,0,2",
        ]
    )

    assert result == 0
    expected_names = {
        "impact_000000_0.jpg",
        "impact_000000_2.jpg",
        "impact_000003_-1.jpg",
        "impact_000003_0.jpg",
        "impact_000003_2.jpg",
        "impact_000008_-1.jpg",
        "impact_000008_0.jpg",
    }
    image_paths = {path.name for path in output_dir.glob("*.jpg")}
    assert image_paths == expected_names
    for image_name in expected_names:
        image = cv2.imread(str(output_dir / image_name))
        assert image.shape == (24, 32, 3)

    with (output_dir / "index.csv").open(
        newline="",
        encoding="utf-8",
    ) as index_file:
        rows = list(csv.DictReader(index_file))
    assert [row["file"] for row in rows] == [
        "impact_000000_0.jpg",
        "impact_000000_2.jpg",
        "impact_000003_-1.jpg",
        "impact_000003_0.jpg",
        "impact_000003_2.jpg",
        "impact_000008_-1.jpg",
        "impact_000008_0.jpg",
    ]
    assert [
        (row["hit_frame"], row["offset"], float(row["time_sec"]))
        for row in rows
    ] == [
        ("0", "0", pytest.approx(0.0, abs=0.01)),
        ("0", "2", pytest.approx(0.2, abs=0.01)),
        ("3", "-1", pytest.approx(0.2, abs=0.01)),
        ("3", "0", pytest.approx(0.3, abs=0.01)),
        ("3", "2", pytest.approx(0.5, abs=0.01)),
        ("8", "-1", pytest.approx(0.7, abs=0.01)),
        ("8", "0", pytest.approx(0.8, abs=0.01)),
    ]
    output = capsys.readouterr().out
    assert "Saved 7 images." in output
    assert "Skipped 2 out-of-range frame(s)." in output


def test_plain_text_numbers_skip_invalid_and_duplicate_entries(
    tmp_path,
    tiny_video,
    capsys,
):
    frames_path = tmp_path / "hits.txt"
    frames_path.write_text("2\n\n-1\nbad\n2\n", encoding="utf-8")
    output_dir = tmp_path / "frames"

    result = extract_impact_frames.main(
        [
            "--video",
            str(tiny_video),
            "--frames",
            str(frames_path),
            "--out",
            str(output_dir),
        ]
    )

    assert result == 0
    assert sorted(path.name for path in output_dir.glob("*.jpg")) == [
        "impact_000002_0.jpg"
    ]
    output = capsys.readouterr().out
    assert "Saved 1 images." in output
    assert "Skipped 3 invalid frame number(s)." in output


def test_reports_missing_video_or_frames_without_traceback(
    tmp_path,
    tiny_video,
    capsys,
):
    frames_path = tmp_path / "frames.txt"
    frames_path.write_text("1\n", encoding="utf-8")
    missing_video = extract_impact_frames.main(
        [
            "--video",
            str(tmp_path / "missing.mp4"),
            "--frames",
            str(frames_path),
        ]
    )
    missing_frames = extract_impact_frames.main(
        [
            "--video",
            str(tiny_video),
            "--frames",
            str(tmp_path / "missing.txt"),
        ]
    )

    assert missing_video == 1
    assert missing_frames == 1
    errors = capsys.readouterr().err
    assert "video not found" in errors
    assert "frames file not found" in errors


def test_csv_requires_frame_index_column(tmp_path, tiny_video, capsys):
    frames_path = tmp_path / "bad.csv"
    frames_path.write_text("frame,time_sec\n3,0.3\n", encoding="utf-8")

    result = extract_impact_frames.main(
        [
            "--video",
            str(tiny_video),
            "--frames",
            str(frames_path),
        ]
    )

    assert result == 1
    assert "missing the frame_index column" in capsys.readouterr().err


def test_no_usable_numbers_is_reported_clearly(tmp_path, tiny_video, capsys):
    frames_path = tmp_path / "empty.txt"
    frames_path.write_text("\n-2\nnope\n", encoding="utf-8")

    result = extract_impact_frames.main(
        [
            "--video",
            str(tiny_video),
            "--frames",
            str(frames_path),
        ]
    )

    assert result == 1
    assert "no usable frame numbers" in capsys.readouterr().err


def test_refuses_to_overwrite_and_reports_collision_count(
    tmp_path,
    tiny_video,
    capsys,
):
    frames_path = tmp_path / "hits.txt"
    frames_path.write_text("1\n", encoding="utf-8")
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    (output_dir / "impact_000001_0.jpg").write_bytes(b"existing image")
    (output_dir / "index.csv").write_text("existing index", encoding="utf-8")

    result = extract_impact_frames.main(
        [
            "--video",
            str(tiny_video),
            "--frames",
            str(frames_path),
            "--out",
            str(output_dir),
        ]
    )

    assert result == 1
    assert "2 existing file(s)" in capsys.readouterr().err
    assert (output_dir / "index.csv").read_text(encoding="utf-8") == "existing index"
