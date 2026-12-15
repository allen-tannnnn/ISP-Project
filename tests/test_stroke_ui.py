import json

import pytest

from courtvision.ui import stroke_ui


def test_load_strokes_uses_active_clip_stem(tmp_path, monkeypatch):
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    events = [{"stroke": "forehand", "start_frame": 10, "end_frame": 12}]
    (data_directory / "sample4_strokes.json").write_text(
        json.dumps(events),
        encoding="utf-8",
    )
    (data_directory / "strokes.json").write_text(
        json.dumps([{"stroke": "serve"}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(stroke_ui, "STROKES_DIRECTORY", data_directory)
    monkeypatch.setattr(stroke_ui.st, "info", lambda _message: None)
    stroke_ui.load_strokes.clear()

    strokes = stroke_ui.load_strokes(str(tmp_path / "sample4.mp4"))

    assert strokes == events


def test_load_strokes_uses_uploaded_name_for_temporary_video_path(
    tmp_path,
    monkeypatch,
):
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    events = [{"stroke": "backhand"}]
    (data_directory / "sample4_strokes.json").write_text(
        json.dumps(events),
        encoding="utf-8",
    )
    monkeypatch.setattr(stroke_ui, "STROKES_DIRECTORY", data_directory)
    monkeypatch.setattr(stroke_ui.st, "info", lambda _message: None)
    stroke_ui.load_strokes.clear()

    strokes = stroke_ui.load_strokes(
        str(tmp_path / "streamlit-upload.mp4"),
        "sample4.mp4",
    )

    assert strokes == events


def test_load_strokes_without_video_does_not_read_generic_strokes_file(
    tmp_path,
    monkeypatch,
):
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    (data_directory / "strokes.json").write_text(
        '[{"stroke":"serve"}]',
        encoding="utf-8",
    )
    messages = []
    monkeypatch.setattr(stroke_ui, "STROKES_DIRECTORY", data_directory)
    monkeypatch.setattr(stroke_ui.st, "info", messages.append)

    for video_path in (None, "", "  "):
        stroke_ui.load_strokes.clear()
        assert stroke_ui.load_strokes(video_path) == []

    assert len(messages) == 3


@pytest.mark.parametrize("contents", (None, "", "{invalid json", "[]"))
def test_load_strokes_handles_missing_empty_invalid_and_empty_events(
    tmp_path,
    monkeypatch,
    contents,
):
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    events_path = data_directory / "sample4_strokes.json"
    if contents is not None:
        events_path.write_text(contents, encoding="utf-8")
    messages = []
    monkeypatch.setattr(stroke_ui, "STROKES_DIRECTORY", data_directory)
    monkeypatch.setattr(stroke_ui.st, "info", messages.append)
    stroke_ui.load_strokes.clear()

    assert stroke_ui.load_strokes(str(tmp_path / "sample4.mp4")) == []
    assert messages
