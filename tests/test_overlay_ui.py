from types import SimpleNamespace

import numpy as np
import pandas as pd

from courtvision.detection import POSE_KEYPOINT_NAMES
from courtvision.ui import overlay_ui


class _FakeColumn:
    def __init__(self, session_state, values):
        self.session_state = session_state
        self.values = values

    def number_input(self, _label, **kwargs):
        key = kwargs["key"]
        value = self.values.get(key, kwargs["value"])
        self.session_state[key] = value
        return value


class _FakeProgress:
    def progress(self, _value):
        return None


def test_overlay_result_survives_option_reruns(
    tmp_path,
    monkeypatch,
):
    pose_columns = [
        "frame_index",
        "time_sec",
        "side",
        *[
            column
            for name in POSE_KEYPOINT_NAMES
            for column in (f"{name}_x", f"{name}_y", f"{name}_c")
        ],
    ]
    pose_csv_content = (
        ",".join(pose_columns)
        + "\n"
        + ",".join(["0", "0.0", "near"] + ["10", "10", "0.9"] * 17)
        + "\n"
    ).encode("utf-8")
    session_state = {
        "load_ball_csv": SimpleNamespace(
            getvalue=lambda: (
                b"frame_index,time_sec,detected,center_x_px,center_y_px\n"
                b"0,0.0,1,10,10\n"
                b"1,0.1,1,20,20\n"
            )
        ),
        "overlay_pose_csv": SimpleNamespace(
            getvalue=lambda: pose_csv_content
        ),
        "video_metadata": SimpleNamespace(fps=10.0, duration_sec=1.0),
        "bounce_result": pd.DataFrame(
            columns=["frame_index", "x_px", "y_px", "call"]
        ),
        "detections_df": None,
        "test_render_button": True,
    }
    widget_values = {"overlay_start_s": 0.0, "overlay_end_s": 0.5}
    video_calls = []
    warning_messages = []
    error_messages = []
    render_calls = []

    class FakeStreamlit:
        @staticmethod
        def subheader(_label):
            return None

        @staticmethod
        def info(_message):
            return None

        @staticmethod
        def file_uploader(_label, **kwargs):
            return session_state.get(kwargs["key"])

        @staticmethod
        def checkbox(_label, **kwargs):
            return bool(session_state.get(kwargs["key"], False))

        @staticmethod
        def error(message):
            error_messages.append(message)

        @staticmethod
        def warning(message):
            warning_messages.append(message)

        @staticmethod
        def columns(_count):
            return [
                _FakeColumn(session_state, widget_values),
                _FakeColumn(session_state, widget_values),
            ]

        @staticmethod
        def button(_label, **_kwargs):
            return bool(session_state.pop("test_render_button", False))

        @staticmethod
        def progress(_value):
            return _FakeProgress()

        @staticmethod
        def video(source):
            video_calls.append(source)

        @staticmethod
        def download_button(_label, **_kwargs):
            return None

    fake_streamlit = FakeStreamlit()
    fake_streamlit.session_state = session_state

    def fake_render(video_path, out_path, **kwargs):
        render_calls.append((video_path, kwargs))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"encoded mp4")
        kwargs["progress_callback"](1, 1)
        return {
            "out_path": str(out_path),
            "frames_written": 1,
            "warning": "ffmpeg unavailable",
        }

    monkeypatch.setattr(overlay_ui, "st", fake_streamlit)
    monkeypatch.setattr(overlay_ui, "_OVERLAY_OUTPUT_PATH", tmp_path / "overlay.mp4")
    monkeypatch.setattr(overlay_ui, "render_overlay", fake_render)

    overlay_ui.render_overlay_section("input.mp4", np.eye(3))

    result_path = session_state["overlay_result"]
    assert result_path == str(tmp_path / "overlay.mp4")
    assert session_state["overlay_result_signature"]
    assert session_state["overlay_start_s"] == 0.0
    assert session_state["overlay_end_s"] == 0.5
    assert video_calls == [result_path]
    assert warning_messages == ["ffmpeg unavailable"]
    assert not error_messages
    assert render_calls[0][1]["ball_df"] is session_state["overlay_ball_track"]
    assert session_state["overlay_show_pose"] is True
    assert render_calls[0][1]["pose_df"] is session_state["overlay_pose_df"]

    widget_values["overlay_start_s"] = 0.1
    overlay_ui.render_overlay_section("input.mp4", np.eye(3))

    assert video_calls == [result_path, result_path]
    assert len(render_calls) == 1


def test_pose_csv_upload_reports_missing_columns_and_uses_widget_keys(
    monkeypatch,
):
    session_state = {
        "overlay_pose_csv": SimpleNamespace(
            getvalue=lambda: b"frame_index,time_sec,side,unused\n0,0.0,near,1\n"
        )
    }
    errors = []
    infos = []
    widget_keys = []

    class FakeStreamlit:
        def __init__(self):
            self.session_state = session_state

        @staticmethod
        def subheader(_label):
            return None

        @staticmethod
        def file_uploader(_label, **kwargs):
            widget_keys.append(kwargs["key"])
            return session_state.get(kwargs["key"])

        @staticmethod
        def checkbox(_label, **kwargs):
            widget_keys.append(kwargs["key"])
            return session_state[kwargs["key"]]

        @staticmethod
        def error(message):
            errors.append(message)

        @staticmethod
        def info(message):
            infos.append(message)

    monkeypatch.setattr(overlay_ui, "st", FakeStreamlit())

    overlay_ui.render_overlay_section(None, None)

    assert widget_keys == [
        "overlay_strokes_json",
        "overlay_show_strokes",
        "overlay_pose_csv",
        "overlay_show_pose",
    ]
    assert session_state["overlay_show_pose"] is True
    assert any("missing required columns" in message for message in errors)
    assert not any("Show pose is on" in message for message in infos)


def test_pose_checkbox_without_csv_shows_info(monkeypatch):
    session_state = {"overlay_show_pose": True, "overlay_show_strokes": True}
    infos = []

    class FakeStreamlit:
        def __init__(self):
            self.session_state = session_state

        @staticmethod
        def subheader(_label):
            return None

        @staticmethod
        def file_uploader(_label, **_kwargs):
            return None

        @staticmethod
        def checkbox(_label, **kwargs):
            return session_state[kwargs["key"]]

        @staticmethod
        def info(message):
            infos.append(message)

        @staticmethod
        def error(_message):
            return None

    monkeypatch.setattr(overlay_ui, "st", FakeStreamlit())

    overlay_ui.render_overlay_section(None, None)

    assert any("no pose CSV is loaded" in message for message in infos)
    assert any("no stroke JSON is loaded" in message for message in infos)


def test_stroke_json_upload_is_cached_and_invalid_data_is_reported(monkeypatch):
    session_state = {}
    monkeypatch.setattr(
        overlay_ui,
        "st",
        SimpleNamespace(session_state=session_state),
    )
    content = (
        b'[{"stroke":"forehand","start_frame":1,"peak_frame":1,'
        b'"end_frame":2,"timestamp_sec":0.1,"conf":0.9}]'
    )
    uploaded_file = SimpleNamespace(getvalue=lambda: content, name="sample_strokes.json")
    parse_calls = []
    original_loads = overlay_ui.json.loads

    def record_loads(value):
        parse_calls.append(value)
        return original_loads(value)

    monkeypatch.setattr(overlay_ui.json, "loads", record_loads)

    first, error = overlay_ui._read_strokes(uploaded_file)
    second, second_error = overlay_ui._read_strokes(uploaded_file)

    assert first == second
    assert first[0]["stroke"] == "forehand"
    assert error is second_error is None
    assert len(parse_calls) == 1
    assert session_state["overlay_strokes"] is first

    invalid_file = SimpleNamespace(
        getvalue=lambda: b'[{"stroke":"forehand","start_frame":1.2,"end_frame":2,"conf":0.9}]',
        name="bad_strokes.json",
    )
    invalid_strokes, invalid_error = overlay_ui._read_strokes(invalid_file)
    assert invalid_strokes is None
    assert "Stroke item 0 key 'start_frame'" in invalid_error


def test_invalid_stroke_json_upload_shows_error(monkeypatch):
    session_state = {
        "overlay_strokes_json": SimpleNamespace(
            getvalue=lambda: b'[{"stroke":"forehand","start_frame":1.2,"end_frame":2,"conf":0.9}]',
            name="bad_strokes.json",
        ),
        "overlay_show_strokes": True,
    }
    errors = []

    class FakeStreamlit:
        def __init__(self):
            self.session_state = session_state

        @staticmethod
        def subheader(_label):
            return None

        @staticmethod
        def file_uploader(_label, **kwargs):
            return session_state.get(kwargs["key"])

        @staticmethod
        def checkbox(_label, **kwargs):
            return session_state.get(kwargs["key"], False)

        @staticmethod
        def caption(_message):
            return None

        @staticmethod
        def error(message):
            errors.append(message)

        @staticmethod
        def info(_message):
            return None

    monkeypatch.setattr(overlay_ui, "st", FakeStreamlit())

    overlay_ui.render_overlay_section(None, None)

    assert any("Stroke item 0 key 'start_frame'" in message for message in errors)


def test_pose_csv_dataframe_is_cached_by_content_signature(monkeypatch):
    columns = [
        "frame_index",
        "time_sec",
        "side",
        *[
            column
            for name in POSE_KEYPOINT_NAMES
            for column in (f"{name}_x", f"{name}_y", f"{name}_c")
        ],
    ]
    session_state = {}
    fake_streamlit = SimpleNamespace(session_state=session_state)
    monkeypatch.setattr(overlay_ui, "st", fake_streamlit)
    calls = []
    original_read_csv = pd.read_csv

    def record_read_csv(*args, **kwargs):
        calls.append(None)
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(overlay_ui.pd, "read_csv", record_read_csv)
    content = ",".join(columns).encode("utf-8")
    signature = "same-file"

    first = overlay_ui._read_pose_detections(content, signature)
    second = overlay_ui._read_pose_detections(content, signature)

    assert first is second
    assert len(calls) == 1
