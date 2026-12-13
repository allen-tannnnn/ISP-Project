from types import SimpleNamespace

import numpy as np
import pandas as pd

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
    session_state = {
        "load_ball_csv": SimpleNamespace(
            getvalue=lambda: (
                b"frame_index,time_sec,detected,center_x_px,center_y_px\n"
                b"0,0.0,1,10,10\n"
                b"1,0.1,1,20,20\n"
            )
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

    widget_values["overlay_start_s"] = 0.1
    overlay_ui.render_overlay_section("input.mp4", np.eye(3))

    assert video_calls == [result_path, result_path]
    assert len(render_calls) == 1
