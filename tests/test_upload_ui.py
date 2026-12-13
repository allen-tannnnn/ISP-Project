from types import SimpleNamespace

import pytest

from courtvision.ui import upload_ui


def test_clamp_frame_limits_values_to_clip_range():
    assert upload_ui.clamp_frame(-3, 100) == 0
    assert upload_ui.clamp_frame(150, 100) == 99
    assert upload_ui.clamp_frame(5, 1) == 0
    assert upload_ui.clamp_frame(5, 0) == 0


def test_time_to_frame_rounds_to_nearest_frame_at_sixty_fps():
    assert upload_ui.time_to_frame(1.02, 60.0, 100) == 61
    assert upload_ui.time_to_frame(1.025, 60.0, 100) == 62
    assert upload_ui.time_to_frame(10.0, 60.0, 100) == 99


@pytest.mark.parametrize("fps", [0.0, -30.0, float("nan")])
def test_time_to_frame_returns_zero_for_invalid_fps(fps):
    assert upload_ui.time_to_frame(1.0, fps, 100) == 0


def test_jump_callbacks_sync_all_three_frame_controls(monkeypatch):
    session_state = {
        "frame_scrubber": 10,
        "frame_jump": 10,
        "time_jump": 0.17,
    }
    monkeypatch.setattr(
        upload_ui,
        "st",
        SimpleNamespace(session_state=session_state),
    )

    session_state["frame_jump"] = 120
    upload_ui._on_frame_jump(frame_count=100, fps=60.0)
    assert session_state == {
        "frame_scrubber": 99,
        "frame_jump": 99,
        "time_jump": 1.65,
    }

    session_state["time_jump"] = 0.5
    upload_ui._on_time_jump(frame_count=100, fps=60.0)
    assert session_state == {
        "frame_scrubber": 30,
        "frame_jump": 30,
        "time_jump": 0.5,
    }

    session_state["frame_scrubber"] = 32
    upload_ui._on_scrubber_change(frame_count=100, fps=60.0)
    assert session_state == {
        "frame_scrubber": 32,
        "frame_jump": 32,
        "time_jump": 0.53,
    }

