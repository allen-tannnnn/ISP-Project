import io
from types import SimpleNamespace

import numpy as np
import pandas as pd

from courtvision.ball_tracking import bounces_to_court
from courtvision.ui import bounce_ui


def _mapped_empty_bounces():
    candidates = pd.DataFrame(columns=("frame_index", "time_sec", "x_px", "y_px"))
    return bounces_to_court(candidates, np.eye(3))


def _streamlit_stub(monkeypatch, *, upload=None):
    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append((name, args, kwargs))

    def columns(count):
        return [SimpleNamespace(metric=record("metric")) for _ in range(count)]

    def checkbox(label, **kwargs):
        calls.append(("checkbox", (label,), kwargs))
        return label == "Only cross-net shots"

    monkeypatch.setattr(
        bounce_ui,
        "st",
        SimpleNamespace(
            session_state={"calibration_homography": np.eye(3)},
            subheader=record("subheader"),
            file_uploader=lambda *args, **kwargs: (
                calls.append(("file_uploader", args, kwargs)) or upload
            ),
            selectbox=lambda *args, **kwargs: (
                calls.append(("selectbox", args, kwargs)) or "Singles"
            ),
            slider=lambda *args, **kwargs: (
                calls.append(("slider", args, kwargs)) or 1.0
            ),
            checkbox=checkbox,
            columns=columns,
            image=record("image"),
            dataframe=record("dataframe"),
            caption=record("caption"),
            number_input=lambda *args, **kwargs: (
                calls.append(("number_input", args, kwargs)) or 20.0
            ),
            info=record("info"),
            error=record("error"),
        ),
    )
    return calls


def test_render_bounce_results_supports_empty_mapped_results_and_key_prefix(
    monkeypatch,
):
    calls = _streamlit_stub(monkeypatch)

    bounce_ui._render_bounce_results(
        _mapped_empty_bounces(),
        key_prefix="pipeline_job_",
    )

    assert any(call[0] == "image" for call in calls)
    assert [call[0] for call in calls].count("dataframe") == 2
    assert any(
        call[0] == "checkbox" and call[2]["key"] == "pipeline_job_show_offcourt_bounces"
        for call in calls
    )
    assert any(
        call[0] == "dataframe"
        and call[2].get("key") == "pipeline_job_bounce_speed_estimates"
        for call in calls
    )
    assert any(
        call[0] == "info" and call[1] == ("No pairs match the current filters.",)
        for call in calls
    )


def test_ball_tab_upload_workflow_keeps_existing_widget_keys_and_candidate_cache(
    monkeypatch,
):
    class Upload(io.BytesIO):
        name = "ball.csv"

    upload = Upload(
        b"frame_index,time_sec,detected,confidence,center_x_px,center_y_px\n"
        b"0,0,1,0.9,10,20\n"
    )
    calls = _streamlit_stub(monkeypatch, upload=upload)
    detections = []
    monkeypatch.setattr(
        bounce_ui,
        "_detect_bounce_candidates",
        lambda data: (
            detections.append(data)
            or pd.DataFrame(columns=("frame_index", "time_sec", "x_px", "y_px"))
        ),
    )

    bounce_ui.render_bounce_map()
    bounce_ui.render_bounce_map()

    widget_keys = {
        call[2].get("key")
        for call in calls
        if call[0]
        in ("file_uploader", "selectbox", "slider", "checkbox", "number_input")
    }
    assert {
        "load_ball_csv",
        "bounce_court_type",
        "bounce_band_ft",
        "show_offcourt_bounces",
        "speed_cross_net_only",
        "speed_min_distance_ft",
    }.issubset(widget_keys)
    assert len(detections) == 1
    assert sum(call[0] == "image" for call in calls) == 2
