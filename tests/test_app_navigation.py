from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_navigation_prioritizes_workflow_and_keeps_manual_tools():
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "1. Upload video",
        "2. Calibrate court",
        "3. Process & results",
        "Advanced analysis",
        "Developer tools",
    ]
    assert "Process video" in [item.value for item in app.tabs[2].subheader]
    advanced_subheaders = [item.value for item in app.tabs[3].subheader]
    assert "Heatmap" in advanced_subheaders
    assert "Stroke summary" in advanced_subheaders
