from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_starts_without_script_errors():
    app = AppTest.from_file(str(ROOT / "online_shoppers_intention.py")).run(timeout=240)
    assert not app.exception, [exception.message for exception in app.exception]
