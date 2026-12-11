"""UI-level tests using streamlit.testing. Run app.py headlessly."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 90


def test_default_sample_runs_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.title[0].value == "Hardware Decision Analytics Tool"
