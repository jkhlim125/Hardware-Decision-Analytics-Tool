"""The balanced recommendation in the UI must use the user's weight sliders."""
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

from analysis_engine import Constraints, apply_constraints
from parsers import load_and_normalize_data
from recommendation import recommend_best_balanced

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")


def _w(elements, label):
    return next(e for e in elements if e.label == label)


def _selected_config(at):
    for md in at.markdown:
        m = re.search(r"Selected `([^`]+)`", md.value)
        if m:
            return m.group(1)
    return None


def test_engine_balanced_rule_takes_weights():
    df, _, _ = load_and_normalize_data(ROOT / "sample_data" / "sample_tradeoff.csv")
    feasible, _ = apply_constraints(df, Constraints(min_accuracy=90.0, max_latency_cycles=1500.0))
    assert recommend_best_balanced(feasible, 1, 1, 1)["row"]["config_id"] == "pack_1"
    assert recommend_best_balanced(feasible, 5, 0, 0)["row"]["config_id"] == "prune_A"
    assert recommend_best_balanced(feasible, 0, 5, 0)["row"]["config_id"] == "prune_B"


def test_ui_balanced_recommendation_uses_user_weights():
    at = AppTest.from_file(APP_PATH, default_timeout=90).run()
    _w(at.selectbox, "Recommendation mode").set_value("Balanced").run()
    assert _selected_config(at) == "pack_1"  # equal weights

    _w(at.slider, "Accuracy weight").set_value(5.0)
    _w(at.slider, "Latency weight").set_value(0.0)
    _w(at.slider, "Efficiency weight").set_value(0.0)
    at.run()
    assert not at.exception
    assert _selected_config(at) == "prune_A"
