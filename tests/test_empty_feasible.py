from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from analysis_engine import Constraints, apply_constraints, default_constraints_for_sample
from parsers import load_and_normalize_data
from recommendation import (
    get_reference_candidates,
    recommend_best_accuracy,
    recommend_best_balanced,
    recommend_best_efficiency,
    recommend_best_latency,
)

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "app.py")
SAMPLES = ["sample_tradeoff.csv", "sample_experiments.json", "sample_rtl_results.csv"]
GENERIC_DEFAULTS = Constraints(min_accuracy=90.0, max_latency_cycles=1500.0)


def _feasible(sample, constraints):
    df, _, _ = load_and_normalize_data(ROOT / "sample_data" / sample)
    return apply_constraints(df, constraints)[0]


def test_generic_defaults_leave_two_samples_empty():
    """Documents the finding: accuracy 90 + latency 1500 with missing=infeasible only suits the CSV sample."""
    assert len(_feasible("sample_tradeoff.csv", GENERIC_DEFAULTS)) == 3
    assert len(_feasible("sample_experiments.json", GENERIC_DEFAULTS)) == 0  # no latency column
    assert len(_feasible("sample_rtl_results.csv", GENERIC_DEFAULTS)) == 0  # no accuracy column


@pytest.mark.parametrize("sample", SAMPLES)
def test_per_sample_default_constraints_leave_a_feasible_set(sample):
    assert len(_feasible(sample, default_constraints_for_sample(sample))) > 0


def test_unknown_sample_gets_generic_defaults():
    assert default_constraints_for_sample("something_else.csv") == GENERIC_DEFAULTS


RECOMMENDERS = [
    recommend_best_accuracy,
    recommend_best_latency,
    recommend_best_efficiency,
    recommend_best_balanced,
]


@pytest.mark.parametrize("fn", RECOMMENDERS)
@pytest.mark.parametrize("empty", [pd.DataFrame(), pd.DataFrame(columns=["config_id", "accuracy", "latency_cycles"])])
def test_recommenders_report_no_feasible_candidate(fn, empty):
    result = fn(empty)
    assert result["row"] is None
    assert result["status"] == "no_feasible_candidate"
    assert "no feasible candidate" in result["explanation"].lower()


def test_reference_candidates_on_empty_set():
    assert get_reference_candidates(pd.DataFrame()) == {"accuracy": None, "latency": None, "efficiency": None}


def test_missing_metric_is_reported_differently_from_empty_set():
    df = pd.DataFrame({"config_id": ["a"], "latency_cycles": [10.0]})
    result = recommend_best_accuracy(df)
    assert result["row"] is None
    assert result["status"] == "metric_unavailable"


def test_status_ok_when_a_candidate_is_chosen():
    df = pd.DataFrame({"config_id": ["a"], "accuracy": [90.0]})
    assert recommend_best_accuracy(df)["status"] == "ok"


def _widget(elements, label):
    return next(e for e in elements if e.label == label)


def test_app_uses_per_sample_defaults():
    at = AppTest.from_file(APP_PATH, default_timeout=90).run()
    _widget(at.selectbox, "Sample dataset").set_value("sample_experiments.json").run()
    assert not at.exception
    feasible = next(m for m in at.metric if m.label == "Feasible")
    assert int(feasible.value) == 3


def test_app_shows_clear_message_for_empty_feasible_set():
    at = AppTest.from_file(APP_PATH, default_timeout=90).run()
    _widget(at.number_input, "min_accuracy").set_value(100.0).run()
    assert not at.exception
    feasible = next(m for m in at.metric if m.label == "Feasible")
    assert int(feasible.value) == 0
    assert any("No feasible candidate" in w.value for w in at.warning)
