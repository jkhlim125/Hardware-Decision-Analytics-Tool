import numpy as np
import pandas as pd

from analysis_engine import compute_dominance_strength, compute_pareto_frontier

OBJ = ["accuracy", "latency_cycles"]
DIR = ["maximize", "minimize"]


def _df():
    return pd.DataFrame(
        {
            "config_id": ["A", "B", "C_missing_acc", "D_missing_both"],
            "accuracy": [90.0, 95.0, np.nan, np.nan],
            "latency_cycles": [100.0, 50.0, 10.0, np.nan],
        }
    )


def test_candidate_with_nan_objective_is_not_pareto_optimal():
    out = compute_pareto_frontier(_df(), OBJ, DIR)
    flags = dict(zip(out["config_id"], out["is_pareto"]))
    assert flags == {"A": False, "B": True, "C_missing_acc": False, "D_missing_both": False}


def test_candidate_with_nan_objective_is_flagged_not_silently_dropped():
    out = compute_pareto_frontier(_df(), OBJ, DIR)
    flags = dict(zip(out["config_id"], out["pareto_excluded_missing"]))
    assert flags == {"A": False, "B": False, "C_missing_acc": True, "D_missing_both": True}


def test_dominance_counts_ignore_incomplete_rows():
    out = compute_dominance_strength(_df(), OBJ, DIR).set_index("config_id")
    assert out.loc["B", "dominated_count"] == 1  # only A, not the incomplete rows
    assert out.loc["C_missing_acc", "dominated_count"] == 0
    assert out.loc["C_missing_acc", "dominated_by_count"] == 0


def test_all_complete_rows_unchanged():
    df = _df().iloc[:2]
    out = compute_pareto_frontier(df, OBJ, DIR)
    assert list(out["is_pareto"]) == [False, True]
    assert not out["pareto_excluded_missing"].any()


def test_identical_candidates_are_both_pareto_optimal():
    """Tie rule: equal candidates do not dominate each other, so both stay on the frontier."""
    df = pd.DataFrame(
        {"config_id": ["X", "Y"], "accuracy": [90.0, 90.0], "latency_cycles": [100.0, 100.0]}
    )
    out = compute_pareto_frontier(df, OBJ, DIR)
    assert list(out["is_pareto"]) == [True, True]
