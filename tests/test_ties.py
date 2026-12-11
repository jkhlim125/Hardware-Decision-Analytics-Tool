"""Tie rule: equal on the primary metric -> secondary metrics -> smallest config_id.

accuracy:   accuracy desc, latency asc, slices asc, config_id asc
latency:    latency asc, accuracy desc, slices asc, config_id asc
efficiency: pin_reduction + slice_reduction desc, accuracy desc, latency asc, config_id asc
balanced:   weighted score desc, accuracy desc, latency asc, config_id asc
The result never depends on input row order.
"""
import itertools

import pandas as pd
import pytest

from analysis_engine import sweep_single_weight
from recommendation import (
    get_reference_candidates,
    recommend_best_accuracy,
    recommend_best_balanced,
    recommend_best_efficiency,
    recommend_best_latency,
)


def _rows(*specs):
    return pd.DataFrame(
        [dict(config_id=c, accuracy=a, latency_cycles=l, slices=sl, pin_reduction=p, slice_reduction=q) for c, a, l, sl, p, q in specs]
    )


def _pick(fn, df, *args):
    return fn(df, *args)["row"]["config_id"]


def _all_orders(df):
    for perm in itertools.permutations(range(len(df))):
        yield df.iloc[list(perm)].reset_index(drop=True)


def test_accuracy_tie_prefers_lower_latency():
    df = _rows(("a", 90, 200, 10, 1, 1), ("b", 90, 100, 10, 1, 1), ("c", 80, 50, 10, 1, 1))
    assert all(_pick(recommend_best_accuracy, d) == "b" for d in _all_orders(df))


def test_accuracy_full_tie_prefers_smallest_config_id_in_any_order():
    df = _rows(("z", 90, 100, 10, 1, 1), ("m", 90, 100, 10, 1, 1), ("b", 90, 100, 10, 1, 1))
    assert {_pick(recommend_best_accuracy, d) for d in _all_orders(df)} == {"b"}


def test_latency_tie_prefers_higher_accuracy_then_id():
    df = _rows(("a", 80, 100, 10, 1, 1), ("b", 90, 100, 10, 1, 1), ("c", 90, 100, 10, 1, 1))
    assert {_pick(recommend_best_latency, d) for d in _all_orders(df)} == {"b"}


def test_efficiency_tie_prefers_higher_accuracy_then_id():
    df = _rows(("a", 80, 100, 10, 5, 5), ("b", 90, 100, 10, 4, 6), ("c", 90, 100, 10, 6, 4))
    assert {_pick(recommend_best_efficiency, d) for d in _all_orders(df)} == {"b"}


def test_balanced_tie_prefers_smallest_id():
    df = _rows(("y", 90, 100, 10, 5, 5), ("x", 90, 100, 10, 5, 5))
    assert {_pick(recommend_best_balanced, d, 1, 1, 1) for d in _all_orders(df)} == {"x"}


def test_reference_candidates_are_order_independent():
    df = _rows(("q", 90, 100, 10, 5, 5), ("p", 90, 100, 10, 5, 5))
    for d in _all_orders(df):
        ref = get_reference_candidates(d)
        assert ref["accuracy"]["config_id"] == "p"
        assert ref["latency"]["config_id"] == "p"
        assert ref["efficiency"]["config_id"] == "p"


def test_sweep_top_config_is_order_independent():
    df = _rows(("q", 90, 100, 10, 5, 5), ("p", 90, 100, 10, 5, 5))
    tops = {tuple(sweep_single_weight(d, "accuracy", [0.0, 1.0])["top_config_id"]) for d in _all_orders(df)}
    assert tops == {("p", "p")}
