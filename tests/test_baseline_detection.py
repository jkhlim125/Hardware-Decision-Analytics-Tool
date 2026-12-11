import json

from parsers import parse_json_experiment_log


def _exp(pack_ratio, sparsity, log="run.log", acc=90.0, **extra):
    e = {
        "source_log": log,
        "configuration": {"pack_ratio": pack_ratio, "global_sparsity": sparsity},
        "max_test_accuracy": {"max_test_accuracy_percent": acc},
        "final_summary_physics_aware": {"successful_packs_pairs": 8, "failed_packs_pairs": 2},
    }
    e.update(extra)
    return e


def _parse(tmp_path, experiments):
    p = tmp_path / "exp.json"
    p.write_text(json.dumps({"experiments": experiments}))
    df, warnings = parse_json_experiment_log(p)
    return df.set_index("notes", drop=False), df, warnings


def test_pruning_only_run_is_not_baseline(tmp_path):
    _, df, _ = _parse(tmp_path, [_exp(0.0, 0.0, log="baseline_run.log", acc=92.0), _exp(0.0, 0.5, log="prune_only.log")])
    pruned = df[df["global_sparsity"] == 0.5].iloc[0]
    assert not pruned["is_baseline"]
    assert pruned["design_type"] == "experiment_candidate"
    assert pruned["config_id"] == "pr_0.00__gs_0.50"


def test_no_packing_and_no_pruning_is_baseline_even_without_log_name(tmp_path):
    _, df, _ = _parse(tmp_path, [_exp(0.0, 0.0, log="run_a.log"), _exp(0.3, 0.5, log="run_b.log")])
    assert bool(df.loc[0, "is_baseline"]) is True
    assert df.loc[0, "config_id"] == "baseline"
    assert bool(df.loc[1, "is_baseline"]) is False


def test_pack_only_run_is_not_baseline(tmp_path):
    _, df, _ = _parse(tmp_path, [_exp(0.0, 0.0, log="baseline.log"), _exp(0.35, 0.0, log="pack.log")])
    assert list(df["is_baseline"]) == [True, False]


def test_explicit_baseline_flag_wins(tmp_path):
    cfg_flag = _exp(0.2, 0.2, log="x.log")
    cfg_flag["configuration"]["is_baseline"] = True
    not_flag = _exp(0.0, 0.0, log="y.log")
    not_flag["configuration"]["is_baseline"] = False
    _, df, _ = _parse(tmp_path, [cfg_flag, not_flag])
    assert list(df["is_baseline"]) == [True, False]


def test_accuracy_drop_measured_against_true_baseline_only(tmp_path):
    _, df, _ = _parse(tmp_path, [_exp(0.0, 0.0, log="baseline.log", acc=92.0), _exp(0.0, 0.5, log="prune.log", acc=90.0)])
    assert list(df["accuracy_drop"]) == [0.0, 2.0]
