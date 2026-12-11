"""`pack_ratio` (a configuration setting) and `packing_efficiency` (an outcome) are separate columns."""
import json

import numpy as np

from analysis_engine import CANONICAL_NUMERIC_COLS
from parsers import CANONICAL_COLUMNS, load_and_normalize_data


def test_generic_csv_pack_ratio_does_not_land_in_packing_efficiency(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("config_id,accuracy,pack_ratio\na,90,0.35\nb,91,0.2\n")
    df, _, _ = load_and_normalize_data(p)
    assert df["packing_efficiency"].isna().all()
    assert list(df["pack_ratio"]) == [0.35, 0.2]


def test_generic_csv_packing_efficiency_does_not_land_in_pack_ratio(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("config_id,accuracy,packing_efficiency\na,90,0.88\n")
    df, _, _ = load_and_normalize_data(p)
    assert list(df["packing_efficiency"]) == [0.88]
    assert df["pack_ratio"].isna().all()


def test_both_columns_kept_side_by_side(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("config_id,pack_ratio,packing_efficiency\na,0.35,0.88\n")
    df, _, _ = load_and_normalize_data(p)
    assert df.loc[0, "pack_ratio"] == 0.35 and df.loc[0, "packing_efficiency"] == 0.88


def test_json_log_separates_them():
    df, _, _ = load_and_normalize_data("sample_data/sample_experiments.json")
    assert set(df["pack_ratio"]) == {0.0, 0.35, 0.2}
    assert np.allclose(df["packing_efficiency"], [0.78, 0.88, 0.84])


def test_pack_ratio_is_canonical_in_schema_and_numeric_coercion():
    assert "pack_ratio" in CANONICAL_COLUMNS
    assert "pack_ratio" in CANONICAL_NUMERIC_COLS


def test_rtl_csv_has_the_column_but_empty():
    df, _, _ = load_and_normalize_data("sample_data/sample_rtl_results.csv")
    assert "pack_ratio" in df.columns and df["pack_ratio"].isna().all()
