"""Unit tests for src.data.data_understanding using synthetic mini-dataframes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.data_understanding import (
    audit_data_quality,
    build_data_dictionary,
    classify_column_semantic,
    compute_numeric_outliers,
    load_dataset_via_viya,
    optimize_memory_dtypes,
    profile_structure,
    run_data_understanding_pipeline,
)
from src.data.viya_connector import ViyaConfig, ViyaConnector


def _make_synthetic_tree_df() -> pd.DataFrame:
    """Create a small synthetic DataFrame mirroring NYC 2005 tree census quirks."""
    return pd.DataFrame(
        {
            "OBJECTID": [
                "      101",
                '\ufeff"      102"',
                "      103",
                "      104",
                "      105",
                "      106",
            ],
            "objectid_1": [0, 1, 2, 3, 4, 5],
            "cen_year": [2005, 2006, 0, 2005, 2005, 2005],
            "tree_dbh": [6, -1, 0, 12, 14, 150],
            "address": [
                "100 MAIN ST",
                "100 main st",
                "200 BROADWAY",
                "300 5TH AVE",
                "400 PARK AVE",
                "500 ATLANTIC AVE",
            ],
            "tree_loc": ["Front", "Side", "Front", "Across", "Front", "Median"],
            "pit_type": [
                "Sidewalk Pit",
                "Lawn",
                np.nan,
                "Sidewalk Pit",
                "Lawn",
                "Continuous Pit",
            ],
            "status": ["Good", "Excellent", "Dead", "Poor", "Good", "Dead"],
            "spc_latin": [
                "PYRUS CALLERYANA",
                "PLATANUS ACERIFOLIA",
                "Unknown Dead",
                "ACER PLATANOIDES",
                "QUERCUS PALUSTRIS",
                "ACER RUBRUM",
            ],
            "spc_common": [
                "PEAR, CALLERY",
                "LONDON PLANETREE",
                "Unknown Dead",
                "MAPLE, NORWAY",
                "OAK, PIN",
                "MAPLE, RED",
            ],
            "vert_other": ["No", "Yes", "No", "No", "Yes", "No"],
            "trunk_dmg": [np.nan, "Cavity", np.nan, "Torn Bark", np.nan, np.nan],
            "zipcode": [11219, 10001, 0, 10301, 10451, 11354],
            "borocode": [3, 1, 5, 5, 2, 4],
            "boroname": ["Brooklyn", "Manhattan", "5", "Staten Island", "Bronx", "Queens"],
            "state": ["New York"] * 6,
            "latitude": [40.63, 40.75, 0.0, 40.60, 40.82, 40.76],
            "longitude": [-74.00, -73.99, 0.0, -74.15, -73.92, -73.83],
            "x_sp": [984182, 987000, 0, 940000, 1006000, 1031000],
            "y_sp": [169769, 212000, 0, 158000, 238000, 216000],
            "boro_ct": [
                "     3021600",
                "     1000100",
                "           .",
                "     5000300",
                "     2001000",
                "     4002000",
            ],
            "Location 1": [
                "(40.63, -74.00)",
                "(40.75, -73.99)",
                "(0, 0)",
                "(40.60, -74.15)",
                "(40.82, -73.92)",
                "(40.76, -73.83)",
            ],
        }
    )


def test_classify_column_semantic_all_six_categories() -> None:
    """Every column in the synthetic frame maps to its expected semantic category."""
    df = _make_synthetic_tree_df()
    expected = {
        "OBJECTID": "identifier/potential leakage",
        "objectid_1": "identifier/potential leakage",
        "cen_year": "numerical",
        "tree_dbh": "numerical",
        "address": "text",
        "tree_loc": "categorical",
        "pit_type": "categorical",
        "status": "categorical",
        "spc_latin": "categorical",
        "vert_other": "binary",
        "zipcode": "geographical",
        "boroname": "geographical",
        "latitude": "geographical",
        "Location 1": "geographical",
    }
    for col, expected_cat in expected.items():
        assert classify_column_semantic(df[col], col) == expected_cat


def test_optimize_memory_and_load_via_viya(tmp_path: Path) -> None:
    """load_dataset_via_viya uses ViyaConnector and downcasts numeric/categorical dtypes."""
    df = _make_synthetic_tree_df()
    # Repeat rows so category/downcasting saves memory clearly
    large_df = pd.concat([df] * 50, ignore_index=True)
    csv_path = tmp_path / "mini_trees.csv"
    large_df.to_csv(csv_path, index=False)

    conn = ViyaConnector(ViyaConfig(prefer_backend="pandas"))
    loaded_df, meta = load_dataset_via_viya(csv_path, connector=conn, optimize_memory=True)
    conn.close()

    assert meta["backend"] == "pandas"
    assert meta["n_rows"] == len(large_df)
    assert meta["n_cols"] == len(df.columns)
    assert meta["optimized_memory_mb"] <= meta["raw_memory_mb"]
    assert pd.api.types.is_integer_dtype(loaded_df["cen_year"])
    assert loaded_df["cen_year"].dtype.itemsize <= 2
    assert isinstance(loaded_df["vert_other"].dtype, pd.CategoricalDtype)


def test_build_data_dictionary_and_structure() -> None:
    """Data dictionary contains required schema and accurate numeric/missing stats."""
    df = _make_synthetic_tree_df()
    struct = profile_structure(df)
    assert struct["n_rows"] == 6
    assert struct["n_cols"] == len(df.columns)
    assert struct["memory_bytes"] > 0

    dd = build_data_dictionary(df)
    required_cols = {
        "column_name",
        "dtype",
        "semantic_category",
        "non_null_count",
        "missing_count",
        "missing_pct",
        "unique_count",
        "sample_values",
        "numeric_min",
        "numeric_max",
        "numeric_mean",
        "numeric_median",
    }
    assert required_cols <= set(dd.columns)

    trunk_row = dd.loc[dd["column_name"] == "trunk_dmg"].iloc[0]
    assert trunk_row["missing_count"] == 4
    assert trunk_row["non_null_count"] == 2

    dbh_row = dd.loc[dd["column_name"] == "tree_dbh"].iloc[0]
    assert dbh_row["numeric_min"] == -1.0
    assert dbh_row["numeric_max"] == 150.0


def test_compute_numeric_outliers_iqr_and_zscore() -> None:
    """Outlier detector flags extreme positive points under IQR and Z-score."""
    s = pd.Series([10, 11, 10, 12, 11, 10, 12, 11, 10, 11, 1000])
    res = compute_numeric_outliers(s)
    assert res["iqr_outlier_count"] == 1
    assert res["zscore_outlier_count"] == 1


def test_audit_data_quality_catches_all_known_anomalies() -> None:
    """Quality audit detects BOMs, SAS dots, invalid bounds, duplicates, and leakage."""
    df = _make_synthetic_tree_df()
    # Add an exact duplicate row and a near-duplicate row differing only in IDs
    dup_row = df.iloc[[0]].copy()
    near_dup_row = df.iloc[[0]].copy()
    near_dup_row["OBJECTID"] = "      999"
    near_dup_row["objectid_1"] = 99
    df_with_dups = pd.concat([df, dup_row, near_dup_row], ignore_index=True)

    quality_df, findings = audit_data_quality(df_with_dups)

    assert findings["exact_duplicate_rows"] == 1
    assert findings["near_duplicate_rows_excluding_ids"] == 2
    assert findings["id_checks"]["OBJECTID_bom_rows"] == 1
    assert findings["domain_findings"]["unknown_dead_leakage"]["count"] == 1
    assert findings["domain_findings"]["unknown_dead_leakage"]["status_dead_pct"] == 100.0
    assert findings["target_distribution"]["counts"]["Good"] == 4

    q_by_col = quality_df.set_index("column_name")
    assert q_by_col.loc["boro_ct", "disguised_missing_dot_count"] == 1
    assert q_by_col.loc["OBJECTID", "bom_or_quote_artifact_count"] == 1
    assert q_by_col.loc["OBJECTID", "leakage_or_id_flag"] == "identifier"
    assert q_by_col.loc["spc_latin", "leakage_or_id_flag"] == "potential_target_leakage"
    assert q_by_col.loc["state", "is_constant"] == True  # noqa: E712
    assert q_by_col.loc["boroname", "invalid_value_count"] == 1
    assert q_by_col.loc["cen_year", "invalid_value_count"] == 1
    assert q_by_col.loc["tree_dbh", "invalid_value_count"] == 3
    assert q_by_col.loc["address", "case_variant_count"] == 1


def test_run_data_understanding_pipeline_writes_reports(tmp_path: Path) -> None:
    """End-to-end pipeline generates both CSV reports in the target directory."""
    df = _make_synthetic_tree_df()
    csv_path = tmp_path / "synthetic_trees.csv"
    df.to_csv(csv_path, index=False)

    reports_dir = tmp_path / "reports"
    result = run_data_understanding_pipeline(
        csv_path=csv_path,
        reports_dir=reports_dir,
        optimize_memory=True,
    )

    dict_file = reports_dir / "data_dictionary.csv"
    qual_file = reports_dir / "data_quality_report.csv"
    assert dict_file.is_file()
    assert qual_file.is_file()
    assert result["structure"]["n_rows"] == 6
    assert len(pd.read_csv(dict_file)) == len(df.columns)
    assert len(pd.read_csv(qual_file)) == len(df.columns)
