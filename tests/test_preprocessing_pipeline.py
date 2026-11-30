"""Unit tests for src.preprocessing.preprocessing_pipeline using synthetic DataFrames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.viya_connector import ViyaConfig, ViyaConnector
from src.preprocessing.preprocessing_pipeline import (
    check_exact_duplicates,
    clean_and_normalize_strings,
    convert_sas_dot_placeholders,
    correct_column_dtypes,
    detect_and_handle_outliers,
    handle_trunk_damage,
    preprocess_tree_census,
    reconcile_categorical_values,
    run_preprocessing_pipeline,
    validate_geographical_and_admin_fields,
    verify_target_and_flag_leakage,
)


def _make_synthetic_raw_df() -> pd.DataFrame:
    """Create a synthetic DataFrame mirroring 2005 NYC Tree Census data quality issues."""
    # Include enough normal rows (12) so IQR and Z-score detect extreme outliers cleanly
    n = 12
    return pd.DataFrame(
        {
            "OBJECTID": [
                '\ufeff"      101"',
                "      102",
                "      103",
                "      104",
                "      105",
                "      106",
                "      107",
                "      108",
                "      109",
                "      110",
                "      111",
                "      112",
            ],
            "objectid_1": list(range(n)),
            "cen_year": [2005, 2006, 0, 2005, 2005, 2005, 2005, 2005, 2006, 2005, 2005, 2005],
            "tree_dbh": [10, -1, 0, 11, 12, 10, 11, 12, 10, 11, 12, 2100],
            "address": [
                "100  main   st",
                "100 MAIN ST",
                "200 BROADWAY",
                "300 5TH AVE",
                "400 PARK AVE",
                "500 ATLANTIC AVE",
                "600 GRAND ST",
                "700 FULTON ST",
                "800 QUEENS BLVD",
                "900 HYLAN BLVD",
                "1000 BEDFORD AVE",
                "1100 LEXINGTON AVE",
            ],
            "tree_loc": ["Front", "Side", "Front", "Across", "Median", "Front"] * 2,
            "pit_type": [
                "Sidewalk Pit",
                "Lawn",
                np.nan,
                "Sidewalk Pit",
                "Lawn",
                "Continuous Pit",
                "Sidewalk Pit",
                "Lawn",
                "Sidewalk Pit",
                "Lawn",
                "Sidewalk Pit",
                "Lawn",
            ],
            "soil_lvl": ["Level", "Above", "Below", "Level"] * 3,
            "status": [
                "Good",
                "Excellent",
                "Dead",
                "Poor",
                "Good",
                "Good",
                "Excellent",
                "Good",
                "Good",
                "Poor",
                "Good",
                "Dead",
            ],
            "spc_latin": [
                "PYRUS CALLERYANA",
                "ACER PLATANOIDES          CRIMSON KING",
                "Unknown Dead",
                "ACER PLATANOIDES",
                "QUERCUS PALUSTRIS",
                "PLATANUS ACERIFOLIA",
                "PYRUS CALLERYANA",
                "QUERCUS PALUSTRIS",
                "ACER RUBRUM",
                "TILIA CORDATA",
                "GLEDITSIA TRIACANTHOS",
                "ACER RUBRUM",
            ],
            "spc_common": [
                "PEAR, CALLERY",
                "MAPLE, NORWAY-CR KNG",
                "Unknown Dead",
                "MAPLE, NORWAY",
                "OAK, PIN",
                "LONDON PLANETREE",
                "PEAR, CALLERY",
                "OAK, PIN",
                "MAPLE, RED",
                "LINDEN, LITTLELEAF",
                "HONEYLOCUST",
                "MAPLE, RED",
            ],
            "vert_other": ["No", "Yes"] * 6,
            "horz_plant": ["Yes", "No"] * 6,
            "trunk_dmg": [
                np.nan,
                "Cavity",
                np.nan,
                "Torn Bark",
                "Trunk Wound",
                np.nan,
                np.nan,
                "Cavity",
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ],
            "zipcode": [11219, 10001, 0, 10301, 10451, 11354, 11201, 11211, 11375, 10305, 11216, 10021],
            "cb_num": [312, 101, 0, 501, 201, 401, 302, 301, 406, 502, 303, 108],
            "borocode": [3, 1, 5, 5, 2, 4, 3, 3, 4, 5, 3, 1],
            "boroname": [
                "Brooklyn",
                "Manhattan",
                "5",
                "Staten Island",
                "Bronx",
                "Queens",
                "Brooklyn",
                "Brooklyn",
                "Queens",
                "5",
                "Brooklyn",
                "Manhattan",
            ],
            "cncldist": [44, 1, 0, 49, 8, 20, 33, 34, 29, 50, 36, 4],
            "st_assem": [48, 65, 0, 61, 79, 40, 52, 50, 28, 64, 56, 73],
            "st_senate": [17, 26, 0, 23, 32, 16, 25, 18, 15, 24, 20, 28],
            "nta": ["BK88", "MN25", np.nan, "SI22", "BX35", "QN22", "BK09", "BK73", "QN17", "SI36", "BK75", "MN40"],
            "nta_name": ["Borough Park", "Lower East Side", "St. George", "Midwood"] * 3,
            "boro_ct": [
                "     3021600",
                "     1000100",
                "           .",
                "     5000300",
                "     2001000",
                "     4002000",
                "     3001100",
                "     3051100",
                "     4071100",
                "     5011200",
                "     3023100",
                "     1014200",
            ],
            "state": ["New York"] * n,
            "latitude": [40.63, 40.75, 0.0, 40.60, 40.82, 40.76, 40.69, 40.71, 40.72, 40.59, 40.68, 40.77],
            "longitude": [-74.00, -73.99, 0.0, -74.15, -73.92, -73.83, -73.98, -73.95, -73.84, -74.08, -73.95, -73.96],
            "x_sp": [984182, 987000, 0, 940000, 1006000, 1031000, 989000, 998000, 1028000, 962000, 998500, 995000],
            "y_sp": [169769, 212000, 0, 158000, 238000, 216000, 191000, 198000, 202000, 154000, 187000, 220000],
            "census tract": [
                "         216",
                "           1",
                "           .",
                "           3",
                "          10",
                "          20",
                "          11",
                "         511",
                "         711",
                "         112",
                "         231",
                "         142",
            ],
            "bin": [
                "     3140038",
                "     1000001",
                "           .",
                "     5000001",
                "     2000001",
                "     4000001",
                "     3000001",
                "     3000002",
                "     4000002",
                "     5000002",
                "     3000003",
                "     1000002",
            ],
            "bbl": [
                "  3056890063",
                "  1000010001",
                "           .",
                "  5000010001",
                "  2000010001",
                "  4000010001",
                "  3000010001",
                "  3000020001",
                "  4000020001",
                "  5000020001",
                "  3000030001",
                "  1000020001",
            ],
            "Location 1": [
                "(40.63, -74.00)",
                "(40.75, -73.99)",
                "(0, 0)",
                "(40.60, -74.15)",
                "(40.82, -73.92)",
                "(40.76, -73.83)",
                "(40.69, -73.98)",
                "(40.71, -73.95)",
                "(40.72, -73.84)",
                "(40.59, -74.08)",
                "(40.68, -73.95)",
                "(40.77, -73.96)",
            ],
        }
    )


def test_convert_sas_dot_placeholders_handles_object_and_category() -> None:
    df = _make_synthetic_raw_df()
    df["boro_ct"] = df["boro_ct"].astype("category")
    cleaned, counts = convert_sas_dot_placeholders(df)

    assert counts["boro_ct"] == 1
    assert counts["census tract"] == 1
    assert counts["bin"] == 1
    assert counts["bbl"] == 1
    assert pd.isna(cleaned.loc[2, "boro_ct"])
    assert pd.isna(cleaned.loc[2, "bin"])


def test_clean_and_normalize_strings_strips_bom_quotes_and_whitespace() -> None:
    df = _make_synthetic_raw_df()
    cleaned, metrics = clean_and_normalize_strings(df)

    assert metrics["objectid_bom_or_quote_rows"] == 1
    assert metrics["objectid_leading_trailing_ws_rows"] == 11
    assert cleaned.loc[0, "OBJECTID"] == "101"
    assert cleaned.loc[1, "spc_latin"] == "ACER PLATANOIDES CRIMSON KING"
    assert cleaned.loc[0, "address"] == "100 MAIN ST"
    assert metrics["address_unique_before"] == 12
    assert metrics["address_unique_after"] == 11


def test_reconcile_categorical_values_and_trunk_damage() -> None:
    df = _make_synthetic_raw_df()
    step1, cat_m = reconcile_categorical_values(df, drop_constant_cols=True)
    assert cat_m["boroname_reconciled_count"] == 2
    assert (step1.loc[step1["borocode"] == 5, "boroname"] == "Staten Island").all()
    assert cat_m["pit_type_missing_filled"] == 1
    assert step1.loc[2, "pit_type"] == "Unknown"
    assert "state" not in step1.columns
    assert cat_m["dropped_constant_columns"] == ["state"]

    step2, trunk_m = handle_trunk_damage(step1)
    assert trunk_m["trunk_dmg_missing_before"] == 8
    assert trunk_m["trunk_dmg_missing_after"] == 0
    assert (step2.loc[step2["trunk_dmg_is_missing"] == 1, "trunk_dmg"] == "Unknown").all()


def test_validate_geographical_and_admin_fields_flags_sentinels() -> None:
    df = _make_synthetic_raw_df()
    cleaned, metrics = validate_geographical_and_admin_fields(df)

    assert metrics["invalid_cen_year_count"] == 1
    assert metrics["invalid_lat_lon_count"] == 1
    assert metrics["invalid_state_plane_count"] == 1
    assert metrics["invalid_zipcode_count"] == 1
    assert pd.isna(cleaned.loc[2, "latitude"])
    assert pd.isna(cleaned.loc[2, "longitude"])
    assert pd.isna(cleaned.loc[2, "Location 1"])
    assert pd.isna(cleaned.loc[2, "zipcode"])
    assert pd.isna(cleaned.loc[2, "cen_year"])
    assert cleaned.loc[2, "is_valid_lat_lon"] == 0
    assert cleaned.loc[0, "is_valid_lat_lon"] == 1


def test_detect_and_handle_outliers_iqr_and_zscore() -> None:
    df = _make_synthetic_raw_df()
    cleaned, metrics = detect_and_handle_outliers(df, dbh_upper_cap=60.0)

    dbh_info = metrics["tree_dbh_details"]
    assert dbh_info["negative_count"] == 1
    assert dbh_info["zero_count"] == 1
    assert dbh_info["nonpositive_count"] == 2
    assert dbh_info["gt_60_count"] == 1
    assert dbh_info["raw_iqr_stats"]["iqr_outlier_count"] == 3
    assert dbh_info["raw_zscore_stats" if "raw_zscore_stats" in dbh_info else "raw_iqr_stats"]["zscore_outlier_count"] == 1

    # Non-destructive: all 12 rows retained, <=0 -> NaN, 2100 -> 60
    assert len(cleaned) == 12
    assert pd.isna(cleaned.loc[1, "tree_dbh"])
    assert pd.isna(cleaned.loc[2, "tree_dbh"])
    assert cleaned.loc[11, "tree_dbh"] == 60.0
    assert cleaned.loc[1, "flag_tree_dbh_nonpositive"] == 1
    assert cleaned.loc[11, "flag_tree_dbh_capped"] == 1
    assert cleaned.loc[11, "flag_tree_dbh_outlier_zscore"] == 1


def test_check_exact_duplicates_preserves_colocated_parcel_trees() -> None:
    df = _make_synthetic_raw_df()
    # Row 13: exact duplicate of row 0
    exact_dup = df.iloc[[0]].copy()
    # Row 14: co-located parcel tree (same attributes, different OBJECTID/objectid_1)
    colocated = df.iloc[[0]].copy()
    colocated["OBJECTID"] = "      999"
    colocated["objectid_1"] = 999
    combined = pd.concat([df, exact_dup, colocated], ignore_index=True)

    cleaned, dup_m = check_exact_duplicates(combined, drop_exact=True)
    assert dup_m["exact_duplicates_after_normalization"] == 1
    assert dup_m["exact_duplicates_dropped"] == 1
    assert dup_m["near_duplicates_excluding_ids"] == 1
    assert len(cleaned) == len(df) + 1


def test_verify_target_and_flag_leakage_and_dtypes() -> None:
    df = _make_synthetic_raw_df()
    cleaned, metrics = preprocess_tree_census(df)

    assert metrics["target_and_leakage"]["target_missing_count"] == 0
    assert "numeric_outliers_raw" in metrics["outliers"]
    assert metrics["outliers"]["numeric_outliers_raw"]["cen_year"]["zscore_outlier_count"] == 1
    assert metrics["outliers"]["numeric_outliers_raw"]["cen_year"]["iqr_outlier_count"] == 3
    assert metrics["target_and_leakage"]["unknown_dead_count"] == 1
    assert metrics["target_and_leakage"]["unknown_dead_status_dead_pct"] == 100.0
    assert cleaned.loc[2, "flag_species_unknown_dead"] == 1
    assert cleaned["vert_other"].dtype == np.int8
    assert set(cleaned["vert_other"].unique()) <= {0, 1}
    assert isinstance(cleaned["status"].dtype, pd.CategoricalDtype)

    bad_df = df.copy()
    bad_df.loc[0, "status"] = "UnknownStatus"
    with pytest.raises(ValueError, match="Unexpected labels"):
        verify_target_and_flag_leakage(bad_df)


def test_run_preprocessing_pipeline_end_to_end(tmp_path: Path) -> None:
    df = _make_synthetic_raw_df()
    raw_csv = tmp_path / "raw_trees.csv"
    out_csv = tmp_path / "cleaned_trees.csv"
    metrics_json = tmp_path / "metrics.json"
    df.to_csv(raw_csv, index=False)

    conn = ViyaConnector(ViyaConfig(prefer_backend="pandas"))
    cleaned_df, metrics = run_preprocessing_pipeline(
        input_csv=raw_csv,
        output_csv=out_csv,
        metrics_json_path=metrics_json,
        connector=conn,
    )
    conn.close()

    assert out_csv.is_file()
    assert metrics_json.is_file()
    reloaded = pd.read_csv(out_csv)
    assert len(reloaded) == len(df)
    assert len(cleaned_df) == len(df)
    parsed_metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert parsed_metrics["shape_before"]["rows"] == 12
    assert parsed_metrics["shape_after"]["rows"] == 12
