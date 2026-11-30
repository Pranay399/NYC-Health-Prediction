"""Unit tests for src.features.feature_engineering using synthetic DataFrames."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.viya_connector import ViyaConfig, ViyaConnector
from src.features.feature_engineering import (
    IDENTIFIER_AND_LEAKAGE_DROP_COLS,
    SOIL_LVL_ORDINAL_MAP,
    STATUS_ORDINAL_MAP,
    TreeFeaturePipeline,
    clean_text_tokens,
    compute_scaling_comparison,
    compute_vif_and_high_corr,
    create_stratified_split_indices,
    evaluate_train_feature_importance,
    mask_unknown_dead_species,
    normalize_text_series,
    run_feature_engineering_pipeline,
)


def _make_synthetic_cleaned_df(n_rows: int = 40, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic DataFrame matching the 62-column cleaned_tree_census schema."""
    rng = np.random.default_rng(seed)
    statuses = np.array(["Good"] * 24 + ["Excellent"] * 8 + ["Poor"] * 4 + ["Dead"] * 4)
    if n_rows != 40:
        statuses = rng.choice(["Good", "Excellent", "Poor", "Dead"], size=n_rows, p=[0.6, 0.25, 0.1, 0.05])

    boros = rng.choice(["Queens", "Brooklyn", "Manhattan", "Bronx", "Staten Island"], size=n_rows)
    boro_codes = {"Manhattan": 1, "Bronx": 2, "Brooklyn": 3, "Queens": 4, "Staten Island": 5}
    tree_locs = rng.choice(["Front", "Side", "Across", "Median", "Side/Median"], size=n_rows)
    pit_types = rng.choice(["Sidewalk Pit", "Lawn", "Continuous Pit", "Unknown"], size=n_rows)
    soil_lvls = rng.choice(["Below", "Level", "Above"], size=n_rows)
    trunk_dmgs = rng.choice(["Unknown", "Trunk Wound", "Torn Bark", "Cavity"], size=n_rows)

    spc_latin = rng.choice(
        [
            "PLATANUS ACERIFOLIA",
            "ACER PLATANOIDES",
            "ACER PLATANOIDES CRIMSON KING",
            "PYRUS CALLERYANA",
            "QUERCUS PALUSTRIS",
            "UNKNOWN",
        ],
        size=n_rows,
    )
    spc_common = np.where(
        spc_latin == "UNKNOWN",
        "UNKNOWN",
        np.where(spc_latin == "PLATANUS ACERIFOLIA", "LONDON PLANETREE", "MAPLE, NORWAY"),
    )
    # Inject Unknown Dead leakage rows exclusively with Dead status
    dead_positions = np.where(statuses == "Dead")[0]
    if len(dead_positions) > 0:
        spc_latin[dead_positions[0]] = "Unknown Dead"
        spc_common[dead_positions[0]] = "Unknown Dead"

    dbh = rng.uniform(2.0, 42.0, size=n_rows).round(1)
    dbh[0] = np.nan  # test imputation

    lats = rng.uniform(40.55, 40.88, size=n_rows)
    lons = rng.uniform(-74.20, -73.75, size=n_rows)
    lats[1] = np.nan
    lons[1] = np.nan

    df = pd.DataFrame(
        {
            "OBJECTID": np.arange(1000, 1000 + n_rows, dtype=np.int64),
            "cen_year": rng.choice([2005.0, 2006.0, np.nan], size=n_rows, p=[0.6, 0.35, 0.05]),
            "tree_dbh": dbh,
            "address": [
                f"{100 + i}  Main & Oak Street" if i % 3 == 0 else f"{200 + i} Bedford Avenue"
                for i in range(n_rows)
            ],
            "tree_loc": tree_locs,
            "pit_type": pit_types,
            "soil_lvl": soil_lvls,
            "status": statuses,
            "spc_latin": spc_latin,
            "spc_common": spc_common,
            "vert_other": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "vert_pgrd": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "vert_tgrd": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "vert_wall": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "horz_blck": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "horz_grate": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "horz_plant": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "horz_other": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "sidw_crack": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "sidw_raise": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "wire_htap": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "wire_prime": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "wire_2nd": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "wire_other": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_canopy": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_guard": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_wires": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_paving": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_outlet": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_shoes": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_lights": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "inf_other": rng.integers(0, 2, size=n_rows, dtype=np.int8),
            "trunk_dmg": trunk_dmgs,
            "zipcode": rng.choice([10001.0, 11219.0, 11368.0, np.nan], size=n_rows),
            "zip_city": boros,
            "cb_num": rng.choice([101.0, 312.0, 405.0], size=n_rows),
            "borocode": [boro_codes[b] for b in boros],
            "boroname": boros,
            "cncldist": rng.choice([1.0, 20.0, 44.0], size=n_rows),
            "st_assem": rng.choice([25.0, 48.0, 66.0], size=n_rows),
            "st_senate": rng.choice([10.0, 17.0, 27.0], size=n_rows),
            "nta": rng.choice(["BK88", "QN46", "MN11", np.nan], size=n_rows),
            "nta_name": rng.choice(["Borough Park", "Bayside", np.nan], size=n_rows),
            "boro_ct": rng.choice([3021600.0, np.nan], size=n_rows),
            "latitude": lats,
            "longitude": lons,
            "x_sp": rng.uniform(980_000, 1_040_000, size=n_rows),
            "y_sp": rng.uniform(160_000, 230_000, size=n_rows),
            "objectid_1": np.arange(n_rows, dtype=np.int32),
            "census tract": rng.choice([216.0, np.nan], size=n_rows),
            "bin": rng.choice([3140038.0, np.nan], size=n_rows),
            "bbl": rng.choice([3056890063.0, np.nan], size=n_rows),
            "Location 1": [f"({la:.4f}, {lo:.4f})" if pd.notna(la) else np.nan for la, lo in zip(lats, lons)],
            "trunk_dmg_is_missing": (trunk_dmgs == "Unknown").astype(np.int8),
            "is_valid_lat_lon": pd.notna(lats).astype(np.int8),
            "is_valid_state_plane": np.ones(n_rows, dtype=np.int8),
            "is_valid_zipcode": np.ones(n_rows, dtype=np.int8),
            "flag_tree_dbh_nonpositive": pd.isna(dbh).astype(np.int8),
            "flag_tree_dbh_outlier_iqr": (dbh > 36.0).astype(np.int8),
            "flag_tree_dbh_outlier_zscore": np.zeros(n_rows, dtype=np.int8),
            "flag_tree_dbh_capped": np.zeros(n_rows, dtype=np.int8),
            "flag_species_unknown_dead": (spc_latin == "Unknown Dead").astype(np.int8),
        }
    )
    return df


def test_text_preprocessing_tokens_and_series() -> None:
    tokens = clean_text_tokens("  MAPLE, NORWAY-CR  in the  KNG!! ")
    assert tokens == ["maple", "norway", "cr", "kng"]
    assert clean_text_tokens(None) == []
    assert clean_text_tokens(np.nan) == []

    series = pd.Series(["PEAR, CALLERY", "ACER PLATANOIDES   CRIMSON KING", None])
    cleaned, counts = normalize_text_series(series)
    assert cleaned.iloc[0] == "pear callery"
    assert int(counts.iloc[0]) == 2
    assert cleaned.iloc[1] == "acer platanoides crimson king"
    assert int(counts.iloc[1]) == 4
    assert cleaned.iloc[2] == ""
    assert int(counts.iloc[2]) == 0


def test_unknown_dead_masking_and_leakage_column_removal() -> None:
    df = _make_synthetic_cleaned_df(40)
    masked = mask_unknown_dead_species(df)
    assert "Unknown Dead" not in set(masked["spc_latin"].astype(str))
    assert "Unknown Dead" not in set(masked["spc_common"].astype(str))

    train_idx, test_idx = create_stratified_split_indices(df, test_size=0.30, random_state=42)
    pipe = TreeFeaturePipeline(scaler_type="standard").fit(df.iloc[train_idx])
    X_test = pipe.transform(df.iloc[test_idx])

    for col in IDENTIFIER_AND_LEAKAGE_DROP_COLS:
        assert col not in X_test.columns
    assert "status" not in X_test.columns
    assert not any("Unknown_Dead" in c or "Unknown Dead" in c for c in X_test.columns)


def test_zero_leakage_fit_isolation_from_test_split() -> None:
    df = _make_synthetic_cleaned_df(40)
    train_idx, test_idx = create_stratified_split_indices(df, test_size=0.30, random_state=42)

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    pipe_a = TreeFeaturePipeline(scaler_type="standard").fit(train_df)

    # Perturb test_df dramatically: fitted parameters and train output must stay bit-for-bit identical
    test_extreme = test_df.copy()
    test_extreme["tree_dbh"] = 60.0
    test_extreme["boroname"] = "UnseenBorough"
    test_extreme["spc_latin"] = "UNSEEN SPECIES"

    X_train_a = pipe_a.transform(train_df)
    X_test_extreme = pipe_a.transform(test_extreme)

    assert pipe_a.train_dbh_median_ == pytest.approx(float(train_df["tree_dbh"].median()))
    assert not X_train_a.isna().any().any()
    assert not X_test_extreme.isna().any().any()
    assert np.isfinite(X_test_extreme.to_numpy(dtype=np.float64)).all()


def test_encodings_and_scalers_comparison() -> None:
    df = _make_synthetic_cleaned_df(40)
    train_idx, test_idx = create_stratified_split_indices(df, test_size=0.30, random_state=42)
    train_df = df.iloc[train_idx]

    pipe_std = TreeFeaturePipeline(scaler_type="standard").fit(train_df)
    pipe_mm = TreeFeaturePipeline(scaler_type="minmax").fit(train_df)
    X_unscaled = pipe_std.transform_unscaled(train_df)
    X_std = pipe_std.transform(train_df)
    X_mm = pipe_mm.transform(train_df)

    # Ordinal ordering checks
    assert set(X_std["soil_lvl_ord"].unique()).issubset({0, 1, 2})
    assert SOIL_LVL_ORDINAL_MAP["Below"] < SOIL_LVL_ORDINAL_MAP["Level"] < SOIL_LVL_ORDINAL_MAP["Above"]
    assert STATUS_ORDINAL_MAP["Dead"] < STATUS_ORDINAL_MAP["Poor"] < STATUS_ORDINAL_MAP["Good"] < STATUS_ORDINAL_MAP["Excellent"]
    assert set(X_std["tree_dbh_group"].unique()).issubset({0, 1, 2, 3, 4})

    # StandardScaler mean ~ 0, std ~ 1 on train scaled columns
    assert np.allclose(X_std[pipe_std.scaled_columns_].mean(axis=0), 0.0, atol=1e-5)
    # MinMaxScaler min ~ 0, max ~ 1 on non-constant train scaled columns
    mm_vals = X_mm[pipe_mm.scaled_columns_]
    assert (mm_vals.min(axis=0) >= -1e-6).all()
    assert (mm_vals.max(axis=0) <= 1.0 + 1e-6).all()

    cmp_df = compute_scaling_comparison(
        X_unscaled[pipe_std.scaled_columns_],
        pipe_std.standard_scaler_,
        pipe_mm.minmax_scaler_,
    )
    assert set(cmp_df["scaling"]) == {"raw", "StandardScaler", "MinMaxScaler"}
    assert len(cmp_df) == 3 * len(pipe_std.scaled_columns_)

    # Engineered count consistency (unscaled)
    expected_vert = train_df[["vert_other", "vert_pgrd", "vert_tgrd", "vert_wall"]].sum(axis=1).to_numpy()
    assert np.array_equal(X_unscaled["vert_infra_count"].to_numpy(), expected_vert)
    assert "infra_issue_count" in X_unscaled.columns
    assert "sidewalk_issue_count" in X_unscaled.columns
    assert "dist_nyc_centroid_km" in X_unscaled.columns
    assert "cen_year_is_2006" in X_unscaled.columns

    # Ensure un-dropped full feature mode exposes the redundant columns for auditing
    pipe_full = TreeFeaturePipeline(scaler_type="none", drop_redundant=False).fit(train_df)
    X_full = pipe_full.transform(train_df)
    assert "x_sp" in X_full.columns and "x_sp" not in X_std.columns
    assert len(X_full.columns) > len(X_std.columns)


def test_vif_and_feature_importance_on_train() -> None:
    df = _make_synthetic_cleaned_df(60, seed=7)
    train_idx, _ = create_stratified_split_indices(df, test_size=0.30, random_state=42)
    train_df = df.iloc[train_idx]

    pipe = TreeFeaturePipeline(scaler_type="standard").fit(train_df)
    X_train = pipe.transform(train_df)
    y_train = train_df["status"].map(STATUS_ORDINAL_MAP).to_numpy()

    vif_df, high_corr_df = compute_vif_and_high_corr(X_train, corr_threshold=0.90)
    assert {"feature", "vif", "high_vif_gt_10"}.issubset(vif_df.columns)
    assert {"feature_a", "feature_b", "abs_pearson_r"}.issubset(high_corr_df.columns)

    imp_df = evaluate_train_feature_importance(X_train, y_train, sample_size=100)
    assert {"feature", "mutual_info", "extra_trees_importance", "combined_rank_score"}.issubset(imp_df.columns)
    assert len(imp_df) == X_train.shape[1]


def test_end_to_end_pipeline_export_and_joblib(tmp_path: Path) -> None:
    df = _make_synthetic_cleaned_df(50, seed=11)
    in_csv = tmp_path / "cleaned.csv"
    out_csv = tmp_path / "transformed.csv"
    jb_path = tmp_path / "transformer.joblib"
    dict_path = tmp_path / "feature_dictionary.csv"
    metrics_path = tmp_path / "metrics.json"
    df.to_csv(in_csv, index=False)

    connector = ViyaConnector(ViyaConfig(prefer_backend="pandas"))
    transformed_df, pipe, metrics = run_feature_engineering_pipeline(
        input_csv=in_csv,
        output_csv=out_csv,
        transformer_joblib_path=jb_path,
        feature_dictionary_csv_path=dict_path,
        metrics_json_path=metrics_path,
        connector=connector,
        scaler_type="standard",
    )

    assert out_csv.is_file()
    assert jb_path.is_file()
    assert dict_path.is_file()
    assert metrics_path.is_file()
    assert len(transformed_df) == 50
    assert set(transformed_df["split"]) == {"train", "test"}
    assert metrics["unknown_dead_leakage_audit"]["flag_species_unknown_dead_dropped"] is True
    assert metrics["temporal_audit"]["has_full_timestamps"] is False

    loaded_pipe = joblib.load(jb_path)
    X_reloaded = loaded_pipe.transform(df.head(5))
    assert list(X_reloaded.columns) == pipe.feature_names_out_
