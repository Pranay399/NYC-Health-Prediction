"""Deterministic, memory-efficient data preprocessing pipeline for the 2005 NYC Street Tree Census.

Transforms the raw census CSV (loaded via :class:`src.data.viya_connector.ViyaConnector`)
into a clean, typed, leakage-aware dataset without mutating ``data/raw/`` or blindly
dropping co-located street tree observations.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.data_understanding import (
    BINARY_PREFIXES,
    EXPECTED_STATUS_LABELS,
    NYC_LAT_MAX,
    NYC_LAT_MIN,
    NYC_LON_MAX,
    NYC_LON_MIN,
    NYC_X_SP_MAX,
    NYC_X_SP_MIN,
    NYC_Y_SP_MAX,
    NYC_Y_SP_MIN,
    NYC_ZIP_MAX,
    NYC_ZIP_MIN,
    compute_numeric_outliers,
    load_dataset_via_viya,
    optimize_memory_dtypes,
)
from src.data.viya_connector import ViyaConnector

logger = logging.getLogger(__name__)

BOROCODE_TO_NAME: dict[int, str] = {
    1: "Manhattan",
    2: "Bronx",
    3: "Brooklyn",
    4: "Queens",
    5: "Staten Island",
}

VALID_CEN_YEARS = {2005, 2006}
DEFAULT_DBH_UPPER_CAP = 60.0

NUMERIC_OUTLIER_COLUMNS = (
    "tree_dbh",
    "cen_year",
    "latitude",
    "longitude",
    "x_sp",
    "y_sp",
    "zipcode",
    "cb_num",
    "cncldist",
    "st_assem",
    "st_senate",
)

CATEGORICAL_CLEAN_COLUMNS = (
    "tree_loc",
    "pit_type",
    "soil_lvl",
    "status",
    "spc_latin",
    "spc_common",
    "trunk_dmg",
    "boroname",
    "zip_city",
    "nta",
    "nta_name",
)


def _collapse_ws_text(val: str, *, upper: bool = False) -> str:
    """Strip BOM/quotes/outer whitespace and collapse internal whitespace runs."""
    cleaned = val.replace("\ufeff", "").replace('"', "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.upper() if upper else cleaned


def convert_sas_dot_placeholders(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convert SAS '.' missing-value placeholders (and blank strings) to NaN.

    Operates directly on categorical vocabularies when possible so ~592k-row
    columns do not need full string expansion.
    """
    out = df.copy()
    dot_counts: dict[str, int] = {}

    for col in out.columns:
        series = out[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            cats = series.cat.categories
            bad_cats = [c for c in cats if str(c).strip() in {".", ""}]
            if bad_cats:
                dot_only_cats = [c for c in bad_cats if str(c).strip() == "."]
                if dot_only_cats:
                    dot_counts[col] = int(series.isin(dot_only_cats).sum())
                out[col] = series.cat.remove_categories(bad_cats)
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            mask_non_null = series.notna()
            stripped = series.loc[mask_non_null].astype(str).str.strip()
            dot_mask = stripped == "."
            blank_mask = stripped == ""
            n_dots = int(dot_mask.sum())
            if n_dots > 0:
                dot_counts[col] = n_dots
            if n_dots > 0 or int(blank_mask.sum()) > 0:
                bad_idx = stripped.index[dot_mask | blank_mask]
                out[col] = series.astype(object)
                out.loc[bad_idx, col] = np.nan

    return out, dot_counts


def clean_and_normalize_strings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strip UTF-8 BOM, stray quotes, leading/trailing spaces, and normalize whitespace/casing."""
    out = df.copy()
    metrics: dict[str, Any] = {
        "objectid_bom_or_quote_rows": 0,
        "objectid_leading_trailing_ws_rows": 0,
        "objectid_unique_after": 0,
        "trimmed_or_collapsed_counts": {},
        "address_unique_before": 0,
        "address_unique_after": 0,
    }

    if "OBJECTID" in out.columns:
        raw_oid = out["OBJECTID"].astype(str)
        has_bom_or_quote = raw_oid.str.contains("\ufeff", regex=False) | raw_oid.str.contains('"', regex=False)
        stripped_oid = raw_oid.str.strip()
        metrics["objectid_bom_or_quote_rows"] = int(has_bom_or_quote.sum())
        metrics["objectid_leading_trailing_ws_rows"] = int((raw_oid != stripped_oid).sum())
        clean_oid = (
            raw_oid.str.replace("\ufeff", "", regex=False)
            .str.replace('"', "", regex=False)
            .str.strip()
        )
        out["OBJECTID"] = clean_oid
        metrics["objectid_unique_after"] = int(clean_oid.nunique(dropna=True))

    for col in out.columns:
        if col == "OBJECTID":
            continue
        series = out[col]
        make_upper = col == "address"
        if col == "address":
            metrics["address_unique_before"] = int(series.nunique(dropna=True))

        if isinstance(series.dtype, pd.CategoricalDtype):
            cats = series.cat.categories
            mapping = {c: _collapse_ws_text(str(c), upper=make_upper) for c in cats}
            changed_cats = [k for k, v in mapping.items() if str(k) != v]
            if changed_cats:
                metrics["trimmed_or_collapsed_counts"][col] = int(series.isin(changed_cats).sum())
                # Remap via string values when multiple raw categories collapse to one label
                if len(set(mapping.values())) < len(mapping):
                    mapped = series.astype(object).map(lambda x: mapping[x] if pd.notna(x) else np.nan)
                    out[col] = pd.Categorical(mapped)
                else:
                    out[col] = series.cat.rename_categories(mapping)
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null_mask = series.notna()
            vals = series.loc[non_null_mask].astype(str)
            cleaned = (
                vals.str.replace("\ufeff", "", regex=False)
                .str.replace('"', "", regex=False)
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )
            if make_upper:
                cleaned = cleaned.str.upper()
            n_changed = int((vals != cleaned).sum())
            if n_changed > 0:
                metrics["trimmed_or_collapsed_counts"][col] = n_changed
                out[col] = series.astype(object)
                out.loc[non_null_mask, col] = cleaned

        if col == "address":
            metrics["address_unique_after"] = int(out["address"].nunique(dropna=True))

    return out, metrics


def reconcile_categorical_values(
    df: pd.DataFrame,
    drop_constant_cols: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconcile borough names against borocode, fill rare pit_type NaNs, and drop constants."""
    out = df.copy()
    metrics: dict[str, Any] = {
        "boroname_reconciled_count": 0,
        "pit_type_missing_filled": 0,
        "dropped_constant_columns": [],
    }

    if {"borocode", "boroname"}.issubset(out.columns):
        expected_boro = pd.to_numeric(out["borocode"], errors="coerce").map(BOROCODE_TO_NAME)
        current_boro = out["boroname"].astype(object)
        mismatch_mask = expected_boro.notna() & (current_boro.astype(str) != expected_boro.astype(str))
        metrics["boroname_reconciled_count"] = int(mismatch_mask.sum())
        out["boroname"] = expected_boro.where(expected_boro.notna(), current_boro)
        if isinstance(df["boroname"].dtype, pd.CategoricalDtype):
            out["boroname"] = out["boroname"].astype("category")

    if "pit_type" in out.columns:
        pit_na = int(out["pit_type"].isna().sum())
        metrics["pit_type_missing_filled"] = pit_na
        if pit_na > 0:
            if isinstance(out["pit_type"].dtype, pd.CategoricalDtype):
                if "Unknown" not in out["pit_type"].cat.categories:
                    out["pit_type"] = out["pit_type"].cat.add_categories(["Unknown"])
            out["pit_type"] = out["pit_type"].fillna("Unknown")

    if drop_constant_cols:
        constant_cols = [
            col
            for col in out.columns
            if col != "status" and out[col].nunique(dropna=True) <= 1 and out[col].isna().sum() == 0
        ]
        if constant_cols:
            out = out.drop(columns=constant_cols)
            metrics["dropped_constant_columns"] = constant_cols

    return out, metrics


def handle_trunk_damage(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preserve explicit 'Unknown' category for missing trunk_dmg plus missingness indicator."""
    out = df.copy()
    metrics: dict[str, Any] = {
        "trunk_dmg_missing_before": 0,
        "trunk_dmg_missing_after": 0,
        "trunk_dmg_counts_after": {},
    }

    if "trunk_dmg" in out.columns:
        is_missing = out["trunk_dmg"].isna()
        metrics["trunk_dmg_missing_before"] = int(is_missing.sum())
        out["trunk_dmg_is_missing"] = is_missing.astype("int8")

        if isinstance(out["trunk_dmg"].dtype, pd.CategoricalDtype):
            if "Unknown" not in out["trunk_dmg"].cat.categories:
                out["trunk_dmg"] = out["trunk_dmg"].cat.add_categories(["Unknown"])
        out["trunk_dmg"] = out["trunk_dmg"].fillna("Unknown")
        metrics["trunk_dmg_missing_after"] = int(out["trunk_dmg"].isna().sum())
        metrics["trunk_dmg_counts_after"] = {
            str(k): int(v) for k, v in out["trunk_dmg"].value_counts(dropna=False).items()
        }

    return out, metrics


def validate_geographical_and_admin_fields(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replace sentinel zeros/out-of-bounds spatial & admin codes with NaN and add validity flags."""
    out = df.copy()
    metrics: dict[str, Any] = {
        "invalid_cen_year_count": 0,
        "invalid_lat_lon_count": 0,
        "invalid_location_1_count": 0,
        "invalid_state_plane_count": 0,
        "invalid_zipcode_count": 0,
        "invalid_admin_code_counts": {},
    }

    if "cen_year" in out.columns:
        cen = pd.to_numeric(out["cen_year"], errors="coerce")
        bad_cen = cen.notna() & (~cen.isin(VALID_CEN_YEARS))
        metrics["invalid_cen_year_count"] = int(bad_cen.sum())
        cen = cen.mask(bad_cen, np.nan)
        out["cen_year"] = cen

    if {"latitude", "longitude"}.issubset(out.columns):
        lat = pd.to_numeric(out["latitude"], errors="coerce")
        lon = pd.to_numeric(out["longitude"], errors="coerce")
        valid_lat = lat.between(NYC_LAT_MIN, NYC_LAT_MAX)
        valid_lon = lon.between(NYC_LON_MIN, NYC_LON_MAX)
        valid_pair = valid_lat & valid_lon
        metrics["invalid_lat_lon_count"] = int((~valid_pair).sum())
        out["latitude"] = lat.where(valid_pair, np.nan).astype("float64")
        out["longitude"] = lon.where(valid_pair, np.nan).astype("float64")
        out["is_valid_lat_lon"] = valid_pair.astype("int8")

        if "Location 1" in out.columns:
            loc_str = out["Location 1"].astype(object)
            bad_loc = (~valid_pair) | (loc_str.astype(str).str.strip() == "(0, 0)")
            metrics["invalid_location_1_count"] = int(bad_loc.sum())
            out.loc[bad_loc, "Location 1"] = np.nan

    if {"x_sp", "y_sp"}.issubset(out.columns):
        x = pd.to_numeric(out["x_sp"], errors="coerce")
        y = pd.to_numeric(out["y_sp"], errors="coerce")
        valid_sp = x.between(NYC_X_SP_MIN, NYC_X_SP_MAX) & y.between(NYC_Y_SP_MIN, NYC_Y_SP_MAX)
        metrics["invalid_state_plane_count"] = int((~valid_sp).sum())
        out["x_sp"] = x.where(valid_sp, np.nan)
        out["y_sp"] = y.where(valid_sp, np.nan)
        out["is_valid_state_plane"] = valid_sp.astype("int8")

    if "zipcode" in out.columns:
        zp = pd.to_numeric(out["zipcode"], errors="coerce")
        valid_zip = zp.between(NYC_ZIP_MIN, NYC_ZIP_MAX)
        metrics["invalid_zipcode_count"] = int((~valid_zip).sum())
        out["zipcode"] = zp.where(valid_zip, np.nan)
        out["is_valid_zipcode"] = valid_zip.astype("int8")

    for col in ("cb_num", "cncldist", "st_assem", "st_senate"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce")
            bad = vals.notna() & (vals <= 0)
            metrics["invalid_admin_code_counts"][col] = int(bad.sum())
            out[col] = vals.mask(bad, np.nan)

    return out, metrics


def detect_and_handle_outliers(
    df: pd.DataFrame,
    dbh_upper_cap: float = DEFAULT_DBH_UPPER_CAP,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit numeric outliers with IQR & Z-score and apply non-destructive tree_dbh cleaning."""
    out = df.copy()
    numeric_before: dict[str, Any] = {}
    for col in NUMERIC_OUTLIER_COLUMNS:
        if col in out.columns:
            numeric_before[col] = compute_numeric_outliers(out[col])

    dbh_metrics: dict[str, Any] = {}
    if "tree_dbh" in out.columns:
        raw_dbh = pd.to_numeric(out["tree_dbh"], errors="coerce")
        non_null_dbh = raw_dbh.dropna()
        q1 = float(non_null_dbh.quantile(0.25)) if len(non_null_dbh) else np.nan
        q3 = float(non_null_dbh.quantile(0.75)) if len(non_null_dbh) else np.nan
        iqr = q3 - q1 if len(non_null_dbh) else np.nan
        iqr_lower = q1 - 1.5 * iqr if len(non_null_dbh) else np.nan
        iqr_upper = q3 + 1.5 * iqr if len(non_null_dbh) else np.nan
        mean_val = float(non_null_dbh.mean()) if len(non_null_dbh) else np.nan
        std_val = float(non_null_dbh.std(ddof=0)) if len(non_null_dbh) else 0.0

        is_neg = raw_dbh < 0
        is_zero = raw_dbh == 0
        is_nonpos = raw_dbh <= 0
        is_gt_cap = raw_dbh > dbh_upper_cap
        is_gt_100 = raw_dbh > 100
        is_iqr = (raw_dbh < iqr_lower) | (raw_dbh > iqr_upper) if len(non_null_dbh) else pd.Series(False, index=out.index)
        is_zscore = (
            ((raw_dbh - mean_val) / std_val).abs() > 3.0
            if std_val > 0
            else pd.Series(False, index=out.index)
        )

        out["flag_tree_dbh_nonpositive"] = is_nonpos.fillna(False).astype("int8")
        out["flag_tree_dbh_outlier_iqr"] = is_iqr.fillna(False).astype("int8")
        out["flag_tree_dbh_outlier_zscore"] = is_zscore.fillna(False).astype("int8")
        out["flag_tree_dbh_capped"] = is_gt_cap.fillna(False).astype("int8")

        # Non-destructive handling: physically impossible <=0 -> NaN; extreme >cap -> capped at cap
        cleaned_dbh = raw_dbh.mask(is_nonpos, np.nan).clip(upper=dbh_upper_cap)
        out["tree_dbh"] = cleaned_dbh

        clean_nn = cleaned_dbh.dropna()
        dbh_metrics = {
            "dbh_upper_cap": float(dbh_upper_cap),
            "raw_min": float(non_null_dbh.min()) if len(non_null_dbh) else np.nan,
            "raw_max": float(non_null_dbh.max()) if len(non_null_dbh) else np.nan,
            "raw_mean": round(mean_val, 4) if len(non_null_dbh) else np.nan,
            "raw_median": float(non_null_dbh.median()) if len(non_null_dbh) else np.nan,
            "raw_std": round(std_val, 4) if len(non_null_dbh) else np.nan,
            "negative_count": int(is_neg.sum()),
            "zero_count": int(is_zero.sum()),
            "nonpositive_count": int(is_nonpos.sum()),
            "gt_60_count": int((raw_dbh > 60).sum()),
            "gt_100_count": int(is_gt_100.sum()),
            "raw_iqr_stats": numeric_before["tree_dbh"],
            "clean_min": float(clean_nn.min()) if len(clean_nn) else np.nan,
            "clean_max": float(clean_nn.max()) if len(clean_nn) else np.nan,
            "clean_mean": round(float(clean_nn.mean()), 4) if len(clean_nn) else np.nan,
            "clean_median": float(clean_nn.median()) if len(clean_nn) else np.nan,
            "clean_std": round(float(clean_nn.std(ddof=0)), 4) if len(clean_nn) else np.nan,
            "clean_missing_count": int(cleaned_dbh.isna().sum()),
            "clean_iqr_stats": compute_numeric_outliers(cleaned_dbh),
        }

    numeric_after: dict[str, Any] = {}
    for col in NUMERIC_OUTLIER_COLUMNS:
        if col in out.columns:
            numeric_after[col] = compute_numeric_outliers(out[col])

    return out, {
        "numeric_outliers_before": numeric_before,
        "numeric_outliers_after": numeric_after,
        "tree_dbh_details": dbh_metrics,
    }


def _to_nullable_int_if_whole(series: pd.Series, target_dtype: str) -> pd.Series:
    """Cast a numeric/digit Series to a nullable pandas Int dtype when all non-null values are integers."""
    num = pd.to_numeric(series, errors="coerce")
    nn = num.dropna()
    if len(nn) > 0 and not (nn % 1 == 0).all():
        return num.astype("float64")
    return num.astype(target_dtype)


def correct_column_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enforce appropriate dtypes for IDs, numeric columns, binary indicators, and categoricals."""
    out = df.copy()
    binary_converted: list[str] = []

    if "OBJECTID" in out.columns:
        out["OBJECTID"] = _to_nullable_int_if_whole(out["OBJECTID"], "Int64")
    if "objectid_1" in out.columns:
        out["objectid_1"] = _to_nullable_int_if_whole(out["objectid_1"], "Int32")

    for col in ("bin", "bbl", "boro_ct", "census tract"):
        if col in out.columns:
            out[col] = _to_nullable_int_if_whole(out[col], "Int64")

    for col in ("cen_year", "tree_dbh", "zipcode", "cb_num", "cncldist", "st_assem", "st_senate"):
        if col in out.columns:
            out[col] = _to_nullable_int_if_whole(out[col], "Int16")

    for col in ("x_sp", "y_sp"):
        if col in out.columns:
            out[col] = _to_nullable_int_if_whole(out[col], "Int32")

    if "borocode" in out.columns:
        out["borocode"] = _to_nullable_int_if_whole(out["borocode"], "Int8")

    for col in ("latitude", "longitude"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    for col in out.columns:
        if col.startswith(BINARY_PREFIXES):
            col_s = out[col]
            if isinstance(col_s.dtype, pd.CategoricalDtype):
                cat_map = {
                    c: (
                        1
                        if str(c).strip().lower() in {"yes", "1", "true"}
                        else (0 if str(c).strip().lower() in {"no", "0", "false"} else np.nan)
                    )
                    for c in col_s.cat.categories
                }
                mapped = col_s.astype(object).map(cat_map)
            else:
                norm = col_s.astype("string").str.strip().str.lower()
                mapped = norm.map({"yes": 1, "1": 1, "true": 1, "no": 0, "0": 0, "false": 0})
            if mapped.isna().any():
                out[col] = mapped.astype("Int8")
            else:
                out[col] = mapped.astype("int8")
            binary_converted.append(col)

    for col in CATEGORICAL_CLEAN_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype("category")

    dtype_summary = {str(k): int(v) for k, v in out.dtypes.astype(str).value_counts().items()}
    return out, {"binary_columns_converted": binary_converted, "dtype_counts": dtype_summary}


def check_exact_duplicates(
    df: pd.DataFrame,
    drop_exact: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check full-row exact duplicates and non-ID near-duplicates after normalization."""
    out = df.copy()
    exact_count = int(out.duplicated().sum())
    dropped = 0
    if exact_count > 0 and drop_exact:
        out = out.drop_duplicates(keep="first").reset_index(drop=True)
        dropped = exact_count

    non_id_cols = [c for c in out.columns if c not in {"OBJECTID", "objectid_1"}]
    near_dup_count = int(out.duplicated(subset=non_id_cols).sum()) if non_id_cols else 0

    return out, {
        "exact_duplicates_after_normalization": exact_count,
        "exact_duplicates_dropped": dropped,
        "near_duplicates_excluding_ids": near_dup_count,
        "co_located_trees_preserved": True,
    }


def verify_target_and_flag_leakage(
    df: pd.DataFrame,
    target_col: str = "status",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate clean target labels and flag 'Unknown Dead' target-leakage rows."""
    out = df.copy()
    if target_col not in out.columns:
        raise ValueError(f"Target column {target_col!r} not found in DataFrame.")

    missing_target = int(out[target_col].isna().sum())
    if missing_target > 0:
        raise ValueError(f"Target column {target_col!r} has {missing_target} missing values.")

    observed_labels = {str(v) for v in out[target_col].unique()}
    unexpected = observed_labels - EXPECTED_STATUS_LABELS
    if unexpected:
        raise ValueError(f"Unexpected labels in {target_col!r}: {sorted(unexpected)}")

    unknown_dead_mask = pd.Series(False, index=out.index)
    if "spc_latin" in out.columns:
        unknown_dead_mask = unknown_dead_mask | (out["spc_latin"].astype(str) == "Unknown Dead")
    if "spc_common" in out.columns:
        unknown_dead_mask = unknown_dead_mask | (out["spc_common"].astype(str) == "Unknown Dead")

    out["flag_species_unknown_dead"] = unknown_dead_mask.astype("int8")

    n_unknown_dead = int(unknown_dead_mask.sum())
    dead_among = int((out.loc[unknown_dead_mask, target_col].astype(str) == "Dead").sum()) if n_unknown_dead else 0
    vc = out[target_col].value_counts()

    return out, {
        "target_missing_count": missing_target,
        "target_classes": sorted(observed_labels),
        "target_distribution": {str(k): int(v) for k, v in vc.items()},
        "unknown_dead_count": n_unknown_dead,
        "unknown_dead_status_dead_count": dead_among,
        "unknown_dead_status_dead_pct": round((dead_among / n_unknown_dead) * 100.0, 2) if n_unknown_dead else 0.0,
    }


def preprocess_tree_census(
    df: pd.DataFrame,
    *,
    dbh_upper_cap: float = DEFAULT_DBH_UPPER_CAP,
    drop_constant_cols: bool = True,
    drop_exact_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the complete deterministic preprocessing pipeline on a raw DataFrame."""
    raw_rows, raw_cols = df.shape
    raw_mem_mb = round(int(df.memory_usage(deep=True).sum()) / (1024**2), 2)
    numeric_outliers_raw = {
        col: compute_numeric_outliers(df[col])
        for col in NUMERIC_OUTLIER_COLUMNS
        if col in df.columns
    }

    work_df, sas_metrics = convert_sas_dot_placeholders(df)
    work_df, string_metrics = clean_and_normalize_strings(work_df)
    work_df, cat_metrics = reconcile_categorical_values(work_df, drop_constant_cols=drop_constant_cols)
    work_df, trunk_metrics = handle_trunk_damage(work_df)
    work_df, geo_metrics = validate_geographical_and_admin_fields(work_df)
    work_df, outlier_metrics = detect_and_handle_outliers(work_df, dbh_upper_cap=dbh_upper_cap)
    work_df, dtype_metrics = correct_column_dtypes(work_df)
    work_df, dup_metrics = check_exact_duplicates(work_df, drop_exact=drop_exact_duplicates)
    clean_df, target_metrics = verify_target_and_flag_leakage(work_df)
    del work_df
    outlier_metrics["numeric_outliers_raw"] = numeric_outliers_raw

    clean_rows, clean_cols = clean_df.shape
    clean_mem_mb = round(int(clean_df.memory_usage(deep=True).sum()) / (1024**2), 2)

    metrics = {
        "shape_before": {"rows": int(raw_rows), "cols": int(raw_cols), "memory_mb": raw_mem_mb},
        "shape_after": {"rows": int(clean_rows), "cols": int(clean_cols), "memory_mb": clean_mem_mb},
        "sas_dot_conversions": sas_metrics,
        "string_normalization": string_metrics,
        "categorical_reconciliation": cat_metrics,
        "trunk_damage": trunk_metrics,
        "geographical_and_admin": geo_metrics,
        "outliers": outlier_metrics,
        "dtypes": dtype_metrics,
        "duplicates": dup_metrics,
        "target_and_leakage": target_metrics,
    }
    return clean_df, metrics


def run_preprocessing_pipeline(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    metrics_json_path: Optional[str | Path] = None,
    connector: Optional[ViyaConnector] = None,
    optimize_memory: bool = True,
    dbh_upper_cap: float = DEFAULT_DBH_UPPER_CAP,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw census CSV via ViyaConnector, preprocess, and export cleaned CSV + metrics."""
    raw_df, load_meta = load_dataset_via_viya(
        input_csv,
        connector=connector,
        optimize_memory=optimize_memory,
    )
    if not optimize_memory:
        raw_df = optimize_memory_dtypes(raw_df)

    clean_df, metrics = preprocess_tree_census(raw_df, dbh_upper_cap=dbh_upper_cap)
    metrics["load_metadata"] = load_meta

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False)
    metrics["output_csv"] = str(out_path)
    metrics["output_file_size_mb"] = round(out_path.stat().st_size / (1024**2), 2)

    if metrics_json_path is not None:
        m_path = Path(metrics_json_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return clean_df, metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run NYC Street Tree Census 2005 deterministic preprocessing pipeline."
    )
    parser.add_argument(
        "--input",
        default="data/raw/table_NYC_STREET_TREE_CENSUS_2005.csv",
        help="Path to raw CSV dataset (read-only).",
    )
    parser.add_argument(
        "--output",
        default="data/processed/cleaned_tree_census.csv",
        help="Path to write cleaned CSV dataset.",
    )
    parser.add_argument(
        "--metrics-json",
        default="reports/preprocessing_metrics.json",
        help="Optional path to save JSON preprocessing audit metrics.",
    )
    parser.add_argument(
        "--dbh-cap",
        type=float,
        default=DEFAULT_DBH_UPPER_CAP,
        help="Upper winsorization cap (inches) for tree_dbh outliers.",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_arg_parser().parse_args()
    _, metrics = run_preprocessing_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        metrics_json_path=args.metrics_json,
        dbh_upper_cap=args.dbh_cap,
    )
    logger.info(
        "Preprocessing complete: %s -> %s (%d rows x %d cols, %.2f MB)",
        args.input,
        args.output,
        metrics["shape_after"]["rows"],
        metrics["shape_after"]["cols"],
        metrics["output_file_size_mb"],
    )


if __name__ == "__main__":
    main()
