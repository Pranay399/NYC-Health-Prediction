"""Data understanding and data quality profiling for the 2005 NYC Street Tree Census.

Provides memory-efficient loading through :class:`src.data.viya_connector.ViyaConnector`,
semantic column classification, automated data dictionary generation, and
comprehensive data quality auditing (missingness, SAS dot placeholders, BOM/whitespace
artifacts, duplicate checks, coordinate/diameter validity, IQR/Z-score outliers,
target distribution, and leakage/identifier detection).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.viya_connector import ViyaConnector

logger = logging.getLogger(__name__)

# Standard NYC bounding box (WGS84 lat/lon and NAD83 NY State Plane Long Island ft)
NYC_LAT_MIN = 40.47
NYC_LAT_MAX = 40.95
NYC_LON_MIN = -74.27
NYC_LON_MAX = -73.68
NYC_X_SP_MIN = 910_000.0
NYC_X_SP_MAX = 1_070_000.0
NYC_Y_SP_MIN = 115_000.0
NYC_Y_SP_MAX = 275_000.0
NYC_ZIP_MIN = 10001
NYC_ZIP_MAX = 11697

EXPECTED_STATUS_LABELS = {"Excellent", "Good", "Poor", "Dead"}
EXPECTED_BORONAMES = {"Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"}

IDENTIFIER_COLUMNS = {"OBJECTID", "objectid_1", "bin", "bbl", "tree_id"}
GEOGRAPHICAL_COLUMNS = {
    "zipcode",
    "zip_city",
    "cb_num",
    "borocode",
    "boroname",
    "cncldist",
    "st_assem",
    "st_senate",
    "nta",
    "nta_name",
    "boro_ct",
    "state",
    "latitude",
    "longitude",
    "x_sp",
    "y_sp",
    "census tract",
    "Location 1",
}
TEXT_COLUMNS = {"address"}
NUMERICAL_COLUMNS = {"cen_year", "tree_dbh"}
CATEGORICAL_COLUMNS = {
    "tree_loc",
    "pit_type",
    "soil_lvl",
    "status",
    "spc_latin",
    "spc_common",
    "trunk_dmg",
}
BINARY_PREFIXES = ("vert_", "horz_", "sidw_", "wire_", "inf_")


def optimize_memory_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns and convert low-cardinality strings to category.

    Preserves exact values (including whitespace and sentinel strings) while
    substantially reducing in-memory footprint for ~592k-row datasets.
    """
    optimized = df.copy()
    n_rows = len(optimized)

    for col in optimized.columns:
        series = optimized[col]
        if pd.api.types.is_integer_dtype(series):
            optimized[col] = pd.to_numeric(series, downcast="integer")
        elif pd.api.types.is_float_dtype(series):
            # Keep coordinate floats in float64 to avoid collapsing sub-meter GPS precision
            if col not in {"latitude", "longitude"}:
                optimized[col] = pd.to_numeric(series, downcast="float")
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            if n_rows > 0:
                nunique = series.nunique(dropna=True)
                # Convert low-cardinality string columns to category without mutating values
                if nunique <= 500 or (nunique / n_rows) <= 0.05:
                    optimized[col] = series.astype("category")

    return optimized


def load_dataset_via_viya(
    file_path: str | Path,
    connector: Optional[ViyaConnector] = None,
    optimize_memory: bool = True,
    table_name: str = "nyc_street_trees_2005",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the dataset via ViyaConnector and capture memory footprint metrics.

    Returns ``(df, load_metadata)``.
    """
    own_connector = connector is None
    conn = connector or ViyaConnector()
    if not conn.is_connected:
        conn.connect()

    try:
        raw_df = conn.load_csv(
            file_path,
            table_name=table_name,
            low_memory=False,
        )
        raw_mem_bytes = int(raw_df.memory_usage(deep=True).sum())

        if optimize_memory:
            df = optimize_memory_dtypes(raw_df)
            opt_mem_bytes = int(df.memory_usage(deep=True).sum())
        else:
            df = raw_df
            opt_mem_bytes = raw_mem_bytes

        metadata = {
            "file_path": str(file_path),
            "backend": conn.backend,
            "n_rows": int(df.shape[0]),
            "n_cols": int(df.shape[1]),
            "raw_memory_mb": round(raw_mem_bytes / (1024**2), 2),
            "optimized_memory_mb": round(opt_mem_bytes / (1024**2), 2),
            "memory_reduction_pct": (
                round((1.0 - opt_mem_bytes / raw_mem_bytes) * 100.0, 2)
                if raw_mem_bytes > 0
                else 0.0
            ),
        }
        return df, metadata
    finally:
        if own_connector:
            conn.close()


def classify_column_semantic(series: pd.Series, col_name: str) -> str:
    """Classify a column into one of six semantic categories.

    Categories:
    - ``identifier/potential leakage``
    - ``geographical``
    - ``binary``
    - ``categorical``
    - ``numerical``
    - ``text``
    """
    if col_name in IDENTIFIER_COLUMNS or col_name.lower().endswith("_id"):
        return "identifier/potential leakage"
    if col_name in GEOGRAPHICAL_COLUMNS:
        return "geographical"
    if col_name in TEXT_COLUMNS:
        return "text"
    if col_name in NUMERICAL_COLUMNS:
        return "numerical"
    if col_name in CATEGORICAL_COLUMNS:
        return "categorical"
    if col_name.startswith(BINARY_PREFIXES):
        return "binary"

    # General fallback heuristics for unseen / synthetic columns
    lower_name = col_name.lower()
    if any(tok in lower_name for tok in ("lat", "lon", "zip", "boro", "geo", "coord")):
        return "geographical"

    non_null = series.dropna()
    nunique = non_null.nunique()

    if pd.api.types.is_bool_dtype(series):
        return "binary"
    if nunique <= 2 and nunique > 0:
        vals = {str(v).strip().lower() for v in non_null.unique()}
        if vals <= {"yes", "no", "true", "false", "0", "1", "y", "n"}:
            return "binary"

    if pd.api.types.is_numeric_dtype(series):
        if len(series) > 0 and nunique == len(series) and "id" in lower_name:
            return "identifier/potential leakage"
        return "numerical"

    if len(series) > 0 and (nunique <= 500 or (nunique / max(len(series), 1)) <= 0.05):
        return "categorical"
    return "text"


def profile_structure(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural summary of the DataFrame (rows, cols, memory, types)."""
    mem_bytes = int(df.memory_usage(deep=True).sum())
    semantic_counts: dict[str, int] = {}
    for col in df.columns:
        cat = classify_column_semantic(df[col], col)
        semantic_counts[cat] = semantic_counts.get(cat, 0) + 1

    dtype_counts = {str(k): int(v) for k, v in df.dtypes.astype(str).value_counts().items()}
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "memory_bytes": mem_bytes,
        "memory_mb": round(mem_bytes / (1024**2), 2),
        "dtype_counts": dtype_counts,
        "semantic_category_counts": semantic_counts,
    }


def _string_series(series: pd.Series) -> pd.Series:
    """Return non-null values cast cleanly to string without turning NaN into 'nan'."""
    return series.dropna().astype(str)


def compute_numeric_outliers(series: pd.Series) -> dict[str, Any]:
    """Compute IQR (1.5x) and Z-score (|z| > 3) outlier counts for a numeric Series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    n = len(clean)
    if n == 0:
        return {
            "iqr_outlier_count": 0,
            "iqr_outlier_pct": 0.0,
            "iqr_lower": np.nan,
            "iqr_upper": np.nan,
            "zscore_outlier_count": 0,
            "zscore_outlier_pct": 0.0,
        }

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_count = int(((clean < lower) | (clean > upper)).sum())

    std = float(clean.std(ddof=0))
    if std > 0:
        z_scores = (clean - float(clean.mean())) / std
        z_count = int((z_scores.abs() > 3.0).sum())
    else:
        z_count = 0

    return {
        "iqr_outlier_count": iqr_count,
        "iqr_outlier_pct": round((iqr_count / n) * 100.0, 4),
        "iqr_lower": round(lower, 4),
        "iqr_upper": round(upper, 4),
        "zscore_outlier_count": z_count,
        "zscore_outlier_pct": round((z_count / n) * 100.0, 4),
    }


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Build a comprehensive column-level data dictionary DataFrame."""
    n_rows = len(df)
    records: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        semantic = classify_column_semantic(series, col)
        missing_count = int(series.isna().sum())
        non_null_count = int(n_rows - missing_count)
        missing_pct = round((missing_count / n_rows) * 100.0, 4) if n_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        samples = [repr(v) if isinstance(v, str) else str(v) for v in series.dropna().head(3).tolist()]
        sample_values = "; ".join(samples)

        num_min = num_max = num_mean = num_median = np.nan
        if pd.api.types.is_numeric_dtype(series) and non_null_count > 0:
            numeric_vals = pd.to_numeric(series, errors="coerce").dropna()
            if len(numeric_vals) > 0:
                num_min = round(float(numeric_vals.min()), 6)
                num_max = round(float(numeric_vals.max()), 6)
                num_mean = round(float(numeric_vals.mean()), 6)
                num_median = round(float(numeric_vals.median()), 6)

        records.append(
            {
                "column_name": col,
                "dtype": str(series.dtype),
                "semantic_category": semantic,
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
                "sample_values": sample_values,
                "numeric_min": num_min,
                "numeric_max": num_max,
                "numeric_mean": num_mean,
                "numeric_median": num_median,
            }
        )

    return pd.DataFrame(records)


def _check_column_invalid_values(df: pd.DataFrame, col: str) -> tuple[int, str]:
    """Return (invalid_count, note) for domain-specific invalid/suspicious values."""
    series = df[col]
    if col == "cen_year":
        bad = int(((series <= 0) | (~series.isin([2005, 2006]))).sum())
        return bad, "cen_year == 0 or outside {2005, 2006}" if bad else ""
    if col == "tree_dbh":
        neg = int((series < 0).sum())
        zero = int((series == 0).sum())
        gt60 = int((series > 60).sum())
        bad = neg + zero + gt60
        notes = []
        if neg:
            notes.append(f"negative={neg}")
        if zero:
            notes.append(f"zero={zero}")
        if gt60:
            notes.append(f">60in={gt60}")
        return bad, "; ".join(notes)
    if col == "latitude":
        bad = int(((series < NYC_LAT_MIN) | (series > NYC_LAT_MAX)).sum())
        return bad, f"outside [{NYC_LAT_MIN}, {NYC_LAT_MAX}] (includes 0.0)" if bad else ""
    if col == "longitude":
        bad = int(((series < NYC_LON_MIN) | (series > NYC_LON_MAX)).sum())
        return bad, f"outside [{NYC_LON_MIN}, {NYC_LON_MAX}] (includes 0.0)" if bad else ""
    if col == "x_sp":
        bad = int(((series < NYC_X_SP_MIN) | (series > NYC_X_SP_MAX)).sum())
        return bad, f"outside [{int(NYC_X_SP_MIN)}, {int(NYC_X_SP_MAX)}] (includes 0)" if bad else ""
    if col == "y_sp":
        bad = int(((series < NYC_Y_SP_MIN) | (series > NYC_Y_SP_MAX)).sum())
        return bad, f"outside [{int(NYC_Y_SP_MIN)}, {int(NYC_Y_SP_MAX)}] (includes 0)" if bad else ""
    if col == "Location 1":
        s = _string_series(series)
        bad = int((s.str.strip() == "(0, 0)").sum())
        return bad, "placeholder '(0, 0)' coordinates" if bad else ""
    if col == "zipcode":
        bad = int(((series < NYC_ZIP_MIN) | (series > NYC_ZIP_MAX)).sum())
        return bad, f"outside NYC range [{NYC_ZIP_MIN}, {NYC_ZIP_MAX}] (includes 0)" if bad else ""
    if col in {"cb_num", "cncldist", "st_assem", "st_senate"}:
        bad = int((series <= 0).sum())
        return bad, f"zero/non-positive administrative code ({bad})" if bad else ""
    if col == "boroname":
        s = _string_series(series).str.strip()
        bad = int((~s.isin(EXPECTED_BORONAMES)).sum())
        return bad, "numeric code '5' used instead of 'Staten Island'" if bad else ""
    if col == "status":
        s = _string_series(series).str.strip()
        bad = int((~s.isin(EXPECTED_STATUS_LABELS)).sum())
        return bad, "unexpected target label" if bad else ""
    if col in {"spc_latin", "spc_common"}:
        s = _string_series(series).str.strip()
        bad = int((s == "Unknown Dead").sum())
        return bad, "species='Unknown Dead' leaks dead status" if bad else ""
    if col == "state":
        if series.nunique(dropna=True) <= 1:
            return 0, "constant single-value column"
    return 0, ""


def audit_data_quality(
    df: pd.DataFrame,
    target_col: str = "status",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run comprehensive data quality checks and return (quality_df, findings_dict)."""
    n_rows, n_cols = df.shape
    quality_rows: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        semantic = classify_column_semantic(series, col)
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / n_rows) * 100.0, 4) if n_rows > 0 else 0.0
        is_constant = bool(series.nunique(dropna=True) <= 1)

        sas_dot_count = 0
        blank_ws_count = 0
        lead_trail_ws_count = 0
        bom_quote_count = 0
        case_variant_count = 0

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
            s = _string_series(series)
            stripped = s.str.strip()
            sas_dot_count = int((stripped == ".").sum())
            blank_ws_count = int((stripped == "").sum())
            lead_trail_ws_count = int((s != stripped).sum())
            bom_quote_count = int((s.str.contains("\ufeff", regex=False) | s.str.contains('"', regex=False)).sum())
            # Case variants only meaningful for non-pure-numeric text/categorical columns
            if semantic in {"categorical", "text", "binary", "geographical"}:
                case_variant_count = int(stripped.nunique() - stripped.str.lower().nunique())

        if pd.api.types.is_numeric_dtype(series):
            outliers = compute_numeric_outliers(series)
        else:
            outliers = {
                "iqr_outlier_count": 0,
                "iqr_outlier_pct": 0.0,
                "zscore_outlier_count": 0,
                "zscore_outlier_pct": 0.0,
            }

        invalid_count, invalid_note = _check_column_invalid_values(df, col)

        leakage_flag = ""
        if col in IDENTIFIER_COLUMNS or col.lower().endswith("_id"):
            leakage_flag = "identifier"
        elif col in {"spc_latin", "spc_common"} and (
            _string_series(series).str.strip() == "Unknown Dead"
        ).any():
            leakage_flag = "potential_target_leakage"
        elif col == target_col:
            leakage_flag = "target"

        action_parts: list[str] = []
        if leakage_flag == "identifier":
            action_parts.append("Exclude from model features (ID)")
        if leakage_flag == "potential_target_leakage":
            action_parts.append("Handle/group 'Unknown Dead' to prevent leakage")
        if is_constant:
            action_parts.append("Drop constant column")
        if sas_dot_count > 0:
            action_parts.append("Convert '.' placeholders to NaN")
        if lead_trail_ws_count > 0 or bom_quote_count > 0:
            action_parts.append("Strip whitespace/BOM artifacts")
        if missing_pct > 50.0:
            action_parts.append("High missingness: recode NaN meaning or drop")
        elif missing_count > 0:
            action_parts.append("Impute or flag missing values")
        if invalid_count > 0:
            action_parts.append("Clean/flag sentinel or out-of-bounds values")
        if not action_parts:
            action_parts.append("Retain / standard encoding")

        quality_rows.append(
            {
                "column_name": col,
                "semantic_category": semantic,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "disguised_missing_dot_count": sas_dot_count,
                "blank_whitespace_count": blank_ws_count,
                "leading_trailing_ws_count": lead_trail_ws_count,
                "bom_or_quote_artifact_count": bom_quote_count,
                "case_variant_count": case_variant_count,
                "is_constant": is_constant,
                "iqr_outlier_count": outliers["iqr_outlier_count"],
                "iqr_outlier_pct": outliers["iqr_outlier_pct"],
                "zscore_outlier_count": outliers["zscore_outlier_count"],
                "zscore_outlier_pct": outliers["zscore_outlier_pct"],
                "invalid_value_count": invalid_count,
                "invalid_value_notes": invalid_note,
                "leakage_or_id_flag": leakage_flag,
                "recommended_action": "; ".join(action_parts),
            }
        )

    quality_df = pd.DataFrame(quality_rows)

    # Duplicate checks
    exact_duplicates = int(df.duplicated().sum())
    feature_cols_no_ids = [c for c in df.columns if c not in {"OBJECTID", "objectid_1"}]
    near_duplicates_no_ids = (
        int(df.duplicated(subset=feature_cols_no_ids).sum())
        if feature_cols_no_ids
        else 0
    )

    id_checks: dict[str, Any] = {}
    if "OBJECTID" in df.columns:
        raw_oid = df["OBJECTID"].astype(str)
        clean_oid = (
            raw_oid.str.replace("\ufeff", "", regex=False)
            .str.replace('"', "", regex=False)
            .str.strip()
        )
        id_checks["OBJECTID_raw_unique"] = int(df["OBJECTID"].nunique(dropna=True))
        id_checks["OBJECTID_cleaned_unique"] = int(clean_oid.nunique(dropna=True))
        id_checks["OBJECTID_bom_rows"] = int(raw_oid.str.contains("\ufeff", regex=False).sum())
    if "objectid_1" in df.columns:
        id_checks["objectid_1_unique"] = int(df["objectid_1"].nunique(dropna=True))

    # Target distribution
    target_dist: dict[str, Any] = {}
    if target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False)
        target_dist = {
            "missing_count": int(df[target_col].isna().sum()),
            "counts": {("NaN" if pd.isna(k) else str(k)): int(v) for k, v in vc.items()},
            "percentages": {
                ("NaN" if pd.isna(k) else str(k)): round((int(v) / n_rows) * 100.0, 4)
                if n_rows > 0
                else 0.0
                for k, v in vc.items()
            },
        }

    # Detailed domain checks
    domain_findings: dict[str, Any] = {}
    if "cen_year" in df.columns:
        domain_findings["cen_year_counts"] = {
            str(k): int(v) for k, v in df["cen_year"].value_counts(dropna=False).items()
        }
    if "tree_dbh" in df.columns:
        dbh = pd.to_numeric(df["tree_dbh"], errors="coerce")
        domain_findings["tree_dbh_summary"] = {
            "min": float(dbh.min()),
            "max": float(dbh.max()),
            "median": float(dbh.median()),
            "mean": round(float(dbh.mean()), 4),
            "negative_count": int((dbh < 0).sum()),
            "zero_count": int((dbh == 0).sum()),
            "gt_60_count": int((dbh > 60).sum()),
            "gt_100_count": int((dbh > 100).sum()),
        }
    if {"latitude", "longitude"}.issubset(df.columns):
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        domain_findings["coordinate_summary"] = {
            "lat_zero_count": int((lat == 0).sum()),
            "lon_zero_count": int((lon == 0).sum()),
            "lat_out_of_nyc_bounds": int(((lat < NYC_LAT_MIN) | (lat > NYC_LAT_MAX)).sum()),
            "lon_out_of_nyc_bounds": int(((lon < NYC_LON_MIN) | (lon > NYC_LON_MAX)).sum()),
        }
    if {"x_sp", "y_sp"}.issubset(df.columns):
        domain_findings["state_plane_summary"] = {
            "x_sp_zero_count": int((df["x_sp"] == 0).sum()),
            "y_sp_zero_count": int((df["y_sp"] == 0).sum()),
        }
    if {"spc_latin", target_col}.issubset(df.columns):
        mask = df["spc_latin"].astype(str).str.strip() == "Unknown Dead"
        n_unknown_dead = int(mask.sum())
        dead_among_unknown_dead = int((df.loc[mask, target_col].astype(str).str.strip() == "Dead").sum())
        domain_findings["unknown_dead_leakage"] = {
            "count": n_unknown_dead,
            "status_dead_count": dead_among_unknown_dead,
            "status_dead_pct": round((dead_among_unknown_dead / n_unknown_dead) * 100.0, 2)
            if n_unknown_dead > 0
            else 0.0,
        }
    if "boroname" in df.columns:
        domain_findings["boroname_counts"] = {
            str(k): int(v) for k, v in df["boroname"].value_counts(dropna=False).items()
        }

    findings = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "exact_duplicate_rows": exact_duplicates,
        "near_duplicate_rows_excluding_ids": near_duplicates_no_ids,
        "id_checks": id_checks,
        "target_distribution": target_dist,
        "domain_findings": domain_findings,
    }
    return quality_df, findings


def run_data_understanding_pipeline(
    csv_path: str | Path,
    reports_dir: str | Path = "reports",
    connector: Optional[ViyaConnector] = None,
    optimize_memory: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end data understanding and export CSV reports.

    Writes ``data_dictionary.csv`` and ``data_quality_report.csv`` into
    ``reports_dir`` and returns a summary dictionary with all computed metrics.
    """
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, load_meta = load_dataset_via_viya(
        csv_path,
        connector=connector,
        optimize_memory=optimize_memory,
    )
    structure = profile_structure(df)
    data_dict_df = build_data_dictionary(df)
    quality_df, findings = audit_data_quality(df)

    dict_path = out_dir / "data_dictionary.csv"
    quality_path = out_dir / "data_quality_report.csv"
    data_dict_df.to_csv(dict_path, index=False)
    quality_df.to_csv(quality_path, index=False)

    return {
        "load_metadata": load_meta,
        "structure": structure,
        "findings": findings,
        "data_dictionary_path": str(dict_path),
        "data_quality_report_path": str(quality_path),
        "data_dictionary": data_dict_df,
        "data_quality_report": quality_df,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    default_csv = Path("data/raw/table_NYC_STREET_TREE_CENSUS_2005.csv")
    result = run_data_understanding_pipeline(default_csv, reports_dir="reports")
    print("Load metadata:", result["load_metadata"])
    print("Findings:", result["findings"])
