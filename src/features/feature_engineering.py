"""Leak-free Feature Engineering and Data Transformation Pipeline for NYC Street Tree Health.

Implements Stage 4 (Feature Engineering & Data Transformation) on top of
``data/processed/cleaned_tree_census.csv`` loaded via :class:`src.data.viya_connector.ViyaConnector`.

Design guarantees:
1. **Zero Target & Split Leakage:** All stateful statistics (medians, scalers,
   top-N species/genera vocabularies, frequency encodings, borough/species
   reference stats, and coordinate centroids) are fitted strictly on the
   deterministic stratified training split (70% train / 30% test on ``status``,
   ``random_state=42``).
2. **Unknown Dead Leakage Control:** ``'Unknown Dead'`` (4,612 rows, 100% ``Dead``)
   is masked to ``'UNKNOWN'`` in ``spc_latin`` and ``spc_common`` prior to any
   text processing, genus extraction, or encoding, and ``flag_species_unknown_dead``
   plus raw identifiers (``OBJECTID``, ``objectid_1``, ``bin``, ``bbl``,
   ``address``, ``Location 1``) are excluded from the feature matrix.
3. **Honest Temporal Handling:** ``cleaned_tree_census.csv`` contains only
   ``cen_year`` (``2005``, ``2006``, ``NaN``) with no observation month/day/hour
   timestamps; no synthetic dates are fabricated.
4. **Memory & Runtime Efficiency:** Uses dictionary mapping on unique strings,
   vectorized NumPy/Pandas arithmetic, ``float32`` continuous storage, and
   ``int8`` binary/ordinal/OHE storage for 592k+ rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.data.data_understanding import load_dataset_via_viya
from src.data.viya_connector import ViyaConnector

logger = logging.getLogger(__name__)

# Deterministic split convention shared across Agents 4, 6, 7, 8
DEFAULT_TEST_SIZE = 0.30
DEFAULT_RANDOM_STATE = 42

TARGET_COLUMN = "status"
STATUS_ORDINAL_MAP: dict[str, int] = {
    "Dead": 0,
    "Poor": 1,
    "Good": 2,
    "Excellent": 3,
}
SOIL_LVL_ORDINAL_MAP: dict[str, int] = {
    "Below": 0,
    "Level": 1,
    "Above": 2,
}
DBH_GROUP_LABELS: dict[int, str] = {
    0: "Sapling (<=3 in)",
    1: "Small (4-10 in)",
    2: "Medium (11-20 in)",
    3: "Large (21-35 in)",
    4: "Veteran (>35 in)",
}

IDENTIFIER_AND_LEAKAGE_DROP_COLS: tuple[str, ...] = (
    "OBJECTID",
    "objectid_1",
    "bin",
    "bbl",
    "address",
    "Location 1",
    "flag_species_unknown_dead",
)

RAW_CATEGORICAL_AND_ADMIN_DROP_COLS: tuple[str, ...] = (
    "spc_latin",
    "spc_common",
    "trunk_dmg",
    "boroname",
    "tree_loc",
    "pit_type",
    "soil_lvl",
    "cen_year",
    "borocode",
    "zip_city",
    "nta",
    "nta_name",
    "boro_ct",
    "census tract",
    "zipcode",
    "cb_num",
    "cncldist",
    "st_assem",
    "st_senate",
)

VERT_COLS: tuple[str, ...] = ("vert_other", "vert_pgrd", "vert_tgrd", "vert_wall")
HORZ_COLS: tuple[str, ...] = ("horz_blck", "horz_grate", "horz_plant", "horz_other")
WIRE_COLS: tuple[str, ...] = ("wire_htap", "wire_prime", "wire_2nd", "wire_other")
SIDW_COLS: tuple[str, ...] = ("sidw_crack", "sidw_raise")
INF_COLS: tuple[str, ...] = (
    "inf_canopy",
    "inf_guard",
    "inf_wires",
    "inf_paving",
    "inf_outlet",
    "inf_shoes",
    "inf_lights",
    "inf_other",
)
ALL_INFRA_BINARY_COLS: tuple[str, ...] = (
    VERT_COLS + HORZ_COLS + WIRE_COLS + SIDW_COLS + INF_COLS
)

ENGLISH_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "near",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)

STREET_TYPE_CANONICAL: dict[str, str] = {
    "ST": "street",
    "STREET": "street",
    "AVE": "avenue",
    "AV": "avenue",
    "AVENUE": "avenue",
    "RD": "road",
    "ROAD": "road",
    "BLVD": "boulevard",
    "BOULEVARD": "boulevard",
    "PL": "place",
    "PLACE": "place",
    "PKWY": "parkway",
    "PARKWAY": "parkway",
    "DR": "drive",
    "DRIVE": "drive",
    "LN": "lane",
    "LANE": "lane",
    "CT": "court",
    "COURT": "court",
    "TER": "terrace",
    "TERRACE": "terrace",
    "BROADWAY": "broadway",
}

KEEP_STREET_TYPES: frozenset[str] = frozenset(
    {"street", "avenue", "road", "boulevard", "place", "parkway", "drive"}
)

# Redundant/collinear columns identified during feature selection & VIF pruning
DEFAULT_REDUNDANT_DROP_COLS: tuple[str, ...] = (
    # NY State Plane coordinates are strongly collinear with longitude/latitude (r > 0.977)
    "x_sp",
    "y_sp",
    # Duplicate missingness / complement / deterministic token flags for trunk_dmg
    # Keeping trunk_dmg_is_missing + Cavity + Torn_Bark (Trunk_Wound is the implicit non-missing reference)
    "ohe_trunk_dmg_Unknown",
    "ohe_trunk_dmg_Trunk_Wound",
    "trunk_dmg_token_count",
    "has_known_trunk_dmg",
    # Near-identical geographic validity flag (is_valid_lat_lon vs is_valid_zipcode r = 0.9960)
    "is_valid_zipcode",
    # Exact sum component duplicates against aggregate infra counts
    "general_inf_count",
    "vert_other",
    "horz_other",
    "wire_other",
    "inf_other",
    "sidw_raise",
    # Most-frequent reference categories dropped from full One-Hot groups for full rank & low VIF
    "ohe_boroname_Queens",
    "ohe_tree_loc_Front",
    "ohe_pit_type_Sidewalk_Pit",
    "ohe_address_street_type_street",
    # Borough-level constants that are exact linear combinations of ohe_boroname_*
    "boroname_freq",
    "borough_mean_dbh",
    "borough_mean_infra",
    "borough_trunk_dmg_rate",
    # Linear / near-duplicate borough DBH features (dbh_borough_ratio retained)
    "dbh_borough_delta",
    "borough_dbh_zscore",
)


def clean_text_tokens(text: Any, *, stop_words: frozenset[str] = ENGLISH_STOP_WORDS) -> list[str]:
    """Normalize text: lowercase, punctuation removal, whitespace collapse, tokenize, stop-word removal."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    raw = str(text).strip()
    if not raw or raw.lower() == "nan":
        return []
    lowered = raw.lower()
    no_punct = re.sub(r"[^\w\s]", " ", lowered)
    normalized_ws = re.sub(r"\s+", " ", no_punct).strip()
    if not normalized_ws:
        return []
    return [tok for tok in normalized_ws.split(" ") if tok and tok not in stop_words]


def normalize_text_series(
    series: pd.Series, *, stop_words: frozenset[str] = ENGLISH_STOP_WORDS
) -> tuple[pd.Series, pd.Series]:
    """Vectorized text normalization via unique-value dictionary mapping.

    Returns ``(cleaned_space_joined_series, token_count_int8_series)``.
    """
    as_str = series.astype(object)
    unique_vals = pd.unique(as_str.dropna())
    cleaned_map: dict[Any, str] = {}
    count_map: dict[Any, int] = {}

    for val in unique_vals:
        tokens = clean_text_tokens(val, stop_words=stop_words)
        cleaned_map[val] = " ".join(tokens)
        count_map[val] = len(tokens)

    cleaned = as_str.map(cleaned_map).fillna("")
    counts = as_str.map(count_map).fillna(0).astype("int8")
    return cleaned, counts


def mask_unknown_dead_species(df: pd.DataFrame) -> pd.DataFrame:
    """Mask ``'Unknown Dead'`` -> ``'UNKNOWN'`` in species fields to prevent target leakage."""
    out = df.copy()
    for col in ("spc_latin", "spc_common"):
        if col in out.columns:
            s = out[col].astype(object).fillna("UNKNOWN")
            out[col] = s.replace({"Unknown Dead": "UNKNOWN"})
    return out


def _haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Compute great-circle Haversine distance in kilometers."""
    r_km = 6371.0088
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return (2.0 * r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype("float32")


def _extract_address_features(address_series: pd.Series) -> pd.DataFrame:
    """Extract clean normalized token count, house-number indicator, and street type from address."""
    as_obj = address_series.astype(object)
    unique_vals = pd.unique(as_obj.dropna())
    tok_count_map: dict[Any, int] = {}
    has_num_map: dict[Any, int] = {}
    stype_map: dict[Any, str] = {}

    for val in unique_vals:
        tokens = clean_text_tokens(val)
        tok_count_map[val] = len(tokens)
        has_num_map[val] = int(bool(tokens) and tokens[0].isdigit())
        if not tokens:
            stype_map[val] = "missing"
        else:
            last_upper = tokens[-1].upper()
            canon = STREET_TYPE_CANONICAL.get(last_upper, "other")
            stype_map[val] = canon if canon in KEEP_STREET_TYPES else "other"

    return pd.DataFrame(
        {
            "address_token_count": as_obj.map(tok_count_map).fillna(0).astype("int8"),
            "address_has_number": as_obj.map(has_num_map).fillna(0).astype("int8"),
            "address_street_type": as_obj.map(stype_map).fillna("missing").astype(object),
        },
        index=address_series.index,
    )


def _sanitize_col_token(name: str) -> str:
    """Sanitize category string into deterministic ASCII snake_case feature suffix."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip())
    return s.strip("_") or "UNK"


def create_stratified_split_indices(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COLUMN,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic stratified train/test index arrays on ``status``."""
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found.")
    train_idx, test_idx = train_test_split(
        df.index.to_numpy(),
        test_size=test_size,
        stratify=df[target_col].astype(str),
        random_state=random_state,
    )
    return np.sort(train_idx), np.sort(test_idx)


def compute_scaling_comparison(
    X_raw_num: pd.DataFrame,
    standard_scaler: StandardScaler,
    minmax_scaler: MinMaxScaler,
) -> pd.DataFrame:
    """Compare raw, StandardScaler, and MinMaxScaler distributions across numerical columns."""
    cols = list(X_raw_num.columns)
    std_arr = standard_scaler.transform(X_raw_num.to_numpy(dtype=np.float64))
    mm_arr = minmax_scaler.transform(X_raw_num.to_numpy(dtype=np.float64))

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(cols):
        raw_vals = X_raw_num[col].to_numpy(dtype=np.float64)
        for method, arr in (("raw", raw_vals), ("StandardScaler", std_arr[:, idx]), ("MinMaxScaler", mm_arr[:, idx])):
            q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
            rows.append(
                {
                    "feature": col,
                    "scaling": method,
                    "mean": round(float(np.mean(arr)), 6),
                    "std": round(float(np.std(arr)), 6),
                    "min": round(float(np.min(arr)), 6),
                    "q25": round(float(q25), 6),
                    "median": round(float(q50), 6),
                    "q75": round(float(q75), 6),
                    "max": round(float(np.max(arr)), 6),
                }
            )
    return pd.DataFrame(rows)


def compute_vif_and_high_corr(
    X_train: pd.DataFrame,
    *,
    corr_threshold: float = 0.90,
    max_rows_for_vif: int = 100_000,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Variance Inflation Factors (VIF) and high-correlation pairs strictly on X_train."""
    numeric_df = X_train.select_dtypes(include=[np.number]).copy()
    # Drop zero-variance columns before VIF calculation
    variances = numeric_df.var(axis=0)
    active_cols = variances[variances > 1e-12].index.tolist()
    numeric_df = numeric_df[active_cols]

    if len(numeric_df) > max_rows_for_vif:
        sample_df = numeric_df.sample(n=max_rows_for_vif, random_state=random_state)
    else:
        sample_df = numeric_df

    # Correlation matrix on full train numeric frame
    corr_mat = numeric_df.corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    high_pairs: list[dict[str, Any]] = []
    for col in upper.columns:
        matches = upper.index[upper[col] >= corr_threshold].tolist()
        for row_name in matches:
            high_pairs.append(
                {
                    "feature_a": row_name,
                    "feature_b": col,
                    "abs_pearson_r": round(float(corr_mat.loc[row_name, col]), 6),
                }
            )
    high_corr_df = (
        pd.DataFrame(high_pairs).sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)
        if high_pairs
        else pd.DataFrame(columns=["feature_a", "feature_b", "abs_pearson_r"])
    )

    # Exact VIF via correlation matrix inverse when full rank (diag(R^-1) == 1/(1-R_j^2));
    # fall back to statsmodels per-column VIF only if rank-deficient.
    corr_full = sample_df.astype(np.float64).corr().to_numpy()
    eigvals = np.linalg.eigvalsh(corr_full)
    vif_rows: list[dict[str, Any]] = []

    if len(sample_df) > len(active_cols) + 2 and np.all(eigvals > 1e-10):
        inv_corr = np.linalg.inv(corr_full)
        vif_vals = np.diag(inv_corr)
        for col, vif_val in zip(active_cols, vif_vals):
            v = float(vif_val)
            vif_rows.append(
                {
                    "feature": col,
                    "vif": round(v, 4) if np.isfinite(v) else float("inf"),
                    "high_vif_gt_10": bool((not np.isfinite(v)) or v > 10.0),
                }
            )
    else:
        X_vals = sample_df.to_numpy(dtype=np.float64)
        col_means = X_vals.mean(axis=0)
        col_stds = X_vals.std(axis=0)
        col_stds[col_stds == 0.0] = 1.0
        X_z = (X_vals - col_means) / col_stds
        X_design = np.column_stack([np.ones(len(X_z), dtype=np.float64), X_z])
        for i, col in enumerate(active_cols):
            try:
                vif_val = float(variance_inflation_factor(X_design, i + 1))
            except Exception:
                vif_val = float("inf")
            vif_rows.append(
                {
                    "feature": col,
                    "vif": round(vif_val, 4) if np.isfinite(vif_val) else float("inf"),
                    "high_vif_gt_10": bool((not np.isfinite(vif_val)) or vif_val > 10.0),
                }
            )
    vif_df = pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)
    return vif_df, high_corr_df


def evaluate_train_feature_importance(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    *,
    sample_size: int = 50_000,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Evaluate mutual information and tree-based feature importance strictly on train split."""
    if len(X_train) > sample_size:
        sub_idx, _ = train_test_split(
            np.arange(len(X_train)),
            train_size=sample_size,
            stratify=y_train,
            random_state=random_state,
        )
        X_sub = X_train.iloc[sub_idx]
        y_sub = np.asarray(y_train)[sub_idx]
    else:
        X_sub = X_train
        y_sub = np.asarray(y_train)

    X_num = X_sub.to_numpy(dtype=np.float32)
    discrete_mask = np.array(
        [pd.api.types.is_integer_dtype(X_train[c]) for c in X_train.columns],
        dtype=bool,
    )
    mi_scores = mutual_info_classif(
        X_num,
        y_sub,
        discrete_features=discrete_mask,
        random_state=random_state,
    )

    et = ExtraTreesClassifier(
        n_estimators=60,
        max_depth=14,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    et.fit(X_num, y_sub)

    imp_df = pd.DataFrame(
        {
            "feature": list(X_train.columns),
            "mutual_info": np.round(mi_scores, 6),
            "extra_trees_importance": np.round(et.feature_importances_, 6),
        }
    )
    imp_df["combined_rank_score"] = (
        imp_df["mutual_info"].rank(pct=True) + imp_df["extra_trees_importance"].rank(pct=True)
    ) / 2.0
    return imp_df.sort_values("combined_rank_score", ascending=False).reset_index(drop=True)


class TreeFeaturePipeline(BaseEstimator, TransformerMixin):
    """Leak-free scikit-learn feature engineering pipeline for NYC Street Tree Health.

    Parameters
    ----------
    scaler_type:
        ``"standard"`` (default, ``StandardScaler``), ``"minmax"`` (``MinMaxScaler``),
        or ``"none"`` (unscaled continuous features).
    top_n_species:
        Number of most-frequent Latin species retained from training split before
        grouping rare species into ``"OTHER"``.
    top_n_genera:
        Number of most-frequent genera retained from training split.
    drop_redundant:
        If True (default), drops columns in ``DEFAULT_REDUNDANT_DROP_COLS`` identified
        by the multicollinearity/VIF audit.
    """

    def __init__(
        self,
        scaler_type: Literal["standard", "minmax", "none"] = "standard",
        top_n_species: int = 20,
        top_n_genera: int = 15,
        drop_redundant: bool = True,
    ) -> None:
        if scaler_type not in {"standard", "minmax", "none"}:
            raise ValueError(f"Invalid scaler_type={scaler_type!r}")
        self.scaler_type = scaler_type
        self.top_n_species = top_n_species
        self.top_n_genera = top_n_genera
        self.drop_redundant = drop_redundant

    def _compute_base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute deterministic stateless features and train-imputed derived features."""
        work = mask_unknown_dead_species(df)
        out = pd.DataFrame(index=work.index)

        # 1. Diameter imputation & ordinal diameter bins
        raw_dbh = pd.to_numeric(work["tree_dbh"], errors="coerce")
        dbh_imputed = raw_dbh.fillna(self.train_dbh_median_).astype("float32")
        out["tree_dbh"] = dbh_imputed
        # Bin edges: <=3 -> 0, (3, 10] -> 1, (10, 20] -> 2, (20, 35] -> 3, >35 -> 4
        dbh_bins = pd.cut(
            dbh_imputed,
            bins=[-np.inf, 3.0, 10.0, 20.0, 35.0, np.inf],
            labels=[0, 1, 2, 3, 4],
        ).astype("int8")
        out["tree_dbh_group"] = dbh_bins

        # 2. Cleaning/quality indicators preserved safely (excluding Unknown Dead flag!)
        for flag_col in (
            "trunk_dmg_is_missing",
            "is_valid_lat_lon",
            "is_valid_state_plane",
            "is_valid_zipcode",
            "flag_tree_dbh_nonpositive",
            "flag_tree_dbh_outlier_iqr",
            "flag_tree_dbh_outlier_zscore",
            "flag_tree_dbh_capped",
        ):
            if flag_col in work.columns:
                out[flag_col] = pd.to_numeric(work[flag_col], errors="coerce").fillna(0).astype("int8")
            else:
                out[flag_col] = np.int8(0)

        out["has_known_trunk_dmg"] = (1 - out["trunk_dmg_is_missing"]).astype("int8")

        # 3. Binary infrastructure indicators + engineered counts
        for bcol in ALL_INFRA_BINARY_COLS:
            if bcol in work.columns:
                out[bcol] = pd.to_numeric(work[bcol], errors="coerce").fillna(0).astype("int8")
            else:
                out[bcol] = np.int8(0)

        out["vert_infra_count"] = out[list(VERT_COLS)].sum(axis=1).astype("int8")
        out["horz_infra_count"] = out[list(HORZ_COLS)].sum(axis=1).astype("int8")
        out["wire_issue_count"] = out[list(WIRE_COLS)].sum(axis=1).astype("int8")
        out["sidewalk_issue_count"] = out[list(SIDW_COLS)].sum(axis=1).astype("int8")
        out["general_inf_count"] = out[list(INF_COLS)].sum(axis=1).astype("int8")
        out["infra_issue_count"] = out[list(ALL_INFRA_BINARY_COLS)].sum(axis=1).astype("int8")
        out["has_any_infra_issue"] = (out["infra_issue_count"] > 0).astype("int8")

        # 4. Ordinal encoding for genuine ordered feature: soil_lvl
        soil_s = work["soil_lvl"].astype(object) if "soil_lvl" in work.columns else pd.Series("Level", index=work.index)
        out["soil_lvl_ord"] = soil_s.map(SOIL_LVL_ORDINAL_MAP).fillna(1).astype("int8")

        # 5. Date/time feature extraction (ONLY cen_year exists; no full date/time timestamps)
        if "cen_year" in work.columns:
            cy = pd.to_numeric(work["cen_year"], errors="coerce")
            out["cen_year_is_2006"] = (cy == 2006).fillna(False).astype("int8")
            out["cen_year_is_missing"] = cy.isna().astype("int8")
        else:
            out["cen_year_is_2006"] = np.int8(0)
            out["cen_year_is_missing"] = np.int8(1)

        # 6. Geographical coordinates & train-fitted borough imputation + spatial features
        boro_s = (
            work["boroname"].astype(object).fillna("UNKNOWN")
            if "boroname" in work.columns
            else pd.Series("UNKNOWN", index=work.index)
        )
        lat_raw = pd.to_numeric(work["latitude"], errors="coerce")
        lon_raw = pd.to_numeric(work["longitude"], errors="coerce")
        lat_imp = lat_raw.fillna(boro_s.map(self.train_borough_lat_medians_)).fillna(self.train_global_lat_median_)
        lon_imp = lon_raw.fillna(boro_s.map(self.train_borough_lon_medians_)).fillna(self.train_global_lon_median_)
        out["latitude"] = lat_imp.astype("float32")
        out["longitude"] = lon_imp.astype("float32")

        if "x_sp" in work.columns and "y_sp" in work.columns:
            out["x_sp"] = pd.to_numeric(work["x_sp"], errors="coerce").fillna(self.train_global_xsp_median_).astype("float32")
            out["y_sp"] = pd.to_numeric(work["y_sp"], errors="coerce").fillna(self.train_global_ysp_median_).astype("float32")

        out["dist_nyc_centroid_km"] = _haversine_km(
            lat_imp.to_numpy(dtype=np.float64),
            lon_imp.to_numpy(dtype=np.float64),
            self.train_nyc_centroid_[0],
            self.train_nyc_centroid_[1],
        )

        boro_mean_lat = boro_s.map(self.train_borough_lat_means_).fillna(self.train_nyc_centroid_[0]).to_numpy(dtype=np.float64)
        boro_mean_lon = boro_s.map(self.train_borough_lon_means_).fillna(self.train_nyc_centroid_[1]).to_numpy(dtype=np.float64)
        out["dist_borough_centroid_km"] = _haversine_km(
            lat_imp.to_numpy(dtype=np.float64),
            lon_imp.to_numpy(dtype=np.float64),
            boro_mean_lat,
            boro_mean_lon,
        )

        # 7. Train-fitted borough-based statistics (predictor-only, zero target leakage)
        out["boroname_freq"] = boro_s.map(self.train_borough_freq_).fillna(0.0).astype("float32")
        b_mean_dbh = boro_s.map(self.train_borough_mean_dbh_).fillna(self.train_global_dbh_mean_).astype("float32")
        b_std_dbh = boro_s.map(self.train_borough_std_dbh_).fillna(self.train_global_dbh_std_).astype("float32")
        out["borough_mean_dbh"] = b_mean_dbh
        out["dbh_borough_delta"] = (dbh_imputed - b_mean_dbh).astype("float32")
        out["dbh_borough_ratio"] = (dbh_imputed / np.maximum(b_mean_dbh, 1e-3)).astype("float32")
        out["borough_dbh_zscore"] = ((dbh_imputed - b_mean_dbh) / np.maximum(b_std_dbh, 1e-3)).astype("float32")
        out["borough_mean_infra"] = boro_s.map(self.train_borough_mean_infra_).fillna(self.train_global_infra_mean_).astype("float32")
        out["borough_trunk_dmg_rate"] = boro_s.map(self.train_borough_trunk_dmg_rate_).fillna(self.train_global_trunk_dmg_rate_).astype("float32")

        # 8. Text preprocessing & species grouping (post Unknown Dead -> UNKNOWN masking)
        spc_latin_raw = work["spc_latin"].astype(object).fillna("UNKNOWN")
        spc_common_raw = work["spc_common"].astype(object).fillna("UNKNOWN")
        trunk_dmg_raw = work["trunk_dmg"].astype(object).fillna("Unknown")

        spc_latin_clean, spc_latin_tok_cnt = normalize_text_series(spc_latin_raw)
        _, spc_common_tok_cnt = normalize_text_series(spc_common_raw)
        _, trunk_dmg_tok_cnt = normalize_text_series(trunk_dmg_raw)
        out["spc_latin_token_count"] = spc_latin_tok_cnt
        out["spc_common_token_count"] = spc_common_tok_cnt
        out["trunk_dmg_token_count"] = trunk_dmg_tok_cnt
        out["spc_is_cultivar"] = (spc_latin_tok_cnt > 2).astype("int8")

        # Genus extraction from normalized spc_latin
        unique_clean_latin = pd.unique(spc_latin_clean)
        genus_map = {
            val: (val.split(" ")[0].upper() if val else "UNKNOWN")
            for val in unique_clean_latin
        }
        genus_series = spc_latin_clean.map(genus_map).fillna("UNKNOWN")

        # Frequency encodings (train-only)
        out["spc_latin_freq"] = spc_latin_raw.map(self.train_species_freq_).fillna(0.0).astype("float32")
        out["spc_genus_freq"] = genus_series.map(self.train_genus_freq_).fillna(0.0).astype("float32")

        # Species DBH ratio (non-linear comparison to typical diameter of that species)
        spc_mean_dbh = spc_latin_raw.map(self.train_species_mean_dbh_).fillna(self.train_global_dbh_mean_).astype("float32")
        out["dbh_species_ratio"] = (dbh_imputed / np.maximum(spc_mean_dbh, 1e-3)).astype("float32")

        # High-cardinality documented LabelEncoder indices (top-N + OTHER; unseen -> -1)
        spc_grouped = spc_latin_raw.where(spc_latin_raw.isin(self.train_top_species_), "OTHER")
        genus_grouped = genus_series.where(genus_series.isin(self.train_top_genera_), "OTHER")
        out["spc_latin_grouped_idx"] = spc_grouped.map(self.species_label_map_).fillna(-1).astype("int16")
        out["spc_genus_grouped_idx"] = genus_grouped.map(self.genus_label_map_).fillna(-1).astype("int16")

        # High-cardinality geographic frequency encodings (train-only)
        if "zipcode" in work.columns:
            zip_key = pd.to_numeric(work["zipcode"], errors="coerce").fillna(-1).astype("int32")
            out["zipcode_freq"] = zip_key.map(self.train_zipcode_freq_).fillna(0.0).astype("float32")
        else:
            out["zipcode_freq"] = np.float32(0.0)

        if "nta" in work.columns:
            nta_key = work["nta"].astype(object).fillna("MISSING")
            out["nta_freq"] = nta_key.map(self.train_nta_freq_).fillna(0.0).astype("float32")
        else:
            out["nta_freq"] = np.float32(0.0)

        # 9. Address text preprocessing -> clean token & street-type features (no raw address leaked)
        if "address" in work.columns:
            addr_df = _extract_address_features(work["address"])
        else:
            addr_df = pd.DataFrame(
                {
                    "address_token_count": np.zeros(len(work), dtype="int8"),
                    "address_has_number": np.zeros(len(work), dtype="int8"),
                    "address_street_type": pd.Series("missing", index=work.index, dtype=object),
                },
                index=work.index,
            )
        out["address_token_count"] = addr_df["address_token_count"]
        out["address_has_number"] = addr_df["address_has_number"]

        # 10. One-Hot Encoding (nominal low/medium-cardinality features)
        ohe_input = pd.DataFrame(
            {
                "boroname": boro_s.astype(str),
                "tree_loc": (
                    work["tree_loc"].astype(object).fillna("Unknown").astype(str)
                    if "tree_loc" in work.columns
                    else pd.Series("Unknown", index=work.index)
                ),
                "pit_type": (
                    work["pit_type"].astype(object).fillna("Unknown").astype(str)
                    if "pit_type" in work.columns
                    else pd.Series("Unknown", index=work.index)
                ),
                "trunk_dmg": trunk_dmg_raw.astype(str),
                "address_street_type": addr_df["address_street_type"].astype(str),
            },
            index=work.index,
        )
        ohe_arr = self.ohe_encoder_.transform(ohe_input)
        ohe_df = pd.DataFrame(ohe_arr, columns=self.ohe_feature_names_, index=work.index, dtype="int8")
        out = pd.concat([out, ohe_df], axis=1)

        return out

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TreeFeaturePipeline":
        """Fit all stateful imputers, vocabularies, encoders, stats, and scalers strictly on X."""
        work = mask_unknown_dead_species(X)

        # Target LabelEncoder reference (if status column present; never used to compute features)
        if TARGET_COLUMN in work.columns:
            self.target_label_encoder_ = LabelEncoder()
            self.target_label_encoder_.fit(work[TARGET_COLUMN].astype(str))
        else:
            self.target_label_encoder_ = None

        # Diameter stats
        dbh_valid = pd.to_numeric(work["tree_dbh"], errors="coerce")
        self.train_dbh_median_ = float(dbh_valid.median())
        self.train_global_dbh_mean_ = float(dbh_valid.mean())
        self.train_global_dbh_std_ = float(dbh_valid.std(ddof=0)) or 1.0
        dbh_filled = dbh_valid.fillna(self.train_dbh_median_)

        # Coordinate medians, means & NYC centroid
        lat_valid = pd.to_numeric(work["latitude"], errors="coerce")
        lon_valid = pd.to_numeric(work["longitude"], errors="coerce")
        self.train_global_lat_median_ = float(lat_valid.median())
        self.train_global_lon_median_ = float(lon_valid.median())
        self.train_nyc_centroid_ = (float(lat_valid.mean()), float(lon_valid.mean()))

        if "x_sp" in work.columns and "y_sp" in work.columns:
            self.train_global_xsp_median_ = float(pd.to_numeric(work["x_sp"], errors="coerce").median())
            self.train_global_ysp_median_ = float(pd.to_numeric(work["y_sp"], errors="coerce").median())
        else:
            self.train_global_xsp_median_ = 0.0
            self.train_global_ysp_median_ = 0.0

        boro_s = (
            work["boroname"].astype(object).fillna("UNKNOWN")
            if "boroname" in work.columns
            else pd.Series("UNKNOWN", index=work.index)
        )
        geo_tmp = pd.DataFrame({"boro": boro_s, "lat": lat_valid, "lon": lon_valid, "dbh": dbh_filled})
        self.train_borough_lat_medians_ = geo_tmp.groupby("boro")["lat"].median().dropna().to_dict()
        self.train_borough_lon_medians_ = geo_tmp.groupby("boro")["lon"].median().dropna().to_dict()
        self.train_borough_lat_means_ = geo_tmp.groupby("boro")["lat"].mean().dropna().to_dict()
        self.train_borough_lon_means_ = geo_tmp.groupby("boro")["lon"].mean().dropna().to_dict()

        # Borough-level stats (strictly on X_train predictors)
        self.train_borough_freq_ = boro_s.value_counts(normalize=True).to_dict()
        self.train_borough_mean_dbh_ = geo_tmp.groupby("boro")["dbh"].mean().to_dict()
        self.train_borough_std_dbh_ = geo_tmp.groupby("boro")["dbh"].std(ddof=0).replace(0.0, 1.0).to_dict()

        infra_total = pd.DataFrame(
            {
                c: pd.to_numeric(work[c], errors="coerce").fillna(0)
                if c in work.columns
                else 0
                for c in ALL_INFRA_BINARY_COLS
            },
            index=work.index,
        ).sum(axis=1)
        self.train_global_infra_mean_ = float(infra_total.mean())
        self.train_borough_mean_infra_ = infra_total.groupby(boro_s).mean().to_dict()

        if "trunk_dmg_is_missing" in work.columns:
            known_dmg = 1.0 - pd.to_numeric(work["trunk_dmg_is_missing"], errors="coerce").fillna(1.0)
        else:
            known_dmg = pd.Series(0.0, index=work.index)
        self.train_global_trunk_dmg_rate_ = float(known_dmg.mean())
        self.train_borough_trunk_dmg_rate_ = known_dmg.groupby(boro_s).mean().to_dict()

        # Species & genus vocabularies, frequencies, and label encodings
        spc_latin_raw = work["spc_latin"].astype(object).fillna("UNKNOWN")
        self.train_species_freq_ = spc_latin_raw.value_counts(normalize=True).to_dict()
        self.train_species_mean_dbh_ = dbh_filled.groupby(spc_latin_raw).mean().to_dict()
        self.train_top_species_ = set(spc_latin_raw.value_counts().head(self.top_n_species).index.tolist())

        spc_latin_clean, _ = normalize_text_series(spc_latin_raw)
        unique_clean = pd.unique(spc_latin_clean)
        genus_map = {val: (val.split(" ")[0].upper() if val else "UNKNOWN") for val in unique_clean}
        genus_series = spc_latin_clean.map(genus_map).fillna("UNKNOWN")
        self.train_genus_freq_ = genus_series.value_counts(normalize=True).to_dict()
        self.train_top_genera_ = set(genus_series.value_counts().head(self.top_n_genera).index.tolist())

        spc_grouped = spc_latin_raw.where(spc_latin_raw.isin(self.train_top_species_), "OTHER")
        genus_grouped = genus_series.where(genus_series.isin(self.train_top_genera_), "OTHER")

        self.species_label_encoder_ = LabelEncoder().fit(spc_grouped.astype(str))
        self.species_label_map_ = {
            cls: int(idx) for idx, cls in enumerate(self.species_label_encoder_.classes_)
        }
        self.genus_label_encoder_ = LabelEncoder().fit(genus_grouped.astype(str))
        self.genus_label_map_ = {
            cls: int(idx) for idx, cls in enumerate(self.genus_label_encoder_.classes_)
        }

        # High-cardinality geographic frequencies
        if "zipcode" in work.columns:
            zip_key = pd.to_numeric(work["zipcode"], errors="coerce").fillna(-1).astype("int32")
            zip_valid_key = zip_key[zip_key > 0]
            self.train_zipcode_freq_ = (zip_valid_key.value_counts() / len(work)).to_dict()
        else:
            self.train_zipcode_freq_ = {}

        if "nta" in work.columns:
            nta_key = work["nta"].astype(object)
            nta_valid = nta_key.dropna()
            self.train_nta_freq_ = (nta_valid.value_counts() / len(work)).to_dict()
        else:
            self.train_nta_freq_ = {}

        # OneHotEncoder fit
        addr_df = (
            _extract_address_features(work["address"])
            if "address" in work.columns
            else pd.DataFrame({"address_street_type": pd.Series("missing", index=work.index, dtype=object)})
        )
        ohe_input = pd.DataFrame(
            {
                "boroname": boro_s.astype(str),
                "tree_loc": (
                    work["tree_loc"].astype(object).fillna("Unknown").astype(str)
                    if "tree_loc" in work.columns
                    else pd.Series("Unknown", index=work.index)
                ),
                "pit_type": (
                    work["pit_type"].astype(object).fillna("Unknown").astype(str)
                    if "pit_type" in work.columns
                    else pd.Series("Unknown", index=work.index)
                ),
                "trunk_dmg": (
                    work["trunk_dmg"].astype(object).fillna("Unknown").astype(str)
                    if "trunk_dmg" in work.columns
                    else pd.Series("Unknown", index=work.index)
                ),
                "address_street_type": addr_df["address_street_type"].astype(str),
            },
            index=work.index,
        )
        self.ohe_encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.int8,
        )
        self.ohe_encoder_.fit(ohe_input)
        ohe_names: list[str] = []
        for col_name, cats in zip(ohe_input.columns, self.ohe_encoder_.categories_):
            for cat in cats:
                ohe_names.append(f"ohe_{col_name}_{_sanitize_col_token(cat)}")
        self.ohe_feature_names_ = ohe_names

        # Compute full unscaled base matrix on X_train to determine scaling columns & fit BOTH scalers
        base_df = self._compute_base_features(work)
        if self.drop_redundant:
            drop_cols = [c for c in DEFAULT_REDUNDANT_DROP_COLS if c in base_df.columns]
            base_df = base_df.drop(columns=drop_cols)

        # Scale continuous float + count/token features (keep binary 0/1 flags, OHE, ordinal, and idx ints unscaled)
        self.scaled_columns_ = [
            c
            for c in base_df.columns
            if pd.api.types.is_float_dtype(base_df[c])
            or c.endswith("_count")
        ]

        self.standard_scaler_ = StandardScaler()
        self.minmax_scaler_ = MinMaxScaler()
        if self.scaled_columns_:
            scale_arr = base_df[self.scaled_columns_].to_numpy(dtype=np.float64)
            self.standard_scaler_.fit(scale_arr)
            self.minmax_scaler_.fit(scale_arr)

        self.feature_names_in_ = list(X.columns)
        self.feature_names_out_ = list(base_df.columns)
        self.dropped_redundant_columns_ = (
            [c for c in DEFAULT_REDUNDANT_DROP_COLS if c not in self.feature_names_out_]
            if self.drop_redundant
            else []
        )
        return self

    def transform_unscaled(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform X into engineered features BEFORE numeric scaling (for comparison/audits)."""
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("TreeFeaturePipeline must be fitted before calling transform_unscaled().")
        base_df = self._compute_base_features(X)
        if self.drop_redundant:
            drop_cols = [c for c in DEFAULT_REDUNDANT_DROP_COLS if c in base_df.columns]
            base_df = base_df.drop(columns=drop_cols)
        return base_df[self.feature_names_out_]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform X into leak-free, scaled ML-ready features."""
        out = self.transform_unscaled(X).copy()
        if self.scaled_columns_ and self.scaler_type != "none":
            arr = out[self.scaled_columns_].to_numpy(dtype=np.float64)
            if self.scaler_type == "standard":
                scaled = self.standard_scaler_.transform(arr)
            else:
                scaled = self.minmax_scaler_.transform(arr)
            for idx, col in enumerate(self.scaled_columns_):
                out[col] = scaled[:, idx].astype("float32")
        return out


def build_feature_dictionary(
    pipeline: TreeFeaturePipeline,
    transformed_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    vif_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build a comprehensive column-level feature dictionary CSV."""
    imp_map = importance_df.set_index("feature").to_dict(orient="index")
    vif_map = vif_df.set_index("feature").to_dict(orient="index")
    scaled_set = set(pipeline.scaled_columns_)

    rows: list[dict[str, Any]] = []
    for col in transformed_df.columns:
        if col in {TARGET_COLUMN, "status_ord", "status_label_enc"}:
            role = "target"
            source = "status"
            desc = "Target health classification variable (excluded from X)."
        elif col == "split":
            role = "split_indicator"
            source = "stratified_split(random_state=42, test_size=0.30)"
            desc = "Deterministic train/test split indicator ('train' or 'test')."
        else:
            role = "feature"
            if col.startswith("ohe_"):
                source = "OneHotEncoder (boroname/tree_loc/pit_type/trunk_dmg/address_street_type)"
                desc = f"One-hot binary indicator for {col.replace('ohe_', '', 1)}."
            elif col in ALL_INFRA_BINARY_COLS:
                source = col
                desc = "Cleaned binary infrastructure/site condition flag (0/1)."
            elif col.endswith("_count") or col == "has_any_infra_issue":
                source = "binary infrastructure / text tokens"
                desc = "Engineered aggregate count or presence indicator."
            elif col.endswith("_freq"):
                source = col.replace("_freq", "")
                desc = "Train-fitted normalized category frequency encoding."
            elif col.endswith("_idx"):
                source = "spc_latin / genus (Unknown Dead masked -> UNKNOWN)"
                desc = "Documented LabelEncoder integer index for top-N + OTHER (tree models only)."
            elif col.startswith(("flag_", "is_valid_", "trunk_dmg_is_missing")):
                source = col
                desc = "Non-destructive data quality / missingness indicator."
            elif col.startswith("cen_year_"):
                source = "cen_year"
                desc = "Survey year indicator (dataset has cen_year only; no timestamps)."
            else:
                source = "engineered / imputed numerical"
                desc = "Domain-engineered spatial, diameter, borough-relative, or species feature."

        imp_info = imp_map.get(col, {})
        vif_info = vif_map.get(col, {})
        rows.append(
            {
                "column_name": col,
                "role": role,
                "dtype": str(transformed_df[col].dtype),
                "scaled_by": pipeline.scaler_type if (col in scaled_set and role == "feature") else "none",
                "source_fields": source,
                "vif": vif_info.get("vif", np.nan),
                "mutual_info_train": imp_info.get("mutual_info", np.nan),
                "extra_trees_importance_train": imp_info.get("extra_trees_importance", np.nan),
                "description": desc,
            }
        )
    return pd.DataFrame(rows)


def run_feature_engineering_pipeline(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    transformer_joblib_path: Optional[str | Path] = None,
    feature_dictionary_csv_path: Optional[str | Path] = None,
    metrics_json_path: Optional[str | Path] = None,
    connector: Optional[ViyaConnector] = None,
    scaler_type: Literal["standard", "minmax", "none"] = "standard",
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, TreeFeaturePipeline, dict[str, Any]]:
    """Run end-to-end leak-free feature engineering and export transformed CSV & artifacts."""
    raw_df, load_meta = load_dataset_via_viya(input_csv, connector=connector, optimize_memory=True)
    raw_df = raw_df.reset_index(drop=True)

    # Audit Unknown Dead before masking
    n_unknown_dead = int(
        (raw_df["spc_latin"].astype(str) == "Unknown Dead").sum()
    ) if "spc_latin" in raw_df.columns else 0
    n_unknown_dead_status_dead = int(
        (
            (raw_df["spc_latin"].astype(str) == "Unknown Dead")
            & (raw_df[TARGET_COLUMN].astype(str) == "Dead")
        ).sum()
    ) if ("spc_latin" in raw_df.columns and TARGET_COLUMN in raw_df.columns) else 0

    # Temporal audit (no timestamps exist beyond cen_year)
    cen_year_counts = (
        {
            ("NaN" if pd.isna(k) else str(int(k))): int(v)
            for k, v in raw_df["cen_year"].value_counts(dropna=False).items()
        }
        if "cen_year" in raw_df.columns
        else {}
    )

    # Deterministic stratified split BEFORE fitting any stateful transformation
    train_idx, test_idx = create_stratified_split_indices(
        raw_df,
        target_col=TARGET_COLUMN,
        test_size=test_size,
        random_state=random_state,
    )
    train_raw = raw_df.iloc[train_idx]
    test_raw = raw_df.iloc[test_idx]

    pipeline = TreeFeaturePipeline(scaler_type=scaler_type, drop_redundant=True)
    pipeline.fit(train_raw)

    # Scaling comparison on train numerical/count columns
    train_unscaled = pipeline.transform_unscaled(train_raw)
    scaling_cmp_df = compute_scaling_comparison(
        train_unscaled[pipeline.scaled_columns_],
        pipeline.standard_scaler_,
        pipeline.minmax_scaler_,
    )

    X_train = pipeline.transform(train_raw)
    X_test = pipeline.transform(test_raw)

    # Reassemble full transformed dataset in original row order with split & target metadata
    X_full = pd.concat([X_train, X_test], axis=0).sort_index()
    split_series = pd.Series("test", index=raw_df.index, dtype="object")
    split_series.iloc[train_idx] = "train"

    status_series = raw_df[TARGET_COLUMN].astype(str)
    status_ord_series = status_series.map(STATUS_ORDINAL_MAP).astype("int8")
    status_label_series = pd.Series(
        pipeline.target_label_encoder_.transform(status_series),
        index=raw_df.index,
        dtype="int8",
    )

    transformed_df = X_full.copy()
    transformed_df["status"] = status_series
    transformed_df["status_ord"] = status_ord_series
    transformed_df["status_label_enc"] = status_label_series
    transformed_df["split"] = split_series

    # Multicollinearity (VIF & correlation) and feature importance strictly on train split
    vif_df, high_corr_df = compute_vif_and_high_corr(X_train)
    importance_df = evaluate_train_feature_importance(X_train, status_ord_series.iloc[train_idx])

    # Export artifacts
    out_csv_path = Path(output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    transformed_df.to_csv(out_csv_path, index=False)

    if transformer_joblib_path is not None:
        jb_path = Path(transformer_joblib_path)
        jb_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, jb_path)

    feat_dict_df = build_feature_dictionary(pipeline, transformed_df, importance_df, vif_df)
    if feature_dictionary_csv_path is not None:
        fd_path = Path(feature_dictionary_csv_path)
        fd_path.parent.mkdir(parents=True, exist_ok=True)
        feat_dict_df.to_csv(fd_path, index=False)

    # Leakage verification assertions
    leaked_cols = [c for c in IDENTIFIER_AND_LEAKAGE_DROP_COLS if c in X_train.columns]
    if leaked_cols:
        raise RuntimeError(f"Leakage columns present in X_train: {leaked_cols}")

    metrics: dict[str, Any] = {
        "load_metadata": load_meta,
        "input_shape": {"rows": int(raw_df.shape[0]), "cols": int(raw_df.shape[1])},
        "output_shape": {"rows": int(transformed_df.shape[0]), "cols": int(transformed_df.shape[1])},
        "n_model_features": int(X_train.shape[1]),
        "n_scaled_features": int(len(pipeline.scaled_columns_)),
        "scaler_type": scaler_type,
        "split": {
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "test_size": test_size,
            "random_state": random_state,
            "train_status_dist": {str(k): int(v) for k, v in status_series.iloc[train_idx].value_counts().items()},
            "test_status_dist": {str(k): int(v) for k, v in status_series.iloc[test_idx].value_counts().items()},
        },
        "unknown_dead_leakage_audit": {
            "unknown_dead_rows_before_mask": n_unknown_dead,
            "unknown_dead_status_dead_rows": n_unknown_dead_status_dead,
            "masked_to": "UNKNOWN",
            "flag_species_unknown_dead_dropped": "flag_species_unknown_dead" not in X_train.columns,
            "identifiers_dropped": list(IDENTIFIER_AND_LEAKAGE_DROP_COLS),
        },
        "temporal_audit": {
            "cen_year_distribution": cen_year_counts,
            "has_full_timestamps": False,
            "note": "Dataset contains only cen_year (2005, 2006, NaN); no observation month/day/hour timestamps exist.",
        },
        "species_coverage_train": {
            "top_n_species": pipeline.top_n_species,
            "top_n_genera": pipeline.top_n_genera,
            "top_species_pct": round(
                float(
                    mask_unknown_dead_species(train_raw)["spc_latin"]
                    .fillna("UNKNOWN")
                    .isin(pipeline.train_top_species_)
                    .mean()
                    * 100.0
                ),
                2,
            ),
        },
        "dropped_redundant_columns": pipeline.dropped_redundant_columns_,
        "vif_summary": {
            "max_finite_vif": round(float(vif_df.loc[np.isfinite(vif_df["vif"]), "vif"].max()), 4)
            if np.isfinite(vif_df["vif"]).any()
            else None,
            "n_infinite_vif": int((~np.isfinite(vif_df["vif"])).sum()),
            "n_vif_gt_10": int(vif_df["high_vif_gt_10"].sum()),
            "top10_vif": vif_df.head(10).to_dict(orient="records"),
        },
        "high_corr_pairs_gt_0_90": high_corr_df.to_dict(orient="records"),
        "top15_features_by_importance": importance_df.head(15).to_dict(orient="records"),
        "scaling_comparison": scaling_cmp_df.to_dict(orient="records"),
        "output_csv": str(out_csv_path),
        "output_file_size_mb": round(out_csv_path.stat().st_size / (1024**2), 2),
        "output_memory_mb": round(int(transformed_df.memory_usage(deep=True).sum()) / (1024**2), 2),
    }

    if metrics_json_path is not None:
        m_path = Path(metrics_json_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return transformed_df, pipeline, metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run NYC Street Tree Census 2005 leak-free feature engineering pipeline."
    )
    parser.add_argument(
        "--input",
        default="data/processed/cleaned_tree_census.csv",
        help="Path to cleaned CSV dataset (read-only).",
    )
    parser.add_argument(
        "--output",
        default="data/processed/transformed_dataset.csv",
        help="Path to export transformed CSV dataset.",
    )
    parser.add_argument(
        "--transformer",
        default="data/processed/feature_transformer.joblib",
        help="Path to save fitted TreeFeaturePipeline joblib.",
    )
    parser.add_argument(
        "--feature-dict",
        default="reports/feature_dictionary.csv",
        help="Path to write feature dictionary CSV.",
    )
    parser.add_argument(
        "--metrics-json",
        default=None,
        help="Optional path to write feature engineering audit JSON.",
    )
    parser.add_argument(
        "--scaler",
        choices=["standard", "minmax", "none"],
        default="standard",
        help="Scaling mode for continuous/count features.",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _build_arg_parser().parse_args()
    _, _, metrics = run_feature_engineering_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        transformer_joblib_path=args.transformer,
        feature_dictionary_csv_path=args.feature_dict,
        metrics_json_path=args.metrics_json,
        scaler_type=args.scaler,
    )
    logger.info(
        "Feature engineering complete: %s -> %s (%d rows x %d cols, %d features, %.2f MB)",
        args.input,
        args.output,
        metrics["output_shape"]["rows"],
        metrics["output_shape"]["cols"],
        metrics["n_model_features"],
        metrics["output_file_size_mb"],
    )


if __name__ == "__main__":
    main()
