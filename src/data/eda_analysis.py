"""Exploratory Data Analysis (EDA) module for the 2005 NYC Street Tree Census.

Reads the cleaned census dataset (``data/processed/cleaned_tree_census.csv``) via
:class:`src.data.viya_connector.ViyaConnector` without mutating raw or processed
data files, computes univariate, bivariate, multivariate, and spatial summaries,
and produces publication-quality PNG visualizations in
``reports/eda_visualizations/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.data_understanding import optimize_memory_dtypes
from src.data.viya_connector import ViyaConnector

logger = logging.getLogger(__name__)

STATUS_ORDER: tuple[str, ...] = ("Excellent", "Good", "Poor", "Dead")
STATUS_COLORS: dict[str, str] = {
    "Excellent": "#1b7837",
    "Good": "#5aae61",
    "Poor": "#e08214",
    "Dead": "#b2182b",
}

UNIVARIATE_NUMERIC_COLS: tuple[str, ...] = (
    "tree_dbh",
    "latitude",
    "longitude",
    "x_sp",
    "y_sp",
    "cen_year",
    "zipcode",
    "cb_num",
    "cncldist",
    "st_assem",
    "st_senate",
)

DBH_BIN_EDGES: tuple[float, ...] = (0.0, 4.0, 10.0, 20.0, 35.0, 60.0)
DBH_BIN_LABELS: tuple[str, ...] = (
    "1-4 in (Sapling)",
    "5-10 in (Young)",
    "11-20 in (Mature)",
    "21-35 in (Large)",
    "36-60 in (Veteran)",
)

INFRASTRUCTURE_GROUPS: dict[str, tuple[str, ...]] = {
    "vert": ("vert_other", "vert_pgrd", "vert_tgrd", "vert_wall"),
    "horz": ("horz_blck", "horz_grate", "horz_plant", "horz_other"),
    "sidw": ("sidw_crack", "sidw_raise"),
    "wire": ("wire_htap", "wire_prime", "wire_2nd", "wire_other"),
    "inf": (
        "inf_canopy",
        "inf_guard",
        "inf_wires",
        "inf_paving",
        "inf_outlet",
        "inf_shoes",
        "inf_lights",
        "inf_other",
    ),
}

ALL_INFRASTRUCTURE_COLS: tuple[str, ...] = tuple(
    col for cols in INFRASTRUCTURE_GROUPS.values() for col in cols
)

CORRELATION_BASE_COLS: tuple[str, ...] = (
    "tree_dbh",
    "latitude",
    "longitude",
    "x_sp",
    "y_sp",
    "trunk_dmg_is_missing",
    "flag_tree_dbh_nonpositive",
    "sidw_crack",
    "sidw_raise",
    "inf_paving",
    "inf_guard",
    "inf_canopy",
    "inf_wires",
    "inf_other",
    "horz_blck",
    "horz_grate",
    "horz_plant",
    "vert_wall",
    "vert_pgrd",
    "vert_tgrd",
    "wire_prime",
    "wire_2nd",
)


def load_cleaned_census(
    csv_path: str | Path,
    *,
    connector: Optional[ViyaConnector] = None,
    optimize_memory: bool = True,
) -> pd.DataFrame:
    """Load the cleaned NYC tree census CSV using ``ViyaConnector``."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")

    owns_connector = connector is None
    active_conn = connector or ViyaConnector()
    if not active_conn.is_connected:
        active_conn.connect()

    try:
        df = active_conn.load_csv(
            path,
            table_name="cleaned_tree_census",
            low_memory=False,
        )
    finally:
        if owns_connector:
            active_conn.close()

    if optimize_memory:
        df = optimize_memory_dtypes(df)
    return df


def _present_status_order(df: pd.DataFrame, status_col: str = "status") -> list[str]:
    """Return status labels present in ``df`` ordered canonically."""
    present = set(df[status_col].dropna().astype(str).unique())
    ordered = [s for s in STATUS_ORDER if s in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def compute_univariate_numeric_summary(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compute mean, median, mode, min, max, variance, std, quartiles, and skewness."""
    target_cols = [c for c in (columns or UNIVARIATE_NUMERIC_COLS) if c in df.columns]
    rows: list[dict[str, Any]] = []

    for col in target_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        n_total = len(df)
        n_valid = len(series)
        n_missing = n_total - n_valid

        if n_valid == 0:
            rows.append(
                {
                    "column": col,
                    "count": 0,
                    "missing_count": n_missing,
                    "missing_pct": round((n_missing / n_total) * 100.0, 4) if n_total else 0.0,
                    "mean": np.nan,
                    "median": np.nan,
                    "mode": np.nan,
                    "min": np.nan,
                    "q1": np.nan,
                    "q3": np.nan,
                    "iqr": np.nan,
                    "max": np.nan,
                    "variance": np.nan,
                    "std": np.nan,
                    "skewness": np.nan,
                }
            )
            continue

        modes = series.mode()
        mode_val = float(modes.iloc[0]) if not modes.empty else np.nan
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        ddof = 1 if n_valid > 1 else 0

        rows.append(
            {
                "column": col,
                "count": int(n_valid),
                "missing_count": int(n_missing),
                "missing_pct": round((n_missing / n_total) * 100.0, 4) if n_total else 0.0,
                "mean": float(series.mean()),
                "median": float(series.median()),
                "mode": mode_val,
                "min": float(series.min()),
                "q1": q1,
                "q3": q3,
                "iqr": q3 - q1,
                "max": float(series.max()),
                "variance": float(series.var(ddof=ddof)),
                "std": float(series.std(ddof=ddof)),
                "skewness": float(series.skew()) if n_valid > 2 else np.nan,
            }
        )

    return pd.DataFrame(rows)


def compute_categorical_distribution(
    df: pd.DataFrame,
    column: str,
    *,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Return exact value counts and percentages for a categorical column."""
    if column not in df.columns:
        raise KeyError(f"Column {column!r} not found in DataFrame.")

    series = df[column].where(df[column].notna(), "Missing").astype(str)
    counts = series.value_counts(dropna=False)
    if top_n is not None:
        counts = counts.head(top_n)

    total = len(df)
    out = pd.DataFrame(
        {
            column: counts.index.astype(str),
            "count": counts.values.astype(int),
            "pct": np.round((counts.values / total) * 100.0, 4) if total else 0.0,
        }
    )
    return out.reset_index(drop=True)


def compute_status_crosstab(
    df: pd.DataFrame,
    group_col: str,
    *,
    status_col: str = "status",
    dropna_group: bool = False,
    sort_by_total: bool = True,
) -> pd.DataFrame:
    """Compute count and rate breakdown of ``status`` across ``group_col``."""
    if group_col not in df.columns or status_col not in df.columns:
        raise KeyError(f"Missing required column(s): {group_col!r} or {status_col!r}")

    work = df[[group_col, status_col]].copy()
    if dropna_group:
        work = work.dropna(subset=[group_col])
    work[group_col] = work[group_col].where(work[group_col].notna(), "Missing").astype(str)

    ct = pd.crosstab(work[group_col].astype(str), work[status_col].astype(str))
    for label in STATUS_ORDER:
        if label not in ct.columns:
            ct[label] = 0
    ct = ct[list(STATUS_ORDER)]
    ct["total"] = ct.sum(axis=1)

    for label in STATUS_ORDER:
        ct[f"{label.lower()}_pct"] = np.where(
            ct["total"] > 0, (ct[label] / ct["total"]) * 100.0, 0.0
        )

    ct["unhealthy_count"] = ct["Poor"] + ct["Dead"]
    ct["unhealthy_pct"] = np.where(
        ct["total"] > 0, (ct["unhealthy_count"] / ct["total"]) * 100.0, 0.0
    )
    ct["healthy_count"] = ct["Excellent"] + ct["Good"]
    ct["healthy_pct"] = np.where(
        ct["total"] > 0, (ct["healthy_count"] / ct["total"]) * 100.0, 0.0
    )

    result = ct.reset_index().rename(columns={"index": group_col, work[group_col].name: group_col})
    if sort_by_total:
        result = result.sort_values("total", ascending=False).reset_index(drop=True)
    return result


def compute_dbh_by_status(
    df: pd.DataFrame,
    *,
    dbh_col: str = "tree_dbh",
    status_col: str = "status",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ``tree_dbh`` summary statistics by ``status`` and health rates by DBH bin."""
    ordered = _present_status_order(df, status_col)
    summary_rows: list[dict[str, Any]] = []

    for label in ordered:
        sub = df.loc[df[status_col].astype(str) == label, dbh_col]
        valid = pd.to_numeric(sub, errors="coerce").dropna()
        n_rows = len(sub)
        n_valid = len(valid)
        n_missing = n_rows - n_valid
        ddof = 1 if n_valid > 1 else 0
        q1 = float(valid.quantile(0.25)) if n_valid else np.nan
        q3 = float(valid.quantile(0.75)) if n_valid else np.nan
        summary_rows.append(
            {
                "status": label,
                "total_trees": int(n_rows),
                "valid_dbh_count": int(n_valid),
                "missing_dbh_count": int(n_missing),
                "missing_dbh_pct": round((n_missing / n_rows) * 100.0, 4) if n_rows else 0.0,
                "mean": float(valid.mean()) if n_valid else np.nan,
                "median": float(valid.median()) if n_valid else np.nan,
                "std": float(valid.std(ddof=ddof)) if n_valid else np.nan,
                "q1": q1,
                "q3": q3,
                "iqr": (q3 - q1) if n_valid else np.nan,
                "min": float(valid.min()) if n_valid else np.nan,
                "max": float(valid.max()) if n_valid else np.nan,
            }
        )

    binned_df = df[[dbh_col, status_col]].copy()
    valid_dbh = pd.to_numeric(binned_df[dbh_col], errors="coerce")
    bins = pd.cut(
        valid_dbh,
        bins=list(DBH_BIN_EDGES),
        labels=list(DBH_BIN_LABELS),
        include_lowest=True,
        right=True,
    )
    binned_df["dbh_bin"] = bins.astype("object").fillna("Missing / Non-positive")
    bin_table = compute_status_crosstab(binned_df, "dbh_bin", status_col=status_col, sort_by_total=False)
    desired_order = list(DBH_BIN_LABELS) + ["Missing / Non-positive"]
    order_map = {name: idx for idx, name in enumerate(desired_order)}
    bin_table["_sort"] = bin_table["dbh_bin"].map(lambda x: order_map.get(x, 999))
    bin_table = bin_table.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)

    return pd.DataFrame(summary_rows), bin_table


def compute_species_health_summary(
    df: pd.DataFrame,
    *,
    species_col: str = "spc_common",
    latin_col: str = "spc_latin",
    status_col: str = "status",
    min_count: int = 100,
) -> dict[str, pd.DataFrame]:
    """Compute species health breakdown, top species, and highest-Poor-rate species."""
    ct = compute_status_crosstab(df, species_col, status_col=status_col, sort_by_total=True)

    if latin_col in df.columns and species_col in df.columns:
        latin_map = (
            df[[species_col, latin_col]]
            .dropna(subset=[species_col])
            .assign(**{species_col: lambda d: d[species_col].astype(str)})
            .drop_duplicates(subset=[species_col])
            .set_index(species_col)[latin_col]
            .astype(str)
            .to_dict()
        )
        ct.insert(1, latin_col, ct[species_col].map(latin_map).fillna("Unknown"))

    total_rows = len(df)
    ct["share_of_census_pct"] = np.where(
        total_rows > 0, (ct["total"] / total_rows) * 100.0, 0.0
    )

    by_poor_count = ct.sort_values(["Poor", "total"], ascending=[False, False]).reset_index(drop=True)
    eligible = ct.loc[ct["total"] >= min_count].copy()
    by_poor_rate = eligible.sort_values(["poor_pct", "Poor"], ascending=[False, False]).reset_index(drop=True)
    by_unhealthy_rate = eligible.sort_values(
        ["unhealthy_pct", "unhealthy_count"], ascending=[False, False]
    ).reset_index(drop=True)

    return {
        "all_species": ct,
        "top_common": ct.head(20).reset_index(drop=True),
        "top_poor_count": by_poor_count.head(20),
        "top_poor_rate": by_poor_rate.head(20),
        "top_unhealthy_rate": by_unhealthy_rate.head(20),
    }


def compute_infrastructure_vs_status(
    df: pd.DataFrame,
    indicators: Optional[Iterable[str]] = None,
    *,
    status_col: str = "status",
) -> pd.DataFrame:
    """Compare Poor, Dead, and Unhealthy rates when each infrastructure flag is 1 vs 0."""
    cols = [c for c in (indicators or ALL_INFRASTRUCTURE_COLS) if c in df.columns]
    status_str = df[status_col].astype(str)
    is_poor = (status_str == "Poor").to_numpy()
    is_dead = (status_str == "Dead").to_numpy()
    is_unhealthy = is_poor | is_dead
    n_total = len(df)

    group_lookup = {
        col: grp for grp, grp_cols in INFRASTRUCTURE_GROUPS.items() for col in grp_cols
    }
    rows: list[dict[str, Any]] = []

    for col in cols:
        flag = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy() == 1
        n_present = int(flag.sum())
        n_absent = int((~flag).sum())

        poor_1 = int(is_poor[flag].sum())
        poor_0 = int(is_poor[~flag].sum())
        dead_1 = int(is_dead[flag].sum())
        dead_0 = int(is_dead[~flag].sum())
        unh_1 = int(is_unhealthy[flag].sum())
        unh_0 = int(is_unhealthy[~flag].sum())

        poor_rate_1 = (poor_1 / n_present) * 100.0 if n_present else 0.0
        poor_rate_0 = (poor_0 / n_absent) * 100.0 if n_absent else 0.0
        dead_rate_1 = (dead_1 / n_present) * 100.0 if n_present else 0.0
        dead_rate_0 = (dead_0 / n_absent) * 100.0 if n_absent else 0.0
        unh_rate_1 = (unh_1 / n_present) * 100.0 if n_present else 0.0
        unh_rate_0 = (unh_0 / n_absent) * 100.0 if n_absent else 0.0

        rows.append(
            {
                "indicator": col,
                "category_group": group_lookup.get(col, "other"),
                "present_count": n_present,
                "absent_count": n_absent,
                "prevalence_pct": (n_present / n_total) * 100.0 if n_total else 0.0,
                "poor_count_present": poor_1,
                "poor_rate_present_pct": poor_rate_1,
                "poor_rate_absent_pct": poor_rate_0,
                "poor_rate_diff_pp": poor_rate_1 - poor_rate_0,
                "poor_relative_risk": (poor_rate_1 / poor_rate_0) if poor_rate_0 > 0 else np.nan,
                "dead_rate_present_pct": dead_rate_1,
                "dead_rate_absent_pct": dead_rate_0,
                "unhealthy_rate_present_pct": unh_rate_1,
                "unhealthy_rate_absent_pct": unh_rate_0,
                "unhealthy_rate_diff_pp": unh_rate_1 - unh_rate_0,
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("poor_rate_diff_pp", ascending=False).reset_index(drop=True)
    return result


def prepare_multivariate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build numeric/encoded analysis columns for correlation and pairplot analysis."""
    work = pd.DataFrame(index=df.index)
    status_map = {"Dead": 0, "Poor": 1, "Good": 2, "Excellent": 3}
    status_str = df["status"].astype(str)
    work["health_score"] = status_str.map(status_map).astype(float)
    work["is_poor"] = (status_str == "Poor").astype(float)
    work["is_unhealthy"] = status_str.isin(["Poor", "Dead"]).astype(float)

    for col in CORRELATION_BASE_COLS:
        if col in df.columns:
            work[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    inf_cols = [c for c in INFRASTRUCTURE_GROUPS["inf"] if c in df.columns]
    sidw_cols = [c for c in INFRASTRUCTURE_GROUPS["sidw"] if c in df.columns]
    wire_cols = [c for c in INFRASTRUCTURE_GROUPS["wire"] if c in df.columns]

    if inf_cols:
        work["inf_total_count"] = df[inf_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    if sidw_cols:
        work["sidw_total_count"] = df[sidw_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    if wire_cols:
        work["wire_total_count"] = df[wire_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)

    return work


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across numerical, target-encoded, and infra features."""
    mv = prepare_multivariate_frame(df)
    return mv.corr(method="pearson")


def compute_spatial_summary(
    df: pd.DataFrame,
    *,
    sample_n: int = 15_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Summarize geographic patterns using valid lat/lon coordinates and NTA aggregates."""
    valid_mask = (
        df["is_valid_lat_lon"].eq(1)
        if "is_valid_lat_lon" in df.columns
        else df["latitude"].notna() & df["longitude"].notna()
    )
    geo_df = df.loc[valid_mask].copy()
    geo_df = geo_df.dropna(subset=["latitude", "longitude", "status"])

    n_valid = len(geo_df)
    actual_sample = min(sample_n, n_valid)
    sampled = (
        geo_df.sample(n=actual_sample, random_state=random_state).copy()
        if actual_sample > 0
        else geo_df.copy()
    )

    nta_summary = pd.DataFrame()
    if "nta_name" in geo_df.columns:
        nta_summary = compute_status_crosstab(
            geo_df, "nta_name", dropna_group=True, sort_by_total=True
        )
        nta_summary = nta_summary.loc[nta_summary["total"] >= 500].sort_values(
            "unhealthy_pct", ascending=False
        ).reset_index(drop=True)

    return {
        "valid_coord_count": int(n_valid),
        "invalid_coord_count": int(len(df) - n_valid),
        "sample_size": int(actual_sample),
        "random_state": random_state,
        "sampled_points": sampled,
        "nta_high_unhealthy": nta_summary.head(15) if not nta_summary.empty else nta_summary,
    }


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return path


def generate_eda_visualizations(
    df: pd.DataFrame,
    output_dir: str | Path,
    *,
    pairplot_sample_n: int = 15_000,
    random_state: int = 42,
    min_species_count: int = 500,
) -> list[Path]:
    """Generate and save all univariate, bivariate, multivariate, and spatial EDA charts."""
    _configure_plot_style()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    status_counts = compute_categorical_distribution(df, "status")
    status_order = [s for s in STATUS_ORDER if s in set(status_counts["status"])]
    status_counts = (
        status_counts.set_index("status").reindex(status_order).dropna(subset=["count"]).reset_index()
    )
    valid_dbh = pd.to_numeric(df["tree_dbh"], errors="coerce").dropna()

    # 1. Target status distribution & tree_dbh univariate probability distribution
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    colors = [STATUS_COLORS.get(s, "#4c72b0") for s in status_counts["status"]]
    bars = axes[0].bar(status_counts["status"], status_counts["count"], color=colors)
    axes[0].set_title("Tree Health Status Distribution")
    axes[0].set_ylabel("Tree Count")
    for bar, (_, row) in zip(bars, status_counts.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(row['count']):,}\n({row['pct']:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_ylim(0, max(status_counts["count"].max() * 1.18, 1))

    if not valid_dbh.empty:
        sns.histplot(
            valid_dbh,
            bins=30,
            stat="density",
            kde=False,
            color="#2b8cbe",
            alpha=0.65,
            ax=axes[1],
        )
        kde_sample = valid_dbh.sample(n=min(len(valid_dbh), 50_000), random_state=random_state)
        if kde_sample.nunique() > 1:
            sns.kdeplot(kde_sample, color="#084081", linewidth=2, ax=axes[1], label="KDE")
        axes[1].axvline(valid_dbh.mean(), color="#d95f02", linestyle="--", label=f"Mean: {valid_dbh.mean():.2f}\"")
        axes[1].axvline(valid_dbh.median(), color="#1b9e77", linestyle="-.", label=f"Median: {valid_dbh.median():.1f}\"")
        axes[1].legend(fontsize=8.5)
    axes[1].set_title("tree_dbh Probability Density & KDE (Valid > 0 in)")
    axes[1].set_xlabel("Diameter at Breast Height (inches)")

    if not valid_dbh.empty:
        sns.boxplot(x=valid_dbh, color="#74a9cf", ax=axes[2])
    axes[2].set_title("tree_dbh Boxplot (Winsorized Cap = 60 in)")
    axes[2].set_xlabel("tree_dbh (inches)")
    saved_paths.append(_save_fig(fig, out_dir / "01_univariate_status_and_dbh.png"))

    # 2. Numerical features histograms & boxplots
    num_cols = [c for c in ("latitude", "longitude", "x_sp", "y_sp") if c in df.columns]
    fig, axes = plt.subplots(2, max(len(num_cols), 1), figsize=(4.5 * max(len(num_cols), 1), 8))
    if len(num_cols) == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for idx, col in enumerate(num_cols):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if not vals.empty:
            sns.histplot(vals, bins=35, stat="density", kde=False, color="#386cb0", alpha=0.7, ax=axes[0, idx])
            kde_vals = vals.sample(n=min(len(vals), 50_000), random_state=random_state)
            if kde_vals.nunique() > 1:
                sns.kdeplot(kde_vals, color="#08306b", linewidth=1.8, ax=axes[0, idx])
            sns.boxplot(x=vals, color="#fdc086", ax=axes[1, idx])
        axes[0, idx].set_title(f"{col} Distribution")
        axes[1, idx].set_title(f"{col} Boxplot")
    saved_paths.append(_save_fig(fig, out_dir / "02_univariate_numerical_distributions.png"))

    # 3. Univariate categorical counts
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    cat_specs = [
        ("boroname", "Borough Distribution", None),
        ("tree_loc", "Tree Location (tree_loc)", None),
        ("pit_type", "Pit Type (pit_type)", None),
        ("soil_lvl", "Soil Level (soil_lvl)", None),
        ("trunk_dmg", "Trunk Damage (trunk_dmg)", None),
        ("spc_common", "Top 12 Common Species", 12),
    ]
    for ax, (col, title, top_n) in zip(axes.flat, cat_specs):
        if col in df.columns:
            dist = compute_categorical_distribution(df, col, top_n=top_n)
            dist = dist.sort_values("count", ascending=True)
            ax.barh(dist[col], dist["count"], color="#4e79a7")
            ax.set_title(title)
            ax.set_xlabel("Count")
        else:
            ax.set_visible(False)
    saved_paths.append(_save_fig(fig, out_dir / "03_univariate_categorical_counts.png"))

    # 4. Bivariate: tree_dbh vs status
    dbh_summary, dbh_bins = compute_dbh_by_status(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    plot_df = df[["tree_dbh", "status"]].copy()
    plot_df["tree_dbh"] = pd.to_numeric(plot_df["tree_dbh"], errors="coerce")
    plot_df = plot_df.dropna(subset=["tree_dbh", "status"])
    if not plot_df.empty:
        sns.boxplot(
            data=plot_df,
            x="status",
            y="tree_dbh",
            order=status_order,
            hue="status",
            palette=STATUS_COLORS,
            legend=False,
            ax=axes[0],
        )
    axes[0].set_title("Tree Diameter (tree_dbh) by Health Status")
    axes[0].set_xlabel("Status")
    axes[0].set_ylabel("tree_dbh (inches)")

    bin_plot = dbh_bins.set_index("dbh_bin")[[f"{s.lower()}_pct" for s in status_order]]
    bin_plot.columns = status_order
    bin_plot.plot(
        kind="bar",
        stacked=True,
        color=[STATUS_COLORS[s] for s in status_order],
        ax=axes[1],
    )
    axes[1].set_title("Health Composition (%) Across Diameter Bins")
    axes[1].set_ylabel("Percentage of Trees (%)")
    axes[1].set_xlabel("Diameter Bin")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(title="Status", bbox_to_anchor=(1.02, 1), loc="upper left")
    saved_paths.append(_save_fig(fig, out_dir / "04_bivariate_dbh_vs_status.png"))

    # 5. Bivariate: Species vs status (Top common, Top Poor count, Top Poor rate)
    sp_res = compute_species_health_summary(df, min_count=min_species_count)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))

    top_c = sp_res["top_common"].head(12).iloc[::-1]
    axes[0].barh(top_c["spc_common"], top_c["Excellent"], color=STATUS_COLORS["Excellent"], label="Excellent")
    axes[0].barh(top_c["spc_common"], top_c["Good"], left=top_c["Excellent"], color=STATUS_COLORS["Good"], label="Good")
    axes[0].barh(
        top_c["spc_common"],
        top_c["Poor"],
        left=top_c["Excellent"] + top_c["Good"],
        color=STATUS_COLORS["Poor"],
        label="Poor",
    )
    axes[0].barh(
        top_c["spc_common"],
        top_c["Dead"],
        left=top_c["Excellent"] + top_c["Good"] + top_c["Poor"],
        color=STATUS_COLORS["Dead"],
        label="Dead",
    )
    axes[0].set_title("Top 12 Common Species by Health Count")
    axes[0].set_xlabel("Tree Count")
    axes[0].legend(loc="lower right", fontsize=8)

    top_pc = sp_res["top_poor_count"].head(12).iloc[::-1]
    axes[1].barh(top_pc["spc_common"], top_pc["Poor"], color=STATUS_COLORS["Poor"])
    axes[1].set_title("Top 12 Species by Poor Tree Count")
    axes[1].set_xlabel("Poor Tree Count")

    top_pr = sp_res["top_poor_rate"].head(12).iloc[::-1]
    axes[2].barh(top_pr["spc_common"], top_pr["poor_pct"], color="#d95f02")
    axes[2].set_title(f"Top 12 Species by Poor Rate (n >= {min_species_count})")
    axes[2].set_xlabel("Poor Rate (%)")
    saved_paths.append(_save_fig(fig, out_dir / "05_bivariate_species_vs_status.png"))

    # 6. Bivariate: Borough vs status
    boro_ct = compute_status_crosstab(df, "boroname")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    boro_counts = boro_ct.set_index("boroname")[status_order]
    boro_counts.plot(
        kind="bar",
        stacked=True,
        color=[STATUS_COLORS[s] for s in status_order],
        ax=axes[0],
    )
    axes[0].set_title("Tree Counts by Borough & Health Status")
    axes[0].set_ylabel("Tree Count")
    axes[0].tick_params(axis="x", rotation=20)

    x_idx = np.arange(len(boro_ct))
    width = 0.27
    axes[1].bar(x_idx - width, boro_ct["unhealthy_pct"], width, label="Unhealthy (Poor+Dead)", color="#7570b3")
    axes[1].bar(x_idx, boro_ct["poor_pct"], width, label="Poor", color=STATUS_COLORS["Poor"])
    axes[1].bar(x_idx + width, boro_ct["dead_pct"], width, label="Dead", color=STATUS_COLORS["Dead"])
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(boro_ct["boroname"], rotation=20)
    axes[1].set_title("Unhealthy, Poor & Dead Rates (%) by Borough")
    axes[1].set_ylabel("Percentage of Borough Trees (%)")
    axes[1].legend()
    saved_paths.append(_save_fig(fig, out_dir / "06_bivariate_borough_vs_status.png"))

    # 7. Bivariate: Infrastructure indicators vs status
    infra_df = compute_infrastructure_vs_status(df)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    if not infra_df.empty:
        ordered_inf = infra_df.iloc[::-1]
        axes[0].barh(
            ordered_inf["indicator"],
            ordered_inf["poor_rate_diff_pp"],
            color=np.where(ordered_inf["poor_rate_diff_pp"] >= 0, "#d95f02", "#1b9e77"),
        )
        axes[0].axvline(0, color="black", linewidth=0.8)
        axes[0].set_title("Poor Rate Difference (Flag=1 minus Flag=0, percentage points)")
        axes[0].set_xlabel("Percentage-Point Difference in Poor Rate")

        heat_data = infra_df.set_index("indicator")[
            ["poor_rate_present_pct", "poor_rate_absent_pct", "unhealthy_rate_present_pct", "unhealthy_rate_absent_pct"]
        ]
        heat_data.columns = ["Poor (1)", "Poor (0)", "Unhealthy (1)", "Unhealthy (0)"]
        sns.heatmap(heat_data, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1])
        axes[1].set_title("Poor & Unhealthy Rates (%) by Infrastructure Flag")
    saved_paths.append(_save_fig(fig, out_dir / "07_bivariate_infrastructure_vs_status.png"))

    # 8. Bivariate: Trunk damage vs status
    dmg_ct = compute_status_crosstab(df, "trunk_dmg")
    miss_ct = compute_status_crosstab(df, "trunk_dmg_is_missing") if "trunk_dmg_is_missing" in df.columns else pd.DataFrame()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    dmg_pct = dmg_ct.set_index("trunk_dmg")[[f"{s.lower()}_pct" for s in status_order]]
    dmg_pct.columns = status_order
    dmg_pct.plot(kind="bar", stacked=True, color=[STATUS_COLORS[s] for s in status_order], ax=axes[0])
    axes[0].set_title("Health Status (%) by Trunk Damage Category")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].tick_params(axis="x", rotation=15)

    if not miss_ct.empty:
        miss_ct["label"] = miss_ct["trunk_dmg_is_missing"].map({"1": "Missing (Unknown)", "0": "Observed Damage"})
        miss_pct = miss_ct.set_index("label")[[f"{s.lower()}_pct" for s in status_order]]
        miss_pct.columns = status_order
        miss_pct.plot(kind="bar", stacked=True, color=[STATUS_COLORS[s] for s in status_order], ax=axes[1])
        axes[1].set_title("Health Status (%) by Trunk Damage Missingness")
        axes[1].set_ylabel("Percentage (%)")
        axes[1].tick_params(axis="x", rotation=10)
    saved_paths.append(_save_fig(fig, out_dir / "08_bivariate_trunk_damage_vs_status.png"))

    # 9. Bivariate: Location, Pit Type, Soil Level vs status
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for ax, col, title in zip(
        axes,
        ("tree_loc", "pit_type", "soil_lvl"),
        ("Tree Location vs Status (%)", "Pit Type vs Status (%)", "Soil Level vs Status (%)"),
    ):
        if col in df.columns:
            loc_ct = compute_status_crosstab(df, col)
            loc_pct = loc_ct.set_index(col)[[f"{s.lower()}_pct" for s in status_order]]
            loc_pct.columns = status_order
            loc_pct.plot(kind="bar", stacked=True, color=[STATUS_COLORS[s] for s in status_order], ax=ax)
            ax.set_title(title)
            ax.set_ylabel("Percentage (%)")
            ax.tick_params(axis="x", rotation=25)
    saved_paths.append(_save_fig(fig, out_dir / "09_bivariate_location_pit_soil_vs_status.png"))

    # 10. Multivariate: Correlation matrix heatmap
    corr = compute_correlation_matrix(df)
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        vmin=-0.5,
        vmax=0.5,
        annot=False,
        linewidths=0.3,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix: Health Indicators, Diameter, Geography & Infrastructure")
    saved_paths.append(_save_fig(fig, out_dir / "10_multivariate_correlation_heatmap.png"))

    # 11. Multivariate: Pairplot on deterministic sample (n=15,000, random_state=42)
    mv = prepare_multivariate_frame(df)
    mv["status"] = df["status"].astype(str)
    pair_cols = [c for c in ("tree_dbh", "latitude", "longitude", "inf_total_count") if c in mv.columns]
    valid_pair = mv.dropna(subset=pair_cols + ["status"])
    n_pair = min(pairplot_sample_n, len(valid_pair))
    if n_pair > 0 and len(pair_cols) >= 2:
        pair_sample = valid_pair.sample(n=n_pair, random_state=random_state)
        grid = sns.pairplot(
            pair_sample,
            vars=pair_cols,
            hue="status",
            hue_order=status_order,
            palette=STATUS_COLORS,
            plot_kws={"alpha": 0.35, "s": 10},
            diag_kind="kde",
            corner=True,
        )
        grid.fig.suptitle(
            f"Multivariate Pairplot (Deterministic Sample n={n_pair:,}, random_state={random_state})",
            y=1.02,
        )
        pair_path = out_dir / "11_multivariate_pairplot.png"
        grid.savefig(pair_path, bbox_inches="tight", dpi=150)
        plt.close(grid.fig)
        saved_paths.append(pair_path)

    # 12. Multivariate: Spatial tree health pattern map (valid lat/lon)
    spatial = compute_spatial_summary(df, sample_n=pairplot_sample_n, random_state=random_state)
    pts = spatial["sampled_points"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    if not pts.empty:
        for label in ("Excellent", "Good", "Poor", "Dead"):
            sub = pts.loc[pts["status"].astype(str) == label]
            if not sub.empty:
                axes[0].scatter(
                    sub["longitude"],
                    sub["latitude"],
                    s=4 if label in ("Excellent", "Good") else 9,
                    alpha=0.28 if label in ("Excellent", "Good") else 0.65,
                    color=STATUS_COLORS[label],
                    label=f"{label} (n={len(sub):,})",
                )
        axes[0].set_title(
            f"NYC Street Tree Health Spatial Distribution (Sample n={len(pts):,}, valid lat/lon)"
        )
        axes[0].set_xlabel("Longitude")
        axes[0].set_ylabel("Latitude")
        axes[0].legend(loc="upper left", markerscale=2.5, fontsize=8.5)

        unhealthy_all = df.loc[
            (df["is_valid_lat_lon"].eq(1) if "is_valid_lat_lon" in df.columns else df["latitude"].notna())
            & df["status"].astype(str).isin(["Poor", "Dead"]),
            ["longitude", "latitude"],
        ].dropna()
        if not unhealthy_all.empty:
            hb = axes[1].hexbin(
                unhealthy_all["longitude"],
                unhealthy_all["latitude"],
                gridsize=45,
                cmap="inferno",
                mincnt=1,
            )
            fig.colorbar(hb, ax=axes[1], label="Unhealthy (Poor + Dead) Tree Count")
        axes[1].set_title("Spatial Density of Unhealthy (Poor + Dead) Street Trees (All Valid Coords)")
        axes[1].set_xlabel("Longitude")
        axes[1].set_ylabel("Latitude")
    saved_paths.append(_save_fig(fig, out_dir / "12_multivariate_spatial_health_map.png"))

    return saved_paths


def run_eda_pipeline(
    input_csv: str | Path,
    viz_dir: str | Path,
    *,
    connector: Optional[ViyaConnector] = None,
    min_species_count: int = 500,
    pairplot_sample_n: int = 15_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full EDA pipeline and return exact summary tables and plot paths."""
    df = load_cleaned_census(input_csv, connector=connector)

    univariate_numeric = compute_univariate_numeric_summary(df)
    status_dist = compute_categorical_distribution(df, "status")
    borough_ct = compute_status_crosstab(df, "boroname")
    dbh_by_status, dbh_bins = compute_dbh_by_status(df)
    species_summary = compute_species_health_summary(df, min_count=min_species_count)
    species_summary_min100 = compute_species_health_summary(df, min_count=100)
    infra_summary = compute_infrastructure_vs_status(df)
    trunk_dmg_ct = compute_status_crosstab(df, "trunk_dmg")
    trunk_dmg_missing_ct = (
        compute_status_crosstab(df, "trunk_dmg_is_missing")
        if "trunk_dmg_is_missing" in df.columns
        else pd.DataFrame()
    )
    tree_loc_ct = compute_status_crosstab(df, "tree_loc")
    pit_type_ct = compute_status_crosstab(df, "pit_type")
    soil_lvl_ct = compute_status_crosstab(df, "soil_lvl")
    corr_matrix = compute_correlation_matrix(df)
    spatial = compute_spatial_summary(df, sample_n=pairplot_sample_n, random_state=random_state)

    plot_paths = generate_eda_visualizations(
        df,
        viz_dir,
        pairplot_sample_n=pairplot_sample_n,
        random_state=random_state,
        min_species_count=min_species_count,
    )

    return {
        "shape": (int(df.shape[0]), int(df.shape[1])),
        "univariate_numeric": univariate_numeric,
        "status_distribution": status_dist,
        "borough_vs_status": borough_ct,
        "dbh_by_status": dbh_by_status,
        "dbh_bins_vs_status": dbh_bins,
        "species_summary": species_summary,
        "species_summary_min100": species_summary_min100,
        "infrastructure_vs_status": infra_summary,
        "trunk_dmg_vs_status": trunk_dmg_ct,
        "trunk_dmg_missing_vs_status": trunk_dmg_missing_ct,
        "tree_loc_vs_status": tree_loc_ct,
        "pit_type_vs_status": pit_type_ct,
        "soil_lvl_vs_status": soil_lvl_ct,
        "correlation_matrix": corr_matrix,
        "spatial_summary": {
            "valid_coord_count": spatial["valid_coord_count"],
            "invalid_coord_count": spatial["invalid_coord_count"],
            "sample_size": spatial["sample_size"],
            "random_state": spatial["random_state"],
            "nta_high_unhealthy": spatial["nta_high_unhealthy"],
        },
        "plot_paths": [str(p) for p in plot_paths],
    }
