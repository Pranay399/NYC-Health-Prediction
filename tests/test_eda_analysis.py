"""Unit tests for src.data.eda_analysis using synthetic mini-dataframes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.eda_analysis import (
    ALL_INFRASTRUCTURE_COLS,
    compute_categorical_distribution,
    compute_correlation_matrix,
    compute_dbh_by_status,
    compute_infrastructure_vs_status,
    compute_spatial_summary,
    compute_species_health_summary,
    compute_status_crosstab,
    compute_univariate_numeric_summary,
    load_cleaned_census,
    run_eda_pipeline,
)


def _make_synthetic_cleaned_df(n_rows: int = 24) -> pd.DataFrame:
    """Construct a small deterministic cleaned census DataFrame for unit tests."""
    rng = np.random.default_rng(42)
    statuses = (["Excellent", "Good", "Poor", "Dead"] * ((n_rows // 4) + 1))[:n_rows]
    boroughs = (["Brooklyn", "Manhattan", "Queens", "Bronx", "Staten Island"] * ((n_rows // 5) + 1))[:n_rows]
    species = (
        ["LONDON PLANETREE", "MAPLE, NORWAY", "OAK, PIN", "PEAR, CALLERY"] * ((n_rows // 4) + 1)
    )[:n_rows]
    latin = (
        ["PLATANUS ACERIFOLIA", "ACER PLATANOIDES", "QUERCUS PALUSTRIS", "PYRUS CALLERYANA"]
        * ((n_rows // 4) + 1)
    )[:n_rows]

    data: dict[str, object] = {
        "OBJECTID": np.arange(1, n_rows + 1),
        "cen_year": [2005] * n_rows,
        "tree_dbh": [12.0, 10.0, 5.0, np.nan] + list(rng.integers(2, 40, size=n_rows - 4).astype(float)),
        "tree_loc": (["Front", "Side", "Median"] * ((n_rows // 3) + 1))[:n_rows],
        "pit_type": (["Sidewalk Pit", "Lawn", "Continuous Pit"] * ((n_rows // 3) + 1))[:n_rows],
        "soil_lvl": (["Level", "Raised", "Below"] * ((n_rows // 3) + 1))[:n_rows],
        "status": statuses,
        "spc_common": species,
        "spc_latin": latin,
        "trunk_dmg": (["Unknown", "Trunk Wound", "Cavity", "Torn Bark"] * ((n_rows // 4) + 1))[:n_rows],
        "trunk_dmg_is_missing": ([1, 0, 0, 0] * ((n_rows // 4) + 1))[:n_rows],
        "boroname": boroughs,
        "nta_name": (["Park Slope", "Midtown", "Astoria"] * ((n_rows // 3) + 1))[:n_rows],
        "zipcode": [11215] * n_rows,
        "cb_num": [306] * n_rows,
        "cncldist": [39] * n_rows,
        "st_assem": [44] * n_rows,
        "st_senate": [21] * n_rows,
        "latitude": np.linspace(40.60, 40.82, n_rows),
        "longitude": np.linspace(-74.02, -73.82, n_rows),
        "x_sp": np.linspace(980000, 1030000, n_rows),
        "y_sp": np.linspace(160000, 235000, n_rows),
        "is_valid_lat_lon": [1] * (n_rows - 1) + [0],
        "flag_tree_dbh_nonpositive": [0, 0, 0, 1] + [0] * (n_rows - 4),
    }

    for idx, col in enumerate(ALL_INFRASTRUCTURE_COLS):
        vals = np.zeros(n_rows, dtype=np.int8)
        if col in {"sidw_crack", "inf_paving", "vert_wall"}:
            # Make Poor/Dead rows more likely to have this flag
            vals = np.array([1 if s in {"Poor", "Dead"} and (i % 2 == 0) else 0 for i, s in enumerate(statuses)], dtype=np.int8)
        elif idx % 3 == 0:
            vals[0] = 1
        data[col] = vals

    df = pd.DataFrame(data)
    df.loc[df.index[-1], ["latitude", "longitude"]] = np.nan
    return df


def test_univariate_numeric_summary_handles_nan_and_stats() -> None:
    df = _make_synthetic_cleaned_df(12)
    summary = compute_univariate_numeric_summary(df, columns=["tree_dbh", "latitude"])
    assert list(summary["column"]) == ["tree_dbh", "latitude"]

    dbh_row = summary.loc[summary["column"] == "tree_dbh"].iloc[0]
    assert dbh_row["count"] == 11
    assert dbh_row["missing_count"] == 1
    assert dbh_row["min"] > 0
    assert dbh_row["variance"] == pytest.approx(dbh_row["std"] ** 2, rel=1e-6)


def test_categorical_and_crosstab_percentages_sum_to_100() -> None:
    df = _make_synthetic_cleaned_df(20)
    dist = compute_categorical_distribution(df, "status")
    assert dist["count"].sum() == 20
    assert dist["pct"].sum() == pytest.approx(100.0, abs=1e-3)

    ct = compute_status_crosstab(df, "boroname")
    assert ct["total"].sum() == 20
    row_sums = ct["excellent_pct"] + ct["good_pct"] + ct["poor_pct"] + ct["dead_pct"]
    assert np.allclose(row_sums, 100.0)
    assert np.allclose(ct["unhealthy_pct"], ct["poor_pct"] + ct["dead_pct"])


def test_dbh_by_status_and_bins() -> None:
    df = _make_synthetic_cleaned_df(20)
    summary, bins = compute_dbh_by_status(df)
    assert set(summary["status"]) == {"Excellent", "Good", "Poor", "Dead"}
    dead_row = summary.loc[summary["status"] == "Dead"].iloc[0]
    assert dead_row["missing_dbh_count"] == 1
    assert bins["total"].sum() == 20
    assert "Missing / Non-positive" in set(bins["dbh_bin"])


def test_species_health_summary_respects_min_count() -> None:
    df = _make_synthetic_cleaned_df(20)
    df.loc[0, "spc_common"] = "RARE SPECIES"
    res = compute_species_health_summary(df, min_count=3)
    assert "RARE SPECIES" in set(res["all_species"]["spc_common"])
    assert "RARE SPECIES" not in set(res["top_poor_rate"]["spc_common"])


def test_infrastructure_vs_status_and_correlation() -> None:
    df = _make_synthetic_cleaned_df(24)
    infra = compute_infrastructure_vs_status(df, indicators=["sidw_crack", "inf_paving", "vert_wall"])
    assert len(infra) == 3
    crack_row = infra.loc[infra["indicator"] == "sidw_crack"].iloc[0]
    assert crack_row["present_count"] > 0
    assert crack_row["poor_rate_diff_pp"] > 0

    corr = compute_correlation_matrix(df)
    assert "health_score" in corr.columns
    assert "tree_dbh" in corr.columns
    assert corr.loc["health_score", "health_score"] == pytest.approx(1.0)


def test_spatial_summary_and_full_pipeline_generates_pngs(tmp_path: Path) -> None:
    df = _make_synthetic_cleaned_df(32)
    csv_path = tmp_path / "cleaned_tree_census.csv"
    viz_dir = tmp_path / "eda_visualizations"
    df.to_csv(csv_path, index=False)

    loaded = load_cleaned_census(csv_path)
    assert len(loaded) == 32

    spatial = compute_spatial_summary(loaded, sample_n=10, random_state=42)
    assert spatial["valid_coord_count"] == 31
    assert spatial["invalid_coord_count"] == 1
    assert spatial["sample_size"] == 10

    result = run_eda_pipeline(
        csv_path,
        viz_dir,
        min_species_count=4,
        pairplot_sample_n=20,
        random_state=42,
    )
    assert result["shape"] == (32, len(df.columns))
    assert len(result["plot_paths"]) == 12
    for p_str in result["plot_paths"]:
        p = Path(p_str)
        assert p.is_file()
        assert p.suffix == ".png"
        assert p.stat().st_size > 1000
