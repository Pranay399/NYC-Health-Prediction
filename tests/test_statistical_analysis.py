"""Unit tests for src.statistics.statistical_analysis using synthetic DataFrames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.statistics.statistical_analysis import (
    apply_multiple_testing_correction,
    assess_normality,
    compute_all_confidence_intervals,
    compute_correlation_analysis,
    compute_descriptive_statistics,
    compute_distribution_summaries,
    compute_grouped_dbh_statistics,
    fit_simple_linear_regression,
    mean_confidence_interval,
    run_all_hypothesis_tests,
    run_chi_square_test,
    run_statistical_analysis,
    run_two_group_dbh_test,
    wilson_score_interval,
)


def _make_synthetic_cleaned_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic cleaned tree census DataFrame with known properties."""
    rng = np.random.default_rng(seed)
    boroughs = np.array(["Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"])
    boro = rng.choice(boroughs, size=n, p=[0.15, 0.15, 0.25, 0.30, 0.15])

    # Right-skewed tree_dbh correlated with longitude and health status
    lon_map = {
        "Staten Island": -74.15,
        "Manhattan": -73.97,
        "Brooklyn": -73.94,
        "Bronx": -73.88,
        "Queens": -73.80,
    }
    longitude = np.array([lon_map[b] + rng.normal(0.0, 0.02) for b in boro])
    latitude = 40.70 + rng.normal(0.0, 0.05, size=n)

    status = rng.choice(
        ["Excellent", "Good", "Poor", "Dead"],
        size=n,
        p=[0.24, 0.65, 0.09, 0.02],
    )
    base_dbh = np.round(rng.lognormal(mean=2.3, sigma=0.55, size=n) + (longitude + 74.15) * 18.0)
    base_dbh = np.clip(base_dbh, 1.0, 60.0)
    # Make Dead/Poor slightly smaller on average
    base_dbh = np.where(np.isin(status, ["Poor", "Dead"]), np.maximum(1.0, base_dbh - 4.0), base_dbh)
    base_dbh[0] = np.nan  # Include missing tree_dbh like nonpositive->NaN

    trunk_dmg = np.where(
        np.isin(status, ["Poor", "Dead"]),
        rng.choice(["Cavity", "Trunk Wound", "Unknown"], size=n, p=[0.4, 0.4, 0.2]),
        rng.choice(["Unknown", "Torn Bark"], size=n, p=[0.85, 0.15]),
    )
    trunk_dmg_is_missing = (trunk_dmg == "Unknown").astype(int)

    sidw_raise = (base_dbh > 12).astype(int)
    sidw_crack = rng.integers(0, 2, size=n)
    horz_blck = (base_dbh < 8).astype(int)
    vert_wall = rng.integers(0, 2, size=n)
    horz_grate = rng.integers(0, 2, size=n)
    horz_plant = rng.integers(0, 2, size=n)
    inf_paving = (base_dbh > 14).astype(int)
    inf_wires = rng.integers(0, 2, size=n)
    inf_guard = rng.integers(0, 2, size=n)
    wire_prime = rng.integers(0, 2, size=n)

    return pd.DataFrame(
        {
            "OBJECTID": np.arange(1, n + 1),
            "tree_dbh": base_dbh,
            "latitude": latitude,
            "longitude": longitude,
            "x_sp": 1000000.0 + (longitude + 73.9) * 200000.0,
            "y_sp": 195000.0 + (latitude - 40.7) * 300000.0,
            "cen_year": rng.choice([2005, 2006], size=n),
            "zipcode": rng.integers(10001, 11697, size=n),
            "cb_num": rng.integers(101, 504, size=n),
            "cncldist": rng.integers(1, 52, size=n),
            "st_assem": rng.integers(23, 88, size=n),
            "st_senate": rng.integers(10, 37, size=n),
            "status": status,
            "boroname": boro,
            "trunk_dmg": trunk_dmg,
            "trunk_dmg_is_missing": trunk_dmg_is_missing,
            "pit_type": rng.choice(["Sidewalk Pit", "Lawn", "Continuous Pit"], size=n),
            "soil_lvl": rng.choice(["Level", "Above", "Below"], size=n),
            "tree_loc": rng.choice(["Front", "Side", "Across"], size=n),
            "sidw_raise": sidw_raise,
            "sidw_crack": sidw_crack,
            "horz_blck": horz_blck,
            "vert_wall": vert_wall,
            "horz_grate": horz_grate,
            "horz_plant": horz_plant,
            "inf_paving": inf_paving,
            "inf_wires": inf_wires,
            "inf_guard": inf_guard,
            "wire_prime": wire_prime,
        }
    )


def test_descriptive_and_grouped_statistics() -> None:
    df = pd.DataFrame(
        {
            "tree_dbh": [2.0, 4.0, 4.0, 6.0, 14.0, np.nan],
            "status": ["Dead", "Poor", "Good", "Good", "Excellent", "Dead"],
            "boroname": ["Bronx", "Bronx", "Queens", "Queens", "Queens", "Bronx"],
        }
    )
    desc = compute_descriptive_statistics(df, columns=["tree_dbh"])
    row = desc.iloc[0]
    assert row["count"] == 5
    assert row["missing_count"] == 1
    assert row["mean"] == pytest.approx(6.0)
    assert row["median"] == pytest.approx(4.0)
    assert row["mode"] == pytest.approx(4.0)
    assert row["q1"] == pytest.approx(4.0)
    assert row["q3"] == pytest.approx(6.0)
    assert row["iqr"] == pytest.approx(2.0)
    assert row["variance"] == pytest.approx(22.0)
    assert row["std"] == pytest.approx(np.sqrt(22.0))

    grouped = compute_grouped_dbh_statistics(df, "status")
    assert list(grouped["group"]) == ["Excellent", "Good", "Poor", "Dead"]
    assert int(grouped.loc[grouped["group"] == "Good", "count"].iloc[0]) == 2


def test_normality_assessment_detects_skewness() -> None:
    rng = np.random.default_rng(7)
    skewed = pd.Series(rng.exponential(scale=10.0, size=1000))
    res = assess_normality(skewed, "exp_var")
    assert res["n"] == 1000
    assert res["skewness"] > 1.0
    assert res["dagostino_p"] < 0.05
    assert res["shapiro_p"] < 0.05
    assert res["is_normal"] is False
    assert "Non-normal" in res["conclusion"]


def test_distribution_summaries_status_counts() -> None:
    df = _make_synthetic_cleaned_df(n=100)
    dist = compute_distribution_summaries(df)
    status_df = dist["status_distribution"]
    assert int(status_df["count"].sum()) == 100
    assert status_df["proportion"].sum() == pytest.approx(1.0)
    assert "tree_dbh" in set(dist["normality"]["variable"])
    assert "log1p_tree_dbh" in set(dist["normality"]["variable"])


def test_two_group_tests_and_multiple_testing_correction() -> None:
    df = _make_synthetic_cleaned_df(n=200, seed=11)
    records = run_two_group_dbh_test(
        df,
        test_id="healthy_vs_unhealthy",
        group_a_mask=df["status"].isin(["Excellent", "Good"]),
        group_b_mask=df["status"].isin(["Poor", "Dead"]),
        group_a_label="Healthy",
        group_b_label="Unhealthy",
    )
    assert len(records) == 3
    names = {r["test_id"] for r in records}
    assert names == {
        "healthy_vs_unhealthy_student_t",
        "healthy_vs_unhealthy_welch_t",
        "healthy_vs_unhealthy_mann_whitney_u",
    }

    chi = run_chi_square_test(df, "boroname", "status")
    assert chi["effect_size_name"] == "Cramer's V"
    assert 0.0 <= chi["effect_size"] <= 1.0

    all_tests = run_all_hypothesis_tests(df, alpha=0.05)
    assert {
        "p_value",
        "p_value_bonferroni",
        "reject_bonferroni",
        "p_value_fdr_bh",
        "reject_fdr_bh",
    }.issubset(all_tests.columns)
    assert (all_tests["p_value_bonferroni"] >= all_tests["p_value"] - 1e-15).all()
    assert (all_tests["p_value_fdr_bh"] >= all_tests["p_value"] - 1e-15).all()


def test_apply_multiple_testing_correction_values() -> None:
    raw = pd.DataFrame({"p_value": [0.001, 0.02, 0.04, 0.50]})
    corr = apply_multiple_testing_correction(raw, alpha=0.05)
    assert corr["p_value_bonferroni"].tolist() == pytest.approx([0.004, 0.08, 0.16, 1.0])
    assert corr["reject_bonferroni"].tolist() == [True, False, False, False]
    assert corr["reject_fdr_bh"].tolist() == [True, True, False, False]


def test_wilson_and_mean_confidence_intervals() -> None:
    p_hat, low, high = wilson_score_interval(successes=20, n=100, alpha=0.05)
    assert p_hat == pytest.approx(0.20)
    assert 0.0 < low < p_hat < high < 1.0
    # Known Wilson score interval for 20/100 at 95%: ~[0.1334, 0.2888]
    assert low == pytest.approx(0.13335, abs=1e-3)
    assert high == pytest.approx(0.28883, abs=1e-3)

    ci = mean_confidence_interval(pd.Series([10.0, 12.0, 14.0, 16.0]))
    assert ci["estimate"] == pytest.approx(13.0)
    assert ci["ci_lower"] < 13.0 < ci["ci_upper"]

    df = _make_synthetic_cleaned_df(n=150)
    ci_df = compute_all_confidence_intervals(df)
    assert "Proportion Poor" in set(ci_df["metric"])
    assert "Proportion Dead" in set(ci_df["metric"])
    assert any(s.startswith("Borough: ") for s in ci_df["scope"])


def test_correlation_and_ols_regression() -> None:
    # Exact linear trend y = 2 + 3*x + small noise
    rng = np.random.default_rng(123)
    x = np.linspace(-74.2, -73.7, 200)
    y = 2.0 + 3.0 * (x + 74.2) + rng.normal(0.0, 0.05, size=200)
    df = pd.DataFrame(
        {
            "tree_dbh": y,
            "longitude": x,
            "latitude": 40.7 + rng.normal(0, 0.02, 200),
            "sidw_raise": (y > 2.8).astype(int),
            "status": rng.choice(["Good", "Excellent", "Poor", "Dead"], size=200),
        }
    )

    corr = compute_correlation_analysis(df)
    assert corr["pearson"].loc["tree_dbh", "longitude"] > 0.9
    assert corr["spearman"].loc["tree_dbh", "longitude"] > 0.9

    ols = fit_simple_linear_regression(df, target_col="tree_dbh", predictor_col="longitude")
    slope_row = ols["coefficients"].loc[ols["coefficients"]["term"] == "longitude"].iloc[0]
    assert slope_row["coef"] == pytest.approx(3.0, abs=0.15)
    assert slope_row["ci_lower_95"] < slope_row["coef"] < slope_row["ci_upper_95"]
    assert ols["metrics"]["r_squared"] > 0.95
    assert ols["metrics"]["adj_r_squared"] <= ols["metrics"]["r_squared"]


def test_end_to_end_pipeline_on_synthetic_csv(tmp_path: Path) -> None:
    df = _make_synthetic_cleaned_df(n=120)
    csv_path = tmp_path / "cleaned_tree_census.csv"
    hyp_path = tmp_path / "hypothesis_testing_results.csv"
    viz_dir = tmp_path / "viz"
    summary_json = tmp_path / "summary.json"
    df.to_csv(csv_path, index=False)

    res = run_statistical_analysis(
        cleaned_csv_path=csv_path,
        hypothesis_csv_path=hyp_path,
        visualizations_dir=viz_dir,
        summary_json_path=summary_json,
    )

    assert res["df_shape"] == df.shape
    assert hyp_path.is_file()
    assert summary_json.is_file()
    loaded_hyp = pd.read_csv(hyp_path)
    assert not loaded_hyp.empty
    assert len(res["visualization_paths"]) == 6
    for p in res["visualization_paths"]:
        assert p.is_file() and p.stat().st_size > 0
    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["dataset_shape"] == [df.shape[0], df.shape[1]]
