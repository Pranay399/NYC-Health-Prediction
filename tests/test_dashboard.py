"""Tests for deployment/dashboard.py helper functions and payload parity."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from deployment.dashboard import (
    DEFAULT_MLFLOW_DB,
    PRESET_TREES,
    build_prediction_payload,
    load_csv_if_exists,
    load_mlflow_snapshot,
)


def test_build_prediction_payload_from_presets() -> None:
    """Every dashboard preset should produce a valid TreePredictionRequest payload."""
    for preset in PRESET_TREES.values():
        flags = {k: True for k in preset["active_flags"]}
        payload = build_prediction_payload(
            tree_dbh=preset["tree_dbh"],
            boroname=preset["boroname"],
            tree_loc=preset["tree_loc"],
            pit_type=preset["pit_type"],
            soil_lvl=preset["soil_lvl"],
            spc_latin=preset["spc_latin"],
            spc_common=preset["spc_common"],
            trunk_dmg=preset["trunk_dmg"],
            cen_year=preset["cen_year"],
            latitude=preset["latitude"],
            longitude=preset["longitude"],
            zipcode=preset["zipcode"],
            nta=preset["nta"],
            address=preset["address"],
            binary_flags=flags,
        )
        assert payload["boroname"] == preset["boroname"]
        assert payload["borocode"] in {1, 2, 3, 4, 5}
        for flag in preset["active_flags"]:
            assert payload[flag] == "Yes"


def test_build_prediction_payload_rejects_invalid_bounds() -> None:
    """Out-of-bounds NYC coordinates should raise Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        build_prediction_payload(
            tree_dbh=10.0,
            boroname="Brooklyn",
            tree_loc="Front",
            pit_type="Sidewalk Pit",
            soil_lvl="Level",
            spc_latin="PYRUS CALLERYANA",
            spc_common="PEAR, CALLERY",
            trunk_dmg=None,
            cen_year=2005,
            latitude=35.0,
            longitude=-74.0,
            zipcode=11219,
            nta="BK88",
            address="100 MAIN ST",
            binary_flags={},
        )


def test_load_csv_and_mlflow_snapshot_handles_missing(tmp_path: Path) -> None:
    """Missing CSV or MLflow DB paths should return safe empty/unavailable results."""
    assert load_csv_if_exists(tmp_path / "missing.csv") is None
    snap = load_mlflow_snapshot(tmp_path / "missing.db")
    assert snap["available"] is False

    if DEFAULT_MLFLOW_DB.is_file():
        live_snap = load_mlflow_snapshot(DEFAULT_MLFLOW_DB)
        assert live_snap["available"] is True
        assert len(live_snap["runs_df"]) == 5
        assert len(live_snap["versions_df"]) >= 1
