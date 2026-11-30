"""Unit tests for src.data.viya_connector."""

from __future__ import annotations

import types
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.data import viya_connector
from src.data.viya_connector import ViyaConfig, ViyaConnector


def test_auto_fallback_to_pandas_without_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """When no CAS/SASPy env vars are set, auto mode falls back cleanly to pandas."""
    for var in (
        "CAS_HOST",
        "CASHOST",
        "CAS_PORT",
        "CASPORT",
        "SASPY_CFGNAME",
        "VIYA_BACKEND",
    ):
        monkeypatch.delenv(var, raising=False)

    connector = ViyaConnector()
    backend = connector.connect()

    assert backend == "pandas"
    assert connector.backend == "pandas"
    assert connector.is_connected is True

    status = connector.status()
    assert status["backend"] == "pandas"
    assert status["connected"] is True

    connector.close()
    assert connector.is_connected is False
    assert connector.backend == "disconnected"


def test_load_csv_pandas_fallback(tmp_path: Path) -> None:
    """load_csv reads a local CSV via pandas and caches it under the table name."""
    csv_path = tmp_path / "sample_trees.csv"
    csv_path.write_text("tree_id,status,spc_common\n1,Good,London planetree\n2,Poor,Honeylocust\n")

    with ViyaConnector(ViyaConfig(prefer_backend="pandas")) as conn:
        df = conn.load_csv(csv_path, table_name="trees_sample")
        assert list(df.columns) == ["tree_id", "status", "spc_common"]
        assert len(df) == 2

        cached = conn.get_dataframe("trees_sample")
        pd.testing.assert_frame_equal(df, cached)


def test_load_csv_missing_file_raises(tmp_path: Path) -> None:
    """load_csv raises FileNotFoundError when the CSV file does not exist."""
    missing = tmp_path / "does_not_exist.csv"
    connector = ViyaConnector(ViyaConfig(prefer_backend="pandas"))
    with pytest.raises(FileNotFoundError):
        connector.load_csv(missing)


def test_auto_fallback_when_swat_missing_or_cas_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto mode falls back to pandas if CAS host is set but swat is absent or fails."""
    monkeypatch.setattr(viya_connector, "_optional_import", lambda name: None)
    conn = ViyaConnector(ViyaConfig(cas_host="viya.example.com", prefer_backend="auto"))
    assert conn.connect() == "pandas"

    # Simulate swat installed, but CAS() raises connection error
    fake_swat = types.SimpleNamespace(
        CAS=MagicMock(side_effect=OSError("CAS server unreachable"))
    )
    monkeypatch.setattr(
        viya_connector,
        "_optional_import",
        lambda name: fake_swat if name == "swat" else None,
    )
    conn2 = ViyaConnector(ViyaConfig(cas_host="viya.example.com", prefer_backend="auto"))
    assert conn2.connect() == "pandas"


def test_explicit_cas_mode_raises_without_swat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit cas backend raises RuntimeError if swat is not installed."""
    monkeypatch.setattr(viya_connector, "_optional_import", lambda name: None)
    conn = ViyaConnector(ViyaConfig(cas_host="viya.example.com", prefer_backend="cas"))
    with pytest.raises(RuntimeError, match="swat"):
        conn.connect()


def test_mocked_cas_backend_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Explicit cas backend uses swat.CAS for connect, load_csv, register, and close."""
    expected_df = pd.DataFrame({"tree_id": [101], "status": ["Good"]})
    mock_castable = MagicMock()
    mock_castable.to_frame.return_value = expected_df

    mock_cas_session = MagicMock()
    mock_cas_session.read_csv.return_value = mock_castable
    mock_cas_session.CASTable.return_value = mock_castable

    fake_swat = types.SimpleNamespace(CAS=MagicMock(return_value=mock_cas_session))
    monkeypatch.setattr(
        viya_connector,
        "_optional_import",
        lambda name: fake_swat if name == "swat" else None,
    )

    csv_path = tmp_path / "trees.csv"
    csv_path.write_text("tree_id,status\n101,Good\n")

    cfg = ViyaConfig(
        cas_host="cas.internal",
        cas_port=5570,
        caslib="TreeCaslib",
        prefer_backend="cas",
    )
    with ViyaConnector(cfg) as conn:
        assert conn.backend == "cas"
        loaded = conn.load_csv(csv_path, table_name="nyc_trees")
        pd.testing.assert_frame_equal(loaded, expected_df)
        fetched = conn.get_dataframe("nyc_trees")
        pd.testing.assert_frame_equal(fetched, expected_df)

    fake_swat.CAS.assert_called_once_with(hostname="cas.internal", port=5570)
    mock_cas_session.close.assert_called_once()


def test_mocked_saspy_backend_lifecycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Explicit saspy backend uses saspy.SASsession for connect, load_csv, and close."""
    expected_df = pd.DataFrame({"tree_id": [202], "status": ["Fair"]})
    mock_sasdata = MagicMock()
    mock_sasdata.to_df.return_value = expected_df

    mock_session = MagicMock()
    mock_session.read_csv.return_value = mock_sasdata
    mock_session.sasdata.return_value = mock_sasdata

    fake_saspy = types.SimpleNamespace(SASsession=MagicMock(return_value=mock_session))
    monkeypatch.setattr(
        viya_connector,
        "_optional_import",
        lambda name: fake_saspy if name == "saspy" else None,
    )

    csv_path = tmp_path / "trees.csv"
    csv_path.write_text("tree_id,status\n202,Fair\n")

    cfg = ViyaConfig(saspy_cfgname="oda", prefer_backend="saspy")
    with ViyaConnector(cfg) as conn:
        assert conn.backend == "saspy"
        loaded = conn.load_csv(csv_path, table_name="nyc_trees")
        pd.testing.assert_frame_equal(loaded, expected_df)
        fetched = conn.get_dataframe("nyc_trees")
        pd.testing.assert_frame_equal(fetched, expected_df)

    fake_saspy.SASsession.assert_called_once_with(cfgname="oda")
    mock_session.endsas.assert_called_once()


def test_config_from_env_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """ViyaConfig.from_env validates CAS_PORT and VIYA_BACKEND values."""
    monkeypatch.setenv("CAS_PORT", "not-an-int")
    with pytest.raises(ValueError, match="CAS port"):
        ViyaConfig.from_env()

    monkeypatch.setenv("CAS_PORT", "5570")
    monkeypatch.setenv("VIYA_BACKEND", "invalid_engine")
    with pytest.raises(ValueError, match="VIYA_BACKEND"):
        ViyaConfig.from_env()
