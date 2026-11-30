"""SAS Viya (CAS / SASPy) data connector with automatic local Pandas fallback.

Provides a unified interface for loading tabular datasets and managing
connections across three backends:
1. ``cas``: SAS Viya Cloud Analytic Services via ``swat``
2. ``saspy``: Traditional / Viya SAS Compute via ``saspy``
3. ``pandas``: Local in-memory fallback using ``pandas.DataFrame``
"""

from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import pandas as pd

logger = logging.getLogger(__name__)

BackendType = Literal["auto", "cas", "saspy", "pandas"]


def _optional_import(module_name: str) -> Optional[Any]:
    """Import an optional dependency, returning None if unavailable."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


@dataclass
class ViyaConfig:
    """Connection configuration for SAS Viya CAS, SASPy, or local Pandas."""

    cas_host: Optional[str] = None
    cas_port: Optional[int] = None
    cas_protocol: Optional[str] = None
    cas_user: Optional[str] = None
    cas_password: Optional[str] = None
    cas_authinfo: Optional[str] = None
    caslib: str = "Public"
    saspy_cfgname: Optional[str] = None
    prefer_backend: BackendType = "auto"

    @classmethod
    def from_env(cls) -> "ViyaConfig":
        """Build configuration from standard SAS Viya / CAS environment variables."""
        raw_port = os.getenv("CAS_PORT") or os.getenv("CASPORT")
        parsed_port: Optional[int] = None
        if raw_port:
            try:
                parsed_port = int(raw_port)
            except ValueError as exc:
                raise ValueError(f"Invalid CAS port value: {raw_port!r}") from exc

        raw_backend = (os.getenv("VIYA_BACKEND") or "auto").strip().lower()
        if raw_backend not in {"auto", "cas", "saspy", "pandas"}:
            raise ValueError(
                f"Unsupported VIYA_BACKEND={raw_backend!r}; "
                "expected one of 'auto', 'cas', 'saspy', 'pandas'."
            )

        return cls(
            cas_host=os.getenv("CAS_HOST") or os.getenv("CASHOST") or None,
            cas_port=parsed_port,
            cas_protocol=os.getenv("CAS_PROTOCOL") or os.getenv("CASPROTOCOL") or None,
            cas_user=os.getenv("CAS_USER") or os.getenv("CASUSER") or None,
            cas_password=os.getenv("CAS_PASSWORD") or os.getenv("CASPASSWORD") or None,
            cas_authinfo=os.getenv("CAS_AUTHINFO") or os.getenv("AUTHINFO") or None,
            caslib=os.getenv("CAS_CASLIB") or "Public",
            saspy_cfgname=os.getenv("SASPY_CFGNAME") or None,
            prefer_backend=raw_backend,  # type: ignore[arg-type]
        )


class ViyaConnector:
    """Adapter for SAS Viya CAS (swat) and SASPy with local Pandas fallback."""

    def __init__(self, config: Optional[ViyaConfig] = None) -> None:
        self.config = config or ViyaConfig.from_env()
        self._backend: Optional[str] = None
        self._cas_conn: Any = None
        self._sas_session: Any = None
        self._local_tables: dict[str, pd.DataFrame] = {}

    @property
    def backend(self) -> str:
        """Return the active backend name or ``'disconnected'``."""
        return self._backend or "disconnected"

    @property
    def is_connected(self) -> bool:
        """Return True once a backend session (including local fallback) is active."""
        return self._backend is not None

    def connect(self) -> str:
        """Establish a connection using configured preference and available clients.

        In ``auto`` mode, tries CAS (if ``cas_host`` is configured and ``swat`` is
        installed), then SASPy (if ``saspy_cfgname`` is configured and ``saspy``
        is installed), and otherwise falls back cleanly to local ``pandas``.
        """
        pref = self.config.prefer_backend

        if pref == "pandas":
            self._backend = "pandas"
            logger.info("Using local Pandas backend by configuration.")
            return self._backend

        if pref == "cas":
            self._connect_cas(raise_on_failure=True)
            return self._backend  # type: ignore[return-value]

        if pref == "saspy":
            self._connect_saspy(raise_on_failure=True)
            return self._backend  # type: ignore[return-value]

        # Auto-discovery mode: CAS -> SASPy -> Pandas fallback
        if self.config.cas_host and self._connect_cas(raise_on_failure=False):
            return self._backend  # type: ignore[return-value]

        if self.config.saspy_cfgname and self._connect_saspy(raise_on_failure=False):
            return self._backend  # type: ignore[return-value]

        self._backend = "pandas"
        logger.info(
            "No active SAS Viya CAS or SASPy configuration detected; "
            "using local Pandas fallback."
        )
        return self._backend

    def _connect_cas(self, raise_on_failure: bool) -> bool:
        swat = _optional_import("swat")
        if swat is None:
            msg = "swat package is not installed; cannot connect to SAS Viya CAS."
            if raise_on_failure:
                raise RuntimeError(msg)
            logger.warning("%s Falling back.", msg)
            return False

        if not self.config.cas_host:
            msg = "CAS host is not configured (set cas_host or CAS_HOST)."
            if raise_on_failure:
                raise ValueError(msg)
            return False

        kwargs: dict[str, Any] = {
            "hostname": self.config.cas_host,
        }
        if self.config.cas_port is not None:
            kwargs["port"] = self.config.cas_port
        if self.config.cas_protocol:
            kwargs["protocol"] = self.config.cas_protocol
        if self.config.cas_user:
            kwargs["username"] = self.config.cas_user
        if self.config.cas_password:
            kwargs["password"] = self.config.cas_password
        if self.config.cas_authinfo:
            kwargs["authinfo"] = self.config.cas_authinfo

        try:
            self._cas_conn = swat.CAS(**kwargs)
            self._backend = "cas"
            logger.info("Connected to SAS Viya CAS at %s.", self.config.cas_host)
            return True
        except Exception as exc:
            if raise_on_failure:
                raise ConnectionError(f"Failed to connect to CAS: {exc}") from exc
            logger.warning("CAS connection failed (%s); falling back.", exc)
            return False

    def _connect_saspy(self, raise_on_failure: bool) -> bool:
        saspy = _optional_import("saspy")
        if saspy is None:
            msg = "saspy package is not installed; cannot start SASPy session."
            if raise_on_failure:
                raise RuntimeError(msg)
            logger.warning("%s Falling back.", msg)
            return False

        kwargs: dict[str, Any] = {}
        if self.config.saspy_cfgname:
            kwargs["cfgname"] = self.config.saspy_cfgname

        try:
            self._sas_session = saspy.SASsession(**kwargs)
            self._backend = "saspy"
            logger.info("Connected to SAS via SASPy.")
            return True
        except Exception as exc:
            if raise_on_failure:
                raise ConnectionError(f"Failed to connect via SASPy: {exc}") from exc
            logger.warning("SASPy connection failed (%s); falling back.", exc)
            return False

    def status(self) -> dict[str, Any]:
        """Return diagnostic information about the connector and optional clients."""
        return {
            "backend": self.backend,
            "connected": self.is_connected,
            "cas_host": self.config.cas_host,
            "caslib": self.config.caslib,
            "swat_installed": _optional_import("swat") is not None,
            "saspy_installed": _optional_import("saspy") is not None,
            "cached_local_tables": sorted(self._local_tables.keys()),
        }

    def load_csv(
        self,
        file_path: str | Path,
        table_name: Optional[str] = None,
        caslib: Optional[str] = None,
        **read_csv_kwargs: Any,
    ) -> pd.DataFrame:
        """Load a CSV file through the active backend and return a DataFrame.

        If not already connected, ``connect()`` is called automatically.
        """
        if not self.is_connected:
            self.connect()

        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV dataset not found: {path}")

        resolved_name = table_name or path.stem
        resolved_caslib = caslib or self.config.caslib

        if self._backend == "cas":
            castable = self._cas_conn.read_csv(
                str(path),
                casout={"name": resolved_name, "caslib": resolved_caslib, "replace": True},
                **read_csv_kwargs,
            )
            return castable.to_frame()

        if self._backend == "saspy":
            sas_data = self._sas_session.read_csv(str(path), table=resolved_name)
            return sas_data.to_df()

        df = pd.read_csv(path, **read_csv_kwargs)
        self._local_tables[resolved_name] = df
        return df

    def register_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        caslib: Optional[str] = None,
    ) -> Any:
        """Store or upload an in-memory DataFrame into the active backend."""
        if not self.is_connected:
            self.connect()

        resolved_caslib = caslib or self.config.caslib

        if self._backend == "cas":
            return self._cas_conn.upload_frame(
                df,
                casout={"name": table_name, "caslib": resolved_caslib, "replace": True},
            )

        if self._backend == "saspy":
            return self._sas_session.df2sd(df, table=table_name)

        self._local_tables[table_name] = df
        return df

    def get_dataframe(self, table_name: str, caslib: Optional[str] = None) -> pd.DataFrame:
        """Retrieve a previously registered or loaded table as a Pandas DataFrame."""
        if not self.is_connected:
            raise RuntimeError("Connector is not connected.")

        resolved_caslib = caslib or self.config.caslib

        if self._backend == "cas":
            return self._cas_conn.CASTable(table_name, caslib=resolved_caslib).to_frame()

        if self._backend == "saspy":
            return self._sas_session.sasdata(table_name).to_df()

        if table_name not in self._local_tables:
            raise KeyError(f"Local table {table_name!r} not found.")
        return self._local_tables[table_name]

    def close(self) -> None:
        """Close any active CAS or SASPy connection and reset backend state."""
        if self._cas_conn is not None:
            try:
                self._cas_conn.close()
            finally:
                self._cas_conn = None

        if self._sas_session is not None:
            try:
                self._sas_session.endsas()
            finally:
                self._sas_session = None

        self._local_tables.clear()
        self._backend = None

    def __enter__(self) -> "ViyaConnector":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
