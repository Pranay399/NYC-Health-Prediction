# SAS Viya & Local Environment Audit

**Project:** NYC Street Tree Health Prediction  
**Audit Scope:** Section 3 — Local Compute, Python Ecosystem, and SAS Viya / CAS Readiness  
**Target Directory:** `C:\Users\prana\.gemini\antigravity\scratch\NYC-Street-Tree-Health-Prediction`

---

## 1. Host System Specifications (Observed)

| Metric | Observed Value | Source / Check |
| :--- | :--- | :--- |
| Operating System | `Windows-11-10.0.26300-SP0` (Version `10.0.26300`) | `platform.platform()`, `platform.version()` |
| Architecture | `AMD64` | `platform.machine()` |
| Logical CPU Cores | `18` | `os.cpu_count()` |
| Physical RAM (Total) | `15.43 GB` | Win32 `GlobalMemoryStatusEx` |
| Physical RAM (Available at audit) | `2.14 GB` | Win32 `GlobalMemoryStatusEx` |
| Disk Capacity (`C:\`) | `951.65 GB` total / `427.01 GB` free | `shutil.disk_usage("C:\\")` |
| Python Version | `3.13.1` (`[MSC v.1942 64 bit (AMD64)]`) | `sys.version` |
| Python Executable | `C:\Python313\python.exe` | `sys.executable` |
| Git Binary | `C:\Program Files\Git\cmd\git.EXE` | `shutil.which("git")` |

> **Operational Note:** Available physical RAM at audit time was `2.14 GB` out of `15.43 GB`. Downstream data-loading and feature-engineering pipelines for the 2005 NYC Street Tree Census should use explicit dtypes, column pruning, or chunked reads to avoid memory pressure.

---

## 2. Python Library Audit (Observed)

Checked via `importlib.metadata.version(...)`, `importlib.util.find_spec(...)`, and direct import testing for `statsmodels`:

| Package | Import Name | Status | Installed Version | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `pandas` | `pandas` | **Installed** | `2.2.3` | Local tabular processing & fallback backend |
| `numpy` | `numpy` | **Installed** | `2.2.2` | Numerical arrays |
| `matplotlib` | `matplotlib` | **Installed** | `3.10.1` | Visualization |
| `seaborn` | `seaborn` | **Installed** | `0.13.2` | Statistical visualization |
| `scipy` | `scipy` | **Installed** | `1.15.2` | Hypothesis tests & scientific computing |
| `scikit-learn` | `sklearn` | **Installed** | `1.6.1` | Classical ML, pipelines, metrics |
| `statsmodels` | `statsmodels` | **MISSING** | `—` | `import statsmodels` raises `ModuleNotFoundError: No module named 'statsmodels'` |
| `xgboost` | `xgboost` | **Installed** | `3.1.2` | Gradient boosted trees |
| `shap` | `shap` | **Installed** | `0.50.0` | Model explainability |
| `mlflow` | `mlflow` | **Installed** | `3.16.1` | Experiment tracking |
| `fastapi` | `fastapi` | **Installed** | `0.115.6` | Serving API |
| `uvicorn` | `uvicorn` | **Installed** | `0.34.0` | ASGI server |
| `pytest` | `pytest` | **Installed** | `8.3.4` | Installed in `C:\Python313`; not on `PATH` (use `python -m pytest`) |
| `jupyter` | `jupyter` | **Installed** | `1.1.1` | Installed in `C:\Python313`; not on `PATH` (use `python -m jupyter`) |
| `jupyterlab` | `jupyterlab` | **Installed** | `4.4.5` | Installed in `C:\Python313`; not on `PATH` (use `python -m jupyterlab`) |
| `swat` | `swat` | **MISSING** | `—` | SAS Viya CAS Python client not installed |
| `saspy` | `saspy` | **MISSING** | `—` | SASPy Python-to-SAS interface not installed |

---

## 3. SAS Viya / CAS / SAS Studio Readiness

| Check | Observed Result |
| :--- | :--- |
| SAS / CAS / Viya / SWAT env vars (`SAS*`, `CAS*`, `VIYA*`, `SWAT*`) | **None set** (`[]`) |
| `sas` executable on `PATH` | **Not found** (`None`) |
| `C:\Program Files\SASHome` | **Absent** (`False`) |
| `C:\Program Files (x86)\SASHome` | **Absent** (`False`) |
| `~/saspy`, `~/.saspy`, `~/.authinfo`, `~/_authinfo` | **Absent** (`False`) |
| `swat` / `saspy` Python packages | **Not installed** |

### Readiness Assessment & Architecture Decision

1. **SAS Viya / CAS Availability:** No SAS Viya CAS server, SAS Studio runtime, `swat`, or `saspy` client is configured or reachable in the current environment.
2. **JupyterLab Availability:** `jupyter` (`1.1.1`) and `jupyterlab` (`4.4.5`) are installed in `C:\Python313\python.exe` and can be invoked via `python -m jupyterlab` (note: `jupyter` and `jupyter-lab` scripts are not currently on the system `PATH`).
3. **Missing `statsmodels`:** `statsmodels` is not installed (`ModuleNotFoundError`). Statistical inference modules requiring parametric regression tables, ANOVA, or VIF should either use `scipy` (`1.15.2`) / `scikit-learn` (`1.6.1`) or explicitly guard/require `pip install statsmodels`.
4. **Adapter Strategy (`src/data/viya_connector.py`):** To preserve dual compatibility with an enterprise SAS Viya / SASPy deployment while enabling immediate local execution, `ViyaConnector` supports `swat` (CAS), `saspy`, and automatic fallback to local `pandas` when no CAS/SASPy server or client is available.
