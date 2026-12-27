# Phase 1 – Step 1.2: Environment Setup Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (Passed all verification checks)

## 1. System Information

| Property | Value |
| --- | --- |
| Operating System | macOS 26.5.2 (Build `25F84`) |
| Kernel | Darwin 25.5.0 (`RELEASE_ARM64_T8132`) |
| CPU Architecture | `arm64` — **Apple M4** (Apple Silicon) |
| Total RAM | 16.00 GB |
| Available Disk Space | 112 GiB available (`/` and `/System/Volumes/Data`) |
| Default System Python | `/opt/anaconda3/bin/python3` (`Python 3.13.9`) |
| Python 3.11 Path | `/opt/homebrew/bin/python3.11` (`Python 3.11.15`) |

## 2. Python Virtual Environment

| Property | Value |
| --- | --- |
| Environment Path | `bert-text-classification/.venv` |
| Python Executable | `bert-text-classification/.venv/bin/python` |
| Python Version | `3.11.15` |
| `pip` Version | `26.3.1` |
| `setuptools` Version | `84.2.1` |
| `wheel` Version | `0.48.0` |
| Global Python Modified? | No |

## 3. Installed Core Dependencies (Exact Versions)

Pinned in `requirements.txt`:

| Category | Package | Exact Version |
| --- | --- | --- |
| Core Data Processing | `numpy` | `1.26.4` |
| Core Data Processing | `pandas` | `2.3.3` |
| Core Data Processing | `pyarrow` | `19.0.1` |
| Traditional ML | `scikit-learn` | `1.9.1` |
| Traditional ML | `scipy` | `1.17.1` |
| Traditional ML | `joblib` | `1.6.0` |
| Deep Learning & HF | `torch` | `2.16.0` |
| Deep Learning & HF | `transformers` | `4.57.6` |
| Deep Learning & HF | `datasets` | `3.6.0` |
| Deep Learning & HF | `tokenizers` | `0.22.2` |
| Deep Learning & HF | `accelerate` | `1.16.0` |
| Deep Learning & HF | `evaluate` | `0.4.6` |
| Visualization | `matplotlib` | `3.11.2` |
| Visualization | `seaborn` | `0.13.2` |
| Development | `jupyterlab` | `4.7.0` |
| Development | `ipykernel` | `6.31.0` |
| Development | `tqdm` | `4.70.2` |
| API & Frontend | `fastapi` | `0.168.5` |
| API & Frontend | `uvicorn[standard]` | `0.58.0` |
| API & Frontend | `pydantic` | `2.14.4` |
| API & Frontend | `streamlit` | `1.69.0` |
| API & Frontend | `requests` | `2.34.2` |
| Config & Utilities | `python-dotenv` | `1.2.5` |
| Config & Utilities | `pyyaml` | `6.0.5` |
| Testing | `pytest` | `8.4.2` |
| Testing | `httpx` | `0.29.0` |

Dependency consistency check (`pip check`): **No broken requirements found.**

## 4. Hardware Acceleration Results

- **Platform:** Apple Silicon (`arm64`, Apple M4)
- **CUDA Installed / Available:** No (`False`) — CUDA was intentionally not installed on macOS.
- **PyTorch MPS Built:** `True`
- **PyTorch MPS Available:** `True`
- **CPU Tensor Test:** `256 x 256` `torch.float32` matrix multiplication succeeded on `cpu`.
- **MPS Tensor Test:** `256 x 256` `torch.float32` matrix multiplication + `torch.mps.synchronize()` succeeded on `mps:0`.

## 5. Verification Results

- Python `3.11.15` and `pip 26.3.1` verified inside `.venv`.
- All 26 required and supporting libraries imported cleanly with no runtime errors.
- `jupyter-lab --version` returned `4.7.0`.
- `pip check` reported `No broken requirements found.`
- Both CPU and MPS tensor operations passed.
- IMDb dataset was **not** downloaded.
- No notebooks or model training code were created.

## 6. Warnings & Compatibility Issues Resolved

- **Detected Issue:** During initial import verification, `datasets 3.6.0` imported `pyarrow 26.0.1`, which raised `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`.
- **Resolution:** Pinned and installed `pyarrow==19.0.1` (`>=15.0.0,<20.0.0`), which is fully compatible with `numpy==1.26.4` and `datasets==3.6.0`. Re-running `pip check` and all import/tensor tests passed cleanly.
- **Note:** Future upgrades to NumPy 2.x should be evaluated carefully across the full stack before bumping `numpy` and `pyarrow`.
