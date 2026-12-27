# Phase 1 – Step 1.5: Reproducibility and Experiment Configuration Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All verification checks passed)

## 1. Files Created / Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Created | `src/__init__.py` | Marks `src` as a Python package |
| Created | `src/utils/__init__.py` | Exposes `SEED`, `set_seed`, `get_device`, `get_device_info` |
| Created | `src/utils/reproducibility.py` | Centralized RNG seeding, device detection, and hardware metadata |
| Created | `src/config/__init__.py` | Exposes centralized paths, defaults, and YAML loader/validator |
| Created | `src/config/settings.py` | `pathlib`-based project paths, default settings, config loader & validator |
| Created | `experiments/configs/default.yaml` | Initial experiment configuration (not final optimized hyperparameters) |
| Modified | `.gitignore` | Allowed `experiments/configs/*.yaml` to be tracked while ignoring temporary runs |
| Created | `reports/PHASE1_STEP1.5_REPRODUCIBILITY_REPORT.md` | This report |

## 2. Random Seed Configuration

- **Default Seed:** `SEED = 42`
- **Configured RNGs via `set_seed(seed=42, deterministic=False)`:**
  - `os.environ["PYTHONHASHSEED"]`
  - Python `random.seed(seed)`
  - NumPy `np.random.seed(seed)`
  - PyTorch CPU `torch.manual_seed(seed)`
  - PyTorch CUDA `torch.cuda.manual_seed(seed)` & `manual_seed_all(seed)` (when available)
  - PyTorch MPS `torch.mps.manual_seed(seed)` (when available)
- **Deterministic Algorithm Handling:** Optional `deterministic=True` enables `torch.use_deterministic_algorithms(True, warn_only=True)` (plus `cudnn.deterministic=True` / `cudnn.benchmark=False` on CUDA). Kept `False` by default so supported operations on Apple MPS or CUDA are not blocked.

## 3. Hardware / Device Detection

| Property | Value |
| --- | --- |
| Active Device (`get_device()`) | `mps` |
| CUDA Available | `False` |
| MPS Built / Available | `True` / `True` |
| PyTorch Version | `2.16.0` |
| Python Version | `3.11.15` |
| Platform / Machine | `macOS-26.5.2-arm64-arm-64bit` (`arm64`) |

## 4. Project Path Configuration

All paths in `src/config/settings.py` are derived dynamically using `pathlib.Path(__file__).resolve().parents[2]` — no machine-specific absolute paths are hardcoded.

All verified paths exist: `PROJECT_ROOT`, `IMDB_RAW_DIR`, `PROCESSED_DATA_DIR`, `NOTEBOOKS_DIR`, `MODELS_DIR`, `EXPERIMENTS_DIR`, `REPORTS_DIR`, and `DEFAULT_CONFIG_PATH`.

## 5. Default Experiment Configuration (`experiments/configs/default.yaml`)

> **Note:** These are **initial configurable baseline settings**, not final optimized hyperparameters.

| Section | Key | Value |
| --- | --- | --- |
| `project` | `name` / `task` | `bert-text-classification` / `binary_sentiment_classification` |
| `dataset` | `name` / `num_labels` / `validation_split` | `imdb` / `2` / `0.10` |
| `model` | `name` / `max_seq_length` | `bert-base-uncased` / `256` |
| `training` | `batch_size` / `learning_rate` / `epochs` | `16` / `2e-5` / `3` |
| `reproducibility` | `seed` / `deterministic` | `42` / `false` |

## 6. Verification Results

Executed from `bert-text-classification/` using `.venv/bin/python`:

| Check | Result |
| --- | --- |
| Module imports (`src.utils.reproducibility`, `src.config.settings`) | **PASS** |
| Random seed initialization (`set_seed(42)`) | **PASS** (`python`, `numpy`, `torch_cpu`, `mps` seeded; `cuda` skipped) |
| Python `random` reproducibility (2 runs) | **PASS** (`[0.639427..., 0.025011..., 0.275029...]`) |
| NumPy reproducibility (2 runs) | **PASS** (`[0.37454, 0.950714, 0.731994]`) |
| PyTorch CPU reproducibility (2 runs) | **PASS** (`[0.882269, 0.915004, 0.382864]`) |
| Device detection (`get_device()`) | **PASS** (`mps`) |
| Project & dataset path resolution | **PASS** (all 8 paths exist) |
| YAML config loading (`load_experiment_config()`) | **PASS** |
| Config validation (negative test: `learning_rate=-1e-5`) | **PASS** (`ValueError` raised as expected) |

## 7. Known Reproducibility Limitations

1. **Cross-hardware & cross-library variance:** Exact bitwise reproducibility is not guaranteed across different backends (`cpu` vs. `mps` vs. `cuda`), OS versions, PyTorch builds, or driver versions due to floating-point accumulation and parallel reduction differences.
2. **Apple MPS determinism:** MPS does not offer full deterministic-kernel parity with CUDA cuDNN; some GPU operations remain nondeterministic even when `deterministic=True`.
3. **`PYTHONHASHSEED` timing:** Setting `os.environ["PYTHONHASHSEED"]` inside a running process does not retroactively affect the current interpreter's hash seed; export `PYTHONHASHSEED=42` before starting Python when full hash determinism is required.
4. **`.gitignore` note:** Updated `.gitignore` to un-ignore `experiments/configs/*.yaml` so experiment configs are tracked in Git while run outputs stay ignored.
