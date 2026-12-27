# Phase 6 – Google Colab Bundle Preparation Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Target Environment:** Google Colab — Tesla T4 GPU (`14.56 GB`), PyTorch `2.14.1+cu130`, CUDA available  
**Status:** **READY FOR COLAB UPLOAD** (`29` files bundled; verified datasets; `0` test datasets included)

---

## 1. Bundle Artifacts

| Artifact | Path | Size / Value |
| --- | --- | --- |
| Portable Directory | `artifacts/colab/bert_colab_bundle/` | `29` files (incl. `MANIFEST.json`) |
| ZIP Archive | `artifacts/colab/bert_colab_bundle.zip` | **`17.94 MB`** (`18,813,795` bytes) |
| SHA256 Checksum File | `artifacts/colab/bert_colab_bundle.zip.sha256` | `67d1c6faeaf009132636013f501415868dd71b5ec894c40a6f3a5055b42b57f7` |
| File Manifest | `artifacts/colab/bert_colab_bundle/MANIFEST.json` | Full per-file SHA256 inventory & dataset verification |

## 2. Separate Colab Configuration (`experiments/configs/bert_colab.yaml`)

`default.yaml` and `bert_mps_probe.yaml` were **not** modified.

```yaml
colab:
  model_name: bert-base-uncased
  max_length: 256
  micro_batch_size: 8
  gradient_accumulation_steps: 2
  effective_batch_size: 16
  val_batch_size: 16
  num_epochs: 3
  learning_rate: 2.0e-5
  weight_decay: 0.01
  warmup_ratio: 0.1
  max_grad_norm: 1.0
  random_seed: 42
  precision: float32
  device: cuda
  num_labels: 2
  selection_metric: val_f1
  save_checkpoint: false
```

`experiments/bert/train_bert.py` was updated to accept `--config experiments/configs/bert_colab.yaml`, select `cuda` when requested & available, and report CUDA memory stats (`allocated`, `peak`, `reserved`).

## 3. Dataset Protection & Verification

| Split | File in Bundle | Rows | Positive (`1`) | Negative (`0`) | Exact Train↔Val Overlap |
| --- | --- | ---: | ---: | ---: | ---: |
| **Train** | `data/processed/phase4/train.parquet` | **`19,823`** | `9,954` | `9,869` | **`0`** |
| **Validation** | `data/processed/phase4/validation.parquet` | **`4,956`** | `2,489` | `2,467` | **`0`** |

- **Official test dataset included or accessed?** **No** (`False`).
- **Overlap-free test dataset included or accessed?** **No** (`False`).
- **Raw IMDb, `.venv`, checkpoints, notebooks, or secrets included?** **No** (enforced via explicit allowlist + forbidden-token assertion).

## 4. Bundled File Inventory (`29` Files)

- **Source (`src/`):** `src/__init__.py`, `src/config/{__init__,settings}.py`, `src/utils/{__init__,reproducibility}.py`, `src/preprocessing/{__init__,dataset_loader,text_cleaner,dataset_deduplicator,split_utils}.py`, `src/evaluation/{__init__,classification_metrics}.py`, `src/models/__init__.py`, `src/models/bert/{__init__,bert_config,tokenizer_analysis,tokenization,dataset,data_loader,model,trainer}.py`.
- **Training & Config:** `experiments/bert/train_bert.py`, `experiments/configs/{default,bert_colab}.yaml`.
- **Datasets:** `data/processed/phase4/{train,validation}.parquet`.
- **Colab Helpers:** `requirements_colab.txt` (minimal deps, does **not** overwrite Colab's CUDA PyTorch), `COLAB_SETUP.md`, `MANIFEST.json`.

## 5. Limitations & Notes

- `torch` is intentionally excluded from `requirements_colab.txt` so Colab keeps its preinstalled `PyTorch 2.14.1+cu130` CUDA build.
- `save_checkpoint` remains `false` (checkpoint saving is deferred to Step 6.5).
- No training was executed as part of bundle preparation.
- Note: The previous local MPS training run (`task-635`) is still running in the background (`E1/3 mb 250/2478`). Cancel it if you prefer to train exclusively on Colab.
