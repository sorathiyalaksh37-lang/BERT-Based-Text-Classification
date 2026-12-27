# Phase 6 – Step 6.3: MPS Memory Probe & Gradient Accumulation Audit Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Probe Configuration:** `experiments/configs/bert_mps_probe.yaml` (separate from untouched `experiments/configs/default.yaml`)  
**Status:** **PROBE COMPLETE — NO FULL TRAINING EXECUTED** (`10/10` micro-batches passed; `0` swap growth; `0` checkpoints saved; neither test dataset accessed)

---

## 1. Gradient Accumulation Audit (`src/models/bert/trainer.py`)

| Check | Status | Details |
| --- | --- | --- |
| Loss division for full accumulation groups | **PASS** | `raw_loss / group_len` divides by `gradient_accumulation_steps` (`2`) for full groups. |
| Incomplete final accumulation group | **FIXED** | Previously divided the trailing incomplete group by full `gradient_accumulation_steps` instead of actual group size. Updated to compute exact `group_len = min(group_start + accum - 1, num_batches) - group_start + 1`. |
| Gradient clipping timing | **PASS** | `clip_grad_norm_(model.parameters(), max_norm=1.0)` runs inside `if should_step:` after all micro-batch `.backward()` calls and strictly **before** `optimizer.step()`. |
| Scheduler step ordering | **PASS** | `scheduler.step()` runs strictly **after** `optimizer.step()` inside `if should_step:`. |
| Epoch boundary isolation | **PASS** | `optimizer.zero_grad()` executes at the start of `train_one_epoch()` and after every step (including the forced `step_idx == num_batches` end-of-epoch flush). Zero gradients carry across epochs. |
| Unscaled loss logging | **PASS** | `total_loss += float(raw_loss.detach().item()) * batch_size` tracks the true unscaled loss. |

## 2. Separate Probe Configuration (`experiments/configs/bert_mps_probe.yaml`)

- **Model:** `bert-base-uncased` (`float32`, `mps`)
- **Micro-batch size:** `8`
- **Gradient accumulation steps:** `2`
- **Effective batch size:** `16`
- **Max sequence length:** `256`
- **Learning rate:** `2.0e-5` (`weight_decay = 0.01`, `max_grad_norm = 1.0`, `warmup_ratio = 0.1`)
- **Scope:** `10` micro-batches only (`5` optimizer steps), **no validation**, **no checkpoint saving**.
- **Main config untouched:** `experiments/configs/default.yaml` was **not** modified.

## 3. Probe Results (Micro-Batch Timing & MPS Memory)

Baseline system swap before probe: `total = 13,312.00 MB`, `used = 12,456.44 MB`, `free = 855.56 MB`.

| Micro-Batch | Seq Len | Loss | Duration (s) | Opt Step | Grad Norm | MPS Allocated (MB) | MPS Driver (MB) | Swap Used (Δ MB) |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `1/10` | `256` | `0.6587` | `1.461` | `False` | `-` | `836.5` | `3,080.7` | `12,448.4` (`-8.0`) |
| `2/10` | `256` | `0.6875` | `0.641` | `True` | `2.718` | `1,254.7` | `3,080.7` | `12,448.4` (`-8.0`) |
| `3/10` | `256` | `0.6823` | `0.553` | `False` | `-` | `1,685.2` | `4,104.7` | `12,448.4` (`-8.0`) |
| `4/10` | `256` | `0.7297` | `0.630` | `True` | `2.417` | `1,254.7` | `4,104.7` | `12,448.4` (`-8.0`) |
| `5/10` | `256` | `0.6702` | `0.524` | `False` | `-` | `1,681.5` | `4,104.7` | `12,448.4` (`-8.0`) |
| `6/10` | `256` | `0.7327` | `0.634` | `True` | `3.251` | `1,254.7` | `4,104.7` | `12,448.4` (`-8.0`) |
| `7/10` | `256` | `0.6806` | `0.523` | `False` | `-` | `1,680.7` | `4,104.7` | `12,448.4` (`-8.0`) |
| `8/10` | `256` | `0.7406` | `0.635` | `True` | `5.910` | `1,254.7` | `4,104.7` | `12,448.4` (`-8.0`) |
| `9/10` | `256` | `0.6522` | `0.524` | `False` | `-` | `1,680.7` | `4,104.7` | `12,448.4` (`-8.0`) |
| `10/10` | `256` | `0.7444` | `0.633` | `True` | `3.101` | `1,254.7` | `4,104.7` | `12,448.4` (`-8.0`) |

## 4. Summary Observations

- **Completed:** `10/10` micro-batches, `5` optimizer steps, **`0` aborts**, **`0` errors**.
- **Memory stability:** Completely flat from micro-batch `3` onward — `mps_cur` oscillates cleanly between `1,254.7 MB` (post-step) and `1,680.7 MB` (mid-accumulation), `mps_drv` plateaus at **`4,104.7 MB`** (~4.0 GB), with **`0` MB swap growth** (`delta = -8.0 MB`).
- **Timing:** Average `0.676 s/micro-batch`; steady-state (excluding warmup `mb=1`): **`0.588 s/micro-batch`** (~`1.16 s` per effective batch of 16).
- **Projected full training duration (`19,823` samples, `2,478` micro-batches/epoch):**
  - `1` training epoch: **~`24.3 minutes`**
  - `3` training epochs (excluding validation): **~`72.9 minutes`** (approx. **`75–85 min`** including validation)

## 5. Recommendation

- **`micro_batch_size=8` + `gradient_accumulation_steps=2` (effective batch size `16`) is memory-safe and stable on Apple M4 MPS** (`~4.0 GB` driver memory plateau, zero leak, zero swap growth).
- Note that full 3-epoch `float32` training locally will take **~75–85 minutes** on MacBook Air M4; for fastest turnaround, you can either:
  1. Approve updating the run to `micro_batch_size=8, gradient_accumulation_steps=2` for an overnight/background local MPS run (closing background apps first to free existing swap), **or**
  2. Run the exact same 3-epoch `bert-base-uncased` fine-tuning on a **free Google Colab T4 GPU** (~10–15 minutes total) and import the history/artifacts back into the repo.

**Stopped after probe as instructed. No full training started.**
