"""Actual 3-epoch BERT fine-tuning runner for IMDb sentiment classification.

Loads the approved revised MPS configuration from
``experiments/configs/bert_mps_probe.yaml``:
    - micro_batch_size = 8
    - gradient_accumulation_steps = 2 (effective_batch_size = 16)
    - val_batch_size = 16 (310 validation batches/epoch)
    - max_length = 256, lr = 2e-5, weight_decay = 0.01, epochs = 3, float32

Strict restrictions enforced:
    - Uses Phase 4 train (19,823) and validation (4,956) splits only.
    - NEVER accesses official or overlap-free test datasets.
    - Does NOT save model checkpoints (reserved for Step 6.5).
    - Monitors MPS memory and macOS swap usage with safety abort trigger.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import transformers
import yaml
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import (
    CONFIGS_DIR,
    DEFAULT_CONFIG_PATH,
    EXPERIMENTS_DIR,
    POSITIVE_LABEL,
    REPORTS_DIR,
)
from src.models.bert.bert_config import load_bert_experiment_config
from src.models.bert.checkpointing import save_best_checkpoint
from src.models.bert.data_loader import create_bert_dataloaders
from src.models.bert.dataset import move_batch_to_device
from src.models.bert.model import get_model_summary, load_bert_classifier
from src.models.bert.tokenizer_analysis import load_bert_tokenizer
from src.models.bert.trainer import (
    _extract_model_inputs,
    calculate_training_steps,
    create_optimizer_and_scheduler,
    evaluate_one_epoch,
    export_history,
)
from src.utils.reproducibility import set_seed

DEFAULT_PROBE_CONFIG_PATH: Path = CONFIGS_DIR / "bert_mps_probe.yaml"
DEFAULT_OUTPUT_DIR: Path = EXPERIMENTS_DIR / "bert" / "training"
DEFAULT_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase6" / "step6_3"
LOG_EVERY_N_BATCHES: int = 250


def _get_mps_memory_mb() -> dict[str, float] | None:
    """Safely report MPS allocated/driver memory in MB if available."""
    if not torch.backends.mps.is_available():
        return None
    info: dict[str, float] = {}
    if hasattr(torch.mps, "current_allocated_memory"):
        info["current_allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024 ** 2), 2)
    if hasattr(torch.mps, "driver_allocated_memory"):
        info["driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 2), 2)
    return info or None


def _get_swap_usage_mb() -> dict[str, float] | None:
    """Query macOS swap usage safely for runaway memory protection."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        m_used = re.search(r"used\s*=\s*([\d.]+)M", out)
        m_free = re.search(r"free\s*=\s*([\d.]+)M", out)
        m_total = re.search(r"total\s*=\s*([\d.]+)M", out)
        if m_used and m_free and m_total:
            return {
                "total_mb": float(m_total.group(1)),
                "used_mb": float(m_used.group(1)),
                "free_mb": float(m_free.group(1)),
            }
    except Exception:
        return None
    return None


def _get_device_memory_mb(device: torch.device) -> dict[str, float] | None:
    """Safely report MPS or CUDA memory usage in MB when available."""
    if device.type == "mps" and torch.backends.mps.is_available():
        return _get_mps_memory_mb()
    if device.type == "cuda" and torch.cuda.is_available():
        return {
            "current_allocated_mb": round(torch.cuda.memory_allocated(device) / (1024 ** 2), 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(device) / (1024 ** 2), 2),
        }
    return None


def _load_approved_run_config(
    probe_config_path: Path | str = DEFAULT_PROBE_CONFIG_PATH,
    default_config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Load an approved MPS probe or Colab YAML config merged with base BERT defaults."""
    base_cfg = load_bert_experiment_config(default_config_path)
    p_path = Path(probe_config_path)
    if not p_path.is_file():
        raise FileNotFoundError(f"Run config not found: {p_path}")
    raw_yaml = yaml.safe_load(p_path.read_text(encoding="utf-8"))
    if not isinstance(raw_yaml, dict):
        raise ValueError(f"Expected YAML mapping in {p_path}")

    if "probe" in raw_yaml:
        sec = raw_yaml["probe"]
    elif "colab" in raw_yaml:
        sec = raw_yaml["colab"]
    else:
        raise ValueError(f"Expected 'probe' or 'colab' section in {p_path}")

    return {
        "model_name": str(sec["model_name"]),
        "micro_batch_size": int(sec["micro_batch_size"]),
        "gradient_accumulation_steps": int(sec["gradient_accumulation_steps"]),
        "effective_batch_size": int(sec["effective_batch_size"]),
        "val_batch_size": int(sec.get("val_batch_size", base_cfg["batch_size"])),
        "max_length": int(sec["max_length"]),
        "num_labels": int(sec["num_labels"]),
        "learning_rate": float(sec["learning_rate"]),
        "weight_decay": float(sec["weight_decay"]),
        "max_grad_norm": float(sec["max_grad_norm"]),
        "warmup_ratio": float(sec["warmup_ratio"]),
        "num_epochs": int(sec.get("num_epochs", base_cfg["num_epochs"])),
        "random_seed": int(sec["random_seed"]),
        "precision": str(sec["precision"]),
        "device": sec.get("device"),
        "selection_metric": str(sec.get("selection_metric", base_cfg.get("selection_metric", "val_f1"))),
        "save_checkpoint": bool(sec.get("save_checkpoint", False)),
        "checkpoint_dir": sec.get("checkpoint_dir"),
        "output_dir": sec.get("output_dir"),
        "figures_dir": sec.get("figures_dir"),
        "source_probe_config": str(p_path),
    }


def generate_training_plots(history: list[dict[str, Any]], figures_dir: Path) -> list[str]:
    """Generate the four required Step 6.3 training analysis plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    df = pd.DataFrame(history)
    epochs = df["epoch"].tolist()
    saved: list[str] = []

    # 1. Training vs Validation Loss
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(epochs, df["train_loss"], marker="o", linewidth=2.2, color="#4C72B0", label="Training Loss")
    ax.plot(epochs, df["val_loss"], marker="s", linewidth=2.2, color="#C44E52", label="Validation Loss")
    ax.set_title("BERT Fine-Tuning: Training vs. Validation Loss", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_xticks(epochs)
    ax.legend(frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p1 = figures_dir / "01_train_vs_val_loss.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Validation Accuracy, Precision, Recall, F1 by Epoch
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(epochs, df["val_accuracy"], marker="o", linewidth=2.0, label="Accuracy")
    ax.plot(epochs, df["val_precision"], marker="s", linewidth=2.0, label="Precision")
    ax.plot(epochs, df["val_recall"], marker="^", linewidth=2.0, label="Recall")
    ax.plot(epochs, df["val_f1"], marker="D", linewidth=2.2, label="F1-score")
    ax.set_title("BERT Fine-Tuning: Validation Classification Metrics", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(epochs)
    ymin = max(0.0, float(df[["val_accuracy", "val_precision", "val_recall", "val_f1"]].min().min()) - 0.03)
    ax.set_ylim(ymin, 1.0)
    ax.legend(frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p2 = figures_dir / "02_val_metrics_by_epoch.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Validation ROC-AUC by Epoch
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(epochs, df["val_roc_auc"], marker="o", linewidth=2.2, color="#55A868", label="Validation ROC-AUC")
    for x, y in zip(epochs, df["val_roc_auc"]):
        ax.text(x, y + 0.001, f"{y:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_title("BERT Fine-Tuning: Validation ROC-AUC by Epoch", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_xticks(epochs)
    ymin_auc = max(0.0, float(df["val_roc_auc"].min()) - 0.015)
    ax.set_ylim(ymin_auc, 1.0)
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p3 = figures_dir / "03_val_roc_auc_by_epoch.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Learning Rate by Epoch (end-of-epoch LR)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(epochs, df["learning_rate"], marker="o", linewidth=2.2, color="#DD8452", label="End-of-Epoch LR")
    for x, y in zip(epochs, df["learning_rate"]):
        ax.text(x, y, f" {y:.2e}", ha="left", va="bottom", fontsize=9)
    ax.set_title("BERT Fine-Tuning: Learning Rate by Epoch", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Learning Rate", fontsize=11)
    ax.set_xticks(epochs)
    ax.legend(frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p4 = figures_dir / "04_learning_rate_by_epoch.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def _train_epoch_with_progress(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    max_grad_norm: float,
    grad_accum: int,
    epoch: int,
    num_epochs: int,
    swap_baseline_used_mb: float | None,
) -> dict[str, Any]:
    """Train one epoch with exact incomplete-group scaling, progress logs, and swap guard."""
    model.train()
    optimizer.zero_grad()

    total_loss = 0.0
    total_samples = 0
    optimizer_steps = 0
    grad_norms: list[float] = []
    num_batches = len(dataloader)
    t0 = time.perf_counter()

    for step_idx, raw_batch in enumerate(dataloader, start=1):
        batch = move_batch_to_device(_extract_model_inputs(raw_batch), device)
        bs = int(batch["input_ids"].size(0))

        group_start = ((step_idx - 1) // grad_accum) * grad_accum + 1
        group_end = min(group_start + grad_accum - 1, num_batches)
        group_len = group_end - group_start + 1

        with torch.set_grad_enabled(True):
            outputs = model(**batch)
            raw_loss = outputs.loss
            if not torch.isfinite(raw_loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch} mb {step_idx}: {raw_loss.item()}")
            (raw_loss / group_len).backward()

        total_loss += float(raw_loss.detach().item()) * bs
        total_samples += bs

        should_step = (step_idx % grad_accum == 0) or (step_idx == num_batches)
        if should_step:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm).item())
            grad_norms.append(norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            optimizer_steps += 1

        if (step_idx % LOG_EVERY_N_BATCHES == 0) or (step_idx == num_batches):
            elapsed = time.perf_counter() - t0
            running_loss = total_loss / total_samples
            lr_now = float(optimizer.param_groups[0]["lr"])
            dev_mem = _get_device_memory_mb(device)
            swap = _get_swap_usage_mb()
            if dev_mem and device.type == "mps":
                mem_str = f"mps_cur={dev_mem['current_allocated_mb']:.0f}MB mps_drv={dev_mem['driver_allocated_mb']:.0f}MB"
            elif dev_mem and device.type == "cuda":
                mem_str = f"cuda_alloc={dev_mem['current_allocated_mb']:.0f}MB peak={dev_mem['max_allocated_mb']:.0f}MB resv={dev_mem['reserved_mb']:.0f}MB"
            else:
                mem_str = f"{device.type}=n/a"
            swap_str = f"swap_used={swap['used_mb']:.0f}MB free={swap['free_mb']:.0f}MB" if swap else "swap=n/a"
            print(
                f"  [E{epoch}/{num_epochs}] mb {step_idx:>4}/{num_batches} "
                f"({step_idx/num_batches*100:5.1f}%) | opt={optimizer_steps:>4} | "
                f"loss={running_loss:.4f} | lr={lr_now:.2e} | elapsed={elapsed/60:.1f}m | "
                f"{mem_str} | {swap_str}",
                flush=True,
            )
            if swap and swap_baseline_used_mb is not None:
                if (swap["used_mb"] - swap_baseline_used_mb) > 2500.0 or swap["free_mb"] < 100.0:
                    raise RuntimeError(
                        f"SAFETY ABORT: Severe swap pressure detected at E{epoch} mb {step_idx} "
                        f"(used={swap['used_mb']:.1f}MB, baseline={swap_baseline_used_mb:.1f}MB, free={swap['free_mb']:.1f}MB)."
                    )

    duration_sec = time.perf_counter() - t0
    return {
        "train_loss": float(total_loss / total_samples),
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "train_duration_sec": round(float(duration_sec), 4),
        "optimizer_steps": int(optimizer_steps),
        "micro_batches": int(num_batches),
        "max_raw_grad_norm": float(max(grad_norms)) if grad_norms else 0.0,
        "samples_seen": int(total_samples),
    }


def run_bert_fine_tuning(
    probe_config_path: Path | str = DEFAULT_PROBE_CONFIG_PATH,
    default_config_path: Path | str = DEFAULT_CONFIG_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """Execute the approved 3-epoch BERT fine-tuning experiment on Apple M4 MPS."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(figures_dir)

    start_ts = datetime.now(timezone.utc).isoformat()
    wall_t0 = time.perf_counter()

    run_cfg = _load_approved_run_config(probe_config_path, default_config_path)
    if run_cfg.get("output_dir") and Path(output_dir) == DEFAULT_OUTPUT_DIR:
        out_dir = Path(run_cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
    if run_cfg.get("figures_dir") and Path(figures_dir) == DEFAULT_FIGURES_DIR:
        fig_dir = Path(run_cfg["figures_dir"])
    save_ckpt = bool(run_cfg.get("save_checkpoint", False))
    ckpt_dir = Path(run_cfg["checkpoint_dir"]) if run_cfg.get("checkpoint_dir") else None
    if save_ckpt and ckpt_dir is None:
        raise ValueError("checkpoint_dir must be specified when save_checkpoint=True")
    seed = run_cfg["random_seed"]
    set_seed(seed)

    swap_baseline = _get_swap_usage_mb()
    swap_baseline_used = swap_baseline["used_mb"] if swap_baseline else None

    print("=== STEP 6.3: APPROVED BERT FINE-TUNING (MPS, bs=8, accum=2, eff=16) ===", flush=True)
    print(f"Loaded config from: {run_cfg['source_probe_config']}", flush=True)
    print(f"Run config: {json.dumps(run_cfg, indent=2)}", flush=True)
    if swap_baseline:
        print(f"Baseline swap: {swap_baseline}", flush=True)

    # 1. Load model (prefers CUDA when requested & available)
    req_dev = run_cfg.get("device")
    if req_dev == "cuda" and torch.cuda.is_available():
        chosen_dev: str | None = "cuda"
    else:
        chosen_dev = None
    model, device = load_bert_classifier(
        config_path=default_config_path,
        model_name=run_cfg["model_name"],
        num_labels=run_cfg["num_labels"],
        random_seed=seed,
        device=chosen_dev,
    )
    model_summary = get_model_summary(model)
    print(
        f"Model loaded: {model_summary['model_class']} | device={device} | "
        f"dtype={model_summary['dtype']} | params={model_summary['parameters']['total']:,}",
        flush=True,
    )

    # 2. Build DataLoaders (train micro_batch_size=8 -> 2,478 batches; val batch_size=16 -> 310 batches)
    tokenizer = load_bert_tokenizer(model_name=run_cfg["model_name"])
    train_loader, val_loader_bs8, dl_meta = create_bert_dataloaders(
        config_path=default_config_path,
        tokenizer=tokenizer,
        batch_size=run_cfg["micro_batch_size"],
        max_length=run_cfg["max_length"],
        random_seed=seed,
    )
    val_loader = DataLoader(
        val_loader_bs8.dataset,
        batch_size=run_cfg["val_batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=val_loader_bs8.collate_fn,
    )
    dl_meta["val_batch_size"] = run_cfg["val_batch_size"]
    dl_meta["val_batches"] = len(val_loader)
    print(
        f"DataLoaders ready: train={dl_meta['train_size']:,} ({dl_meta['train_batches']} micro-batches, bs={run_cfg['micro_batch_size']}) | "
        f"val={dl_meta['val_size']:,} ({dl_meta['val_batches']} batches, bs={run_cfg['val_batch_size']})",
        flush=True,
    )
    assert dl_meta["train_batches"] == 2478, f"Expected 2478 train micro-batches, got {dl_meta['train_batches']}"
    assert dl_meta["val_batches"] == 310, f"Expected 310 val batches, got {dl_meta['val_batches']}"

    # 3. Recalculate total optimizer steps & warmup steps
    total_steps, warmup_steps = calculate_training_steps(
        num_batches_per_epoch=dl_meta["train_batches"],
        num_epochs=run_cfg["num_epochs"],
        gradient_accumulation_steps=run_cfg["gradient_accumulation_steps"],
        warmup_ratio=run_cfg["warmup_ratio"],
    )
    optimizer, scheduler, opt_info = create_optimizer_and_scheduler(
        model=model,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        learning_rate=run_cfg["learning_rate"],
        weight_decay=run_cfg["weight_decay"],
    )
    print(f"Optimizer/Scheduler recalculated: {opt_info}", flush=True)
    assert total_steps == 3717 and warmup_steps == 371

    # Save configuration snapshot
    snapshot_path = out_dir / "training_config_snapshot.yaml"
    snapshot_path.write_text(yaml.safe_dump({"approved_run": run_cfg}, sort_keys=False), encoding="utf-8")

    # 4. Run 3 epochs (optionally saving best checkpoint on val_f1 improvement)
    history: list[dict[str, Any]] = []
    mem_snapshots: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch: int | None = None
    best_ckpt_meta_path: str | None = None
    sel_metric = run_cfg["selection_metric"]

    for epoch in range(1, run_cfg["num_epochs"] + 1):
        print(f"\n================ EPOCH {epoch}/{run_cfg['num_epochs']} START ================", flush=True)
        train_res = _train_epoch_with_progress(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            max_grad_norm=run_cfg["max_grad_norm"],
            grad_accum=run_cfg["gradient_accumulation_steps"],
            epoch=epoch,
            num_epochs=run_cfg["num_epochs"],
            swap_baseline_used_mb=swap_baseline_used,
        )
        mem_after_train = _get_mps_memory_mb()
        swap_after_train = _get_swap_usage_mb()

        val_res = evaluate_one_epoch(
            model=model,
            dataloader=val_loader,
            device=device,
            pos_label=POSITIVE_LABEL,
        )
        mem_after_val = _get_mps_memory_mb()
        swap_after_val = _get_swap_usage_mb()

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(float(train_res["train_loss"]), 6),
            "val_loss": round(float(val_res["val_loss"]), 6),
            "val_accuracy": round(float(val_res["val_accuracy"]), 6),
            "val_precision": round(float(val_res["val_precision"]), 6),
            "val_recall": round(float(val_res["val_recall"]), 6),
            "val_f1": round(float(val_res["val_f1"]), 6),
            "val_roc_auc": round(float(val_res["val_roc_auc"]), 6),
            "learning_rate": float(train_res["learning_rate"]),
            "train_duration_sec": train_res["train_duration_sec"],
            "val_duration_sec": val_res["val_duration_sec"],
            "train_micro_batches": train_res["micro_batches"],
            "optimizer_steps": train_res["optimizer_steps"],
            "val_batches": dl_meta["val_batches"],
            "max_raw_grad_norm": round(float(train_res["max_raw_grad_norm"]), 4),
        }
        history.append(record)
        mem_snapshots.append(
            {
                "epoch": epoch,
                "after_train_mps_mb": mem_after_train,
                "after_train_swap_mb": swap_after_train,
                "after_val_mps_mb": mem_after_val,
                "after_val_swap_mb": swap_after_val,
            }
        )

        for k, v in record.items():
            if isinstance(v, (int, float)) and not np.isfinite(v):
                raise ValueError(f"Non-finite metric {k}={v} at epoch {epoch}")

        metric_val = float(record[sel_metric])
        if metric_val > best_score:
            best_score = metric_val
            best_epoch = epoch
            if save_ckpt and ckpt_dir is not None:
                meta_p = save_best_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    checkpoint_dir=ckpt_dir,
                    epoch=epoch,
                    metric_name=sel_metric,
                    metric_value=best_score,
                    extra_metadata={"epoch_metrics": record},
                )
                best_ckpt_meta_path = str(meta_p)
                print(
                    f"  >> NEW BEST {sel_metric}={best_score:.6f} at Epoch {epoch} "
                    f"— saved checkpoint to {ckpt_dir}",
                    flush=True,
                )

        print(
            f"EPOCH {epoch}/{run_cfg['num_epochs']} SUMMARY | "
            f"train_loss={record['train_loss']:.4f} | val_loss={record['val_loss']:.4f} | "
            f"acc={record['val_accuracy']:.4f} | prec={record['val_precision']:.4f} | "
            f"rec={record['val_recall']:.4f} | f1={record['val_f1']:.4f} | "
            f"auc={record['val_roc_auc']:.4f} | lr={record['learning_rate']:.2e} | "
            f"train={record['train_duration_sec']/60:.2f}m | val={record['val_duration_sec']:.1f}s",
            flush=True,
        )

    total_wall_sec = time.perf_counter() - wall_t0
    end_ts = datetime.now(timezone.utc).isoformat()

    csv_path = export_history(history, out_dir / "training_history.csv")
    json_path = export_history(history, out_dir / "training_history.json")
    saved_figs = generate_training_plots(history, fig_dir)

    metadata = {
        "experiment": f"phase6_step6_5_bert_fine_tuning_{device.type}" if save_ckpt else f"phase6_step6_3_bert_fine_tuning_{device.type}",
        "model_name": run_cfg["model_name"],
        "precision": run_cfg["precision"],
        "device": str(device),
        "random_seed": seed,
        "approved_run_config": run_cfg,
        "optimizer_info": opt_info,
        "dataloader_metadata": dl_meta,
        "best_epoch": best_epoch,
        "best_selection_metric": sel_metric,
        "best_val_f1": best_score,
        "total_duration_sec": round(float(total_wall_sec), 2),
        "started_at_utc": start_ts,
        "finished_at_utc": end_ts,
        "memory_observations": mem_snapshots,
        "checkpoint_saved": bool(best_ckpt_meta_path is not None),
        "checkpoint_dir": str(ckpt_dir) if best_ckpt_meta_path is not None else None,
        "checkpoint_metadata_path": best_ckpt_meta_path,
        "test_datasets_accessed": False,
        "artifacts": {
            "history_csv": str(csv_path),
            "history_json": str(json_path),
            "config_snapshot_yaml": str(snapshot_path),
            "figures": saved_figs,
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    meta_path = out_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== TRAINING COMPLETE ===", flush=True)
    print(f"Best epoch ({sel_metric}): Epoch {best_epoch} ({best_score:.6f})", flush=True)
    print(f"Checkpoint saved: {bool(best_ckpt_meta_path is not None)} ({ckpt_dir})", flush=True)
    print(f"Total duration: {total_wall_sec:.2f} s ({total_wall_sec/60.0:.2f} min)", flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 3-epoch BERT fine-tuning on IMDb.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_PROBE_CONFIG_PATH),
        help="Path to run config YAML (e.g., experiments/configs/bert_colab.yaml).",
    )
    args = parser.parse_args()
    run_bert_fine_tuning(probe_config_path=args.config)
