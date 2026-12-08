#!/usr/bin/env python3
"""
train.py — Automated GPU YOLO11 Training for Railway Track Obstacle Detection.

Automatically downloads pretrained Ultralytics weights (e.g., yolo11s.pt or yolo11n.pt),
verifies CUDA GPU availability, trains with config.yaml hyperparameters, and clearly
surfaces best.pt, last.pt, training metrics, and plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def verify_device(requested_device) -> str | int:
    if str(requested_device).lower() == "cpu":
        print("[TRAIN] Running on CPU as explicitly requested in config.yaml.")
        return "cpu"

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available in PyTorch (`torch.cuda.is_available() == False`).\n"
            "Fix options:\n"
            "  1. Verify your NVIDIA driver with `nvidia-smi`.\n"
            "  2. Install the CUDA wheel of PyTorch, e.g.:\n"
            "     pip install --upgrade --force-reinstall torch torchvision "
            "--index-url https://download.pytorch.org/whl/cu124\n"
            "  3. Or set `training.device: cpu` in config.yaml for CPU-only debugging."
        )

    gpu_idx = int(requested_device) if isinstance(requested_device, int) or str(requested_device).isdigit() else 0
    gpu_name = torch.cuda.get_device_name(gpu_idx)
    vram_gb = torch.cuda.get_device_properties(gpu_idx).total_memory / (1024 ** 3)
    print(f"[TRAIN] CUDA GPU ready -> device={requested_device} | {gpu_name} ({vram_gb:.1f} GB VRAM)")
    return requested_device


def train_model(config_path: Path, data_yaml_override: Path | None = None) -> Path:
    project_root = config_path.resolve().parent
    cfg = load_config(config_path)
    proj_cfg = cfg["project"]
    tr_cfg = cfg["training"]
    aug_cfg = tr_cfg.get("augmentations") or {}

    data_yaml = (
        data_yaml_override.resolve()
        if data_yaml_override is not None
        else (project_root / cfg["dataset"]["processed_dir"] / "data.yaml").resolve()
    )
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Prepared data.yaml not found at {data_yaml}. Run `python prepare_data.py` first."
        )

    device = verify_device(tr_cfg.get("device", 0))
    model_name = tr_cfg.get("model", "yolo11s.pt")
    output_project = (project_root / proj_cfg.get("output_dir", "runs/phase1_baseline")).resolve()
    run_name = "train"

    print(f"[TRAIN] Loading pretrained weights (auto-downloads if missing): {model_name}")
    model = YOLO(model_name)

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": int(tr_cfg.get("epochs", 80)),
        "patience": int(tr_cfg.get("patience", 20)),
        "imgsz": int(tr_cfg.get("imgsz", 640)),
        "batch": int(tr_cfg.get("batch", 16)),
        "workers": int(tr_cfg.get("workers", 8)),
        "device": device,
        "project": str(output_project),
        "name": run_name,
        "exist_ok": bool(tr_cfg.get("exist_ok", True)),
        "seed": int(proj_cfg.get("seed", 42)),
        "optimizer": tr_cfg.get("optimizer", "auto"),
        "lr0": float(tr_cfg.get("lr0", 0.01)),
        "lrf": float(tr_cfg.get("lrf", 0.01)),
        "weight_decay": float(tr_cfg.get("weight_decay", 0.0005)),
        "amp": bool(tr_cfg.get("amp", True)),
        "cache": tr_cfg.get("cache", False),
        "plots": True,
        "save": True,
        # Augmentations
        "hsv_h": float(aug_cfg.get("hsv_h", 0.015)),
        "hsv_s": float(aug_cfg.get("hsv_s", 0.5)),
        "hsv_v": float(aug_cfg.get("hsv_v", 0.4)),
        "degrees": float(aug_cfg.get("degrees", 5.0)),
        "translate": float(aug_cfg.get("translate", 0.1)),
        "scale": float(aug_cfg.get("scale", 0.5)),
        "fliplr": float(aug_cfg.get("fliplr", 0.5)),
        "flipud": float(aug_cfg.get("flipud", 0.0)),
        "mosaic": float(aug_cfg.get("mosaic", 0.8)),
        "close_mosaic": int(aug_cfg.get("close_mosaic", 15)),
        "mixup": float(aug_cfg.get("mixup", 0.05)),
    }

    print(f"[TRAIN] Starting GPU training -> output dir: {output_project / run_name}")
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", output_project / run_name)).resolve()
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"

    if not best_pt.exists():
        raise RuntimeError(f"Training completed, but best.pt was not found at {best_pt}")

    summary = {
        "model_architecture": model_name,
        "data_yaml": str(data_yaml),
        "save_dir": str(save_dir),
        "best_weights": str(best_pt),
        "last_weights": str(last_pt),
        "metrics_csv": str(save_dir / "results.csv"),
        "plots": {
            "results_png": str(save_dir / "results.png"),
            "confusion_matrix": str(save_dir / "confusion_matrix.png"),
            "pr_curve": str(save_dir / "PR_curve.png"),
            "f1_curve": str(save_dir / "F1_curve.png"),
        },
    }
    summary_path = save_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n[TRAIN] Training finished successfully!")
    print(f"        best.pt : {best_pt}")
    print(f"        last.pt : {last_pt}")
    print(f"        plots   : {save_dir}")
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 railway obstacle baseline on GPU.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--data", type=Path, default=None, help="Optional override path to data.yaml")
    args = parser.parse_args()
    train_model(args.config, args.data)


if __name__ == "__main__":
    main()
