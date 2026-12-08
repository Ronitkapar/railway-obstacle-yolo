#!/usr/bin/env python3
"""
run_pipeline.py — Single-Command End-to-End GPU Pipeline Orchestrator.

Runs all Phase 1 stages in sequence with preflight dependency and GPU checks:
  1. Preflight check (Python packages, CUDA GPU, config.yaml)
  2. Dataset acquisition, validation, normalization & leakage-free split (`prepare_data.py`)
  3. GPU YOLO11 training (`train.py`)
  4. Validation/test benchmarking & ballast false-positive audit (`evaluate.py`)
  5. Jetson-ready ONNX export (`export_edge.py`)
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import yaml


REQUIRED_PACKAGES = [
    ("yaml", "PyYAML"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("requests", "requests"),
    ("tqdm", "tqdm"),
    ("dotenv", "python-dotenv"),
    ("torch", "torch"),
    ("ultralytics", "ultralytics"),
]


def preflight_check(config_path: Path, require_gpu: bool = True) -> dict:
    print("[PREFLIGHT] Checking configuration, dependencies, and GPU...")
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    missing = []
    for module_name, pip_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(pip_name)

    if missing:
        raise RuntimeError(
            "Missing required Python packages: "
            + ", ".join(missing)
            + "\nInstall them with: pip install -r requirements.txt"
        )

    import torch
    import ultralytics

    print(f"[PREFLIGHT] Python      : {sys.version.split()[0]}")
    print(f"[PREFLIGHT] PyTorch     : {torch.__version__} (CUDA build: {torch.version.cuda})")
    print(f"[PREFLIGHT] Ultralytics : {ultralytics.__version__}")

    requested_device = cfg.get("training", {}).get("device", 0)
    if str(requested_device).lower() != "cpu":
        if torch.cuda.is_available():
            idx = int(requested_device) if str(requested_device).isdigit() else 0
            props = torch.cuda.get_device_properties(idx)
            print(
                f"[PREFLIGHT] GPU Ready   : {props.name} "
                f"({props.total_memory / (1024 ** 3):.1f} GB VRAM, device={requested_device})"
            )
        elif require_gpu:
            raise RuntimeError(
                "No CUDA GPU detected by PyTorch, but `training.device` is set to GPU.\n"
                "Verify `nvidia-smi` and install a CUDA-enabled PyTorch wheel, or set "
                "`training.device: cpu` in config.yaml for CPU-only testing."
            )
        else:
            print("[PREFLIGHT] WARN: CUDA GPU not detected (continuing because --dry-run or --skip-train).")
    else:
        print("[PREFLIGHT] Device      : CPU (as configured in config.yaml)")

    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete Phase 1 YOLO11 railway obstacle pipeline.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--skip-prepare", action="store_true", help="Skip dataset download & preprocessing")
    parser.add_argument("--skip-train", action="store_true", help="Skip GPU training (reuse existing best.pt)")
    parser.add_argument("--skip-eval", action="store_true", help="Skip val/test evaluation")
    parser.add_argument("--skip-export", action="store_true", help="Skip ONNX edge export")
    parser.add_argument("--dry-run", action="store_true", help="Run preflight checks only and exit")
    args = parser.parse_args()

    cfg = preflight_check(args.config, require_gpu=not (args.dry_run or args.skip_train))

    if args.dry_run:
        print("\n[PREFLIGHT] Dry run passed! Everything is configured and ready.")
        return

    data_yaml = None
    best_pt = None

    if not args.skip_prepare:
        print("\n" + "=" * 72)
        print(" STEP 1/4: DATASET ACQUISITION, VALIDATION & LEAKAGE-FREE SPLIT")
        print("=" * 72)
        from prepare_data import prepare_dataset
        data_yaml = prepare_dataset(args.config)

    if not args.skip_train:
        print("\n" + "=" * 72)
        print(" STEP 2/4: GPU YOLO11 TRAINING")
        print("=" * 72)
        from train import train_model
        best_pt = train_model(args.config, data_yaml_override=data_yaml)

    if not args.skip_eval:
        print("\n" + "=" * 72)
        print(" STEP 3/4: VALIDATION, TEST & BALLAST FALSE-POSITIVE EVALUATION")
        print("=" * 72)
        from evaluate import evaluate_model
        evaluate_model(args.config, weights_override=best_pt)

    if not args.skip_export and cfg.get("export", {}).get("enabled", True):
        print("\n" + "=" * 72)
        print(" STEP 4/4: JETSON-READY ONNX EDGE EXPORT")
        print("=" * 72)
        from export_edge import export_model
        export_model(args.config, weights_override=best_pt)

    out_dir = (args.config.resolve().parent / cfg["project"]["output_dir"]).resolve()
    print("\n" + "=" * 72)
    print(" PIPELINE COMPLETE — KEY ARTIFACTS")
    print("=" * 72)
    print(f"  Best PyTorch weights : {out_dir / 'train' / 'weights' / 'best.pt'}")
    print(f"  Last PyTorch weights : {out_dir / 'train' / 'weights' / 'last.pt'}")
    print(f"  Training plots       : {out_dir / 'train'}")
    print(f"  Evaluation report    : {out_dir / 'evaluation_report.md'}")
    print(f"  Evaluation JSON      : {out_dir / 'evaluation_summary.json'}")
    print(f"  Edge ONNX + script   : {out_dir / 'edge_export'}")


if __name__ == "__main__":
    main()
