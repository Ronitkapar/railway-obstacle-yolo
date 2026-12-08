#!/usr/bin/env python3
"""
export_edge.py — Export Trained YOLO11 Weights to Jetson-Ready ONNX.

Exports best.pt to a simplified, static-shape ONNX graph (opset 17) ready for
offline TensorRT engine compilation (`trtexec`) on an NVIDIA Jetson Orin Nano/NX.
Also writes a helper shell script (`jetson_build_engine.sh`) alongside the ONNX file.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def export_model(config_path: Path, weights_override: Path | None = None) -> Path:
    project_root = config_path.resolve().parent
    cfg = load_config(config_path)
    out_dir = (project_root / cfg["project"].get("output_dir", "runs/phase1_baseline")).resolve()
    tr_cfg = cfg["training"]
    ex_cfg = cfg["export"]

    weights = (
        weights_override.resolve()
        if weights_override is not None
        else (out_dir / "train" / "weights" / "best.pt").resolve()
    )
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights}. Run `python train.py` first.")

    imgsz = int(tr_cfg.get("imgsz", 640))
    fmt = ex_cfg.get("format", "onnx")
    opset = int(ex_cfg.get("opset", 17))
    simplify = bool(ex_cfg.get("simplify", True))
    dynamic = bool(ex_cfg.get("dynamic", False))
    half = bool(ex_cfg.get("half", False))

    print(f"[EXPORT] Exporting {weights} -> format={fmt}, imgsz={imgsz}, opset={opset}, simplify={simplify}...")
    model = YOLO(str(weights))
    exported_path_str = model.export(
        format=fmt,
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        half=half,
    )
    exported_path = Path(exported_path_str).resolve()

    edge_dir = out_dir / "edge_export"
    edge_dir.mkdir(parents=True, exist_ok=True)
    final_onnx = edge_dir / f"railway_obstacle_phase1_{imgsz}.onnx"
    shutil.copy2(exported_path, final_onnx)

    # Also copy best.pt and data.yaml into edge_export for self-contained Jetson transfer
    shutil.copy2(weights, edge_dir / "best.pt")
    data_yaml = project_root / cfg["dataset"]["processed_dir"] / "data.yaml"
    if data_yaml.exists():
        shutil.copy2(data_yaml, edge_dir / "data.yaml")

    jetson_script = edge_dir / "jetson_build_engine.sh"
    jetson_script.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail

# Run this script ON your NVIDIA Jetson Orin Nano / NX (JetPack 6.x)
# TensorRT engines are hardware-specific and must be compiled on the target Jetson.

ONNX_MODEL="{final_onnx.name}"
ENGINE_FP16="railway_obstacle_phase1_{imgsz}_fp16.engine"

echo "[JETSON] Pinning maximum clocks (optional; requires sudo)..."
# sudo nvpmodel -m 0 && sudo jetson_clocks

echo "[JETSON] Building FP16 TensorRT engine from $ONNX_MODEL..."
/usr/src/tensorrt/bin/trtexec \\
  --onnx="$ONNX_MODEL" \\
  --saveEngine="$ENGINE_FP16" \\
  --fp16 \\
  --workspace=2048

echo "[JETSON] Done! Engine saved to: $ENGINE_FP16"
echo "[JETSON] To build an INT8 engine with dataset calibration using Ultralytics on Jetson:"
echo "  yolo export model=best.pt format=engine int8=True data=data.yaml imgsz={imgsz} device=0"
""",
        encoding="utf-8",
    )

    print("\n[EXPORT] Edge export complete!")
    print(f"         ONNX model    : {final_onnx}")
    print(f"         Jetson script : {jetson_script}")
    return final_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained YOLO11 weights to Jetson-ready ONNX.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--weights", type=Path, default=None, help="Optional override path to best.pt")
    args = parser.parse_args()
    export_model(args.config, args.weights)


if __name__ == "__main__":
    main()
