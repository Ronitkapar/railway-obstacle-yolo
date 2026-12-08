#!/usr/bin/env python3
"""
evaluate.py — Validation/Test Benchmarking & Phase 2 Drone Failure-Analysis Runner.

Mode 1 (Default — Phase 1 Evaluation):
  Evaluates best.pt on both `val` and `test` splits, computes per-class mAP@50,
  mAP@50-95, precision, recall, F1, plus false-positive rate on empty/ballast frames.
  Saves `evaluation_summary.json` and `evaluation_report.md`.

Mode 2 (Phase 2 — Drone Footage Failure Audit):
  Pass `--source <path/to/drone_video.mp4_or_frames_dir>` to run the Phase 1 baseline
  on newly recorded drone footage. Saves annotated video/images and a CSV log of
  per-frame detections, tiny-box counts, and low-confidence detections for diagnosing
  camera angle/altitude shift, pebble scale, ballast false positives, shadows, and blur.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_empty_frame_fp_rate(
    model: YOLO,
    images_dir: Path,
    labels_dir: Path,
    imgsz: int,
    conf: float,
    device: Any,
) -> Dict[str, Any]:
    """
    Measures how often the model fires false positives on verified empty/ballast frames.
    Crucial for railway tracks where gravel ballast mimics stones/pebbles.
    """
    if not images_dir.exists():
        return {"empty_frames_evaluated": 0, "frames_with_false_positives": 0, "false_positive_rate": None}

    empty_imgs: List[Path] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists() or lbl_path.read_text(encoding="utf-8", errors="ignore").strip() == "":
            empty_imgs.append(img_path)

    if not empty_imgs:
        return {"empty_frames_evaluated": 0, "frames_with_false_positives": 0, "false_positive_rate": None}

    fp_frames = 0
    total_fp_boxes = 0
    preds = model.predict(
        source=[str(p) for p in empty_imgs],
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
        stream=True,
    )
    for r in preds:
        n_boxes = len(r.boxes) if r.boxes is not None else 0
        if n_boxes > 0:
            fp_frames += 1
            total_fp_boxes += n_boxes

    return {
        "empty_frames_evaluated": len(empty_imgs),
        "frames_with_false_positives": fp_frames,
        "total_false_positive_boxes": total_fp_boxes,
        "false_positive_rate": round(fp_frames / len(empty_imgs), 4),
    }


def evaluate_split(
    model: YOLO,
    data_yaml: Path,
    split: str,
    out_dir: Path,
    cfg: dict,
) -> Dict[str, Any]:
    tr_cfg = cfg["training"]
    ev_cfg = cfg["evaluation"]
    imgsz = int(tr_cfg.get("imgsz", 640))
    device = tr_cfg.get("device", 0)
    conf = float(ev_cfg.get("conf_threshold", 0.25))
    iou = float(ev_cfg.get("iou_threshold", 0.50))

    print(f"[EVAL] Running Ultralytics validation on '{split}' split...")
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=int(ev_cfg.get("max_det", 100)),
        device=device,
        project=str(out_dir),
        name=f"eval_{split}",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)

    per_class = {}
    names = metrics.names or {}
    ap50_arr = getattr(metrics.box, "ap50", [])
    ap_arr = getattr(metrics.box, "ap", [])
    for idx, cls_idx in enumerate(getattr(metrics.box, "ap_class_index", [])):
        cname = names.get(int(cls_idx), str(cls_idx))
        per_class[cname] = {
            "mAP50": round(float(ap50_arr[idx]), 4) if idx < len(ap50_arr) else None,
            "mAP50_95": round(float(ap_arr[idx]), 4) if idx < len(ap_arr) else None,
        }

    # Check empty/ballast false positive rate
    with open(data_yaml, "r", encoding="utf-8") as f:
        dy = yaml.safe_load(f)
    base_path = Path(dy["path"])
    img_dir = base_path / dy[split]
    lbl_dir = base_path / "labels" / split
    ballast_fp = compute_empty_frame_fp_rate(model, img_dir, lbl_dir, imgsz, conf, device)

    return {
        "split": split,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "per_class": per_class,
        "empty_ballast_fp_audit": ballast_fp,
        "plots_dir": str(out_dir / f"eval_{split}"),
    }


def run_phase2_drone_audit(
    model: YOLO,
    source: str,
    out_dir: Path,
    cfg: dict,
) -> Path:
    """
    Runs the Phase 1 baseline on Phase 2 drone footage (video or folder of frames),
    saves annotated visual outputs, and logs per-frame detection stats to CSV so you
    can diagnose altitude/scale drop-off, ballast false positives, shadows, and blur.
    """
    tr_cfg = cfg["training"]
    ev_cfg = cfg["evaluation"]
    imgsz = int(tr_cfg.get("imgsz", 640))
    conf = float(ev_cfg.get("conf_threshold", 0.25))
    device = tr_cfg.get("device", 0)

    audit_dir = out_dir / "phase2_drone_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    csv_path = audit_dir / "drone_failure_audit.csv"

    print(f"[PHASE 2 AUDIT] Running baseline model on drone source: {source}")
    results_gen = model.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        device=device,
        project=str(out_dir),
        name="phase2_drone_audit",
        exist_ok=True,
        save=True,
        save_txt=True,
        save_conf=True,
        stream=True,
    )

    names = model.names or {}
    total_frames = 0
    frames_with_dets = 0
    tiny_box_count = 0
    low_conf_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_index",
            "source_path",
            "num_detections",
            "tiny_boxes_lt_1pct_area",
            "low_conf_boxes_lt_0_40",
            "classes_detected",
            "max_conf",
        ])

        for idx, res in enumerate(results_gen):
            total_frames += 1
            boxes = res.boxes
            n_det = len(boxes) if boxes is not None else 0
            if n_det > 0:
                frames_with_dets += 1

            frame_tiny = 0
            frame_low_conf = 0
            cls_labels: List[str] = []
            max_conf = 0.0

            if n_det > 0 and boxes is not None:
                xywhn = boxes.xywhn.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for (_, _, wn, hn), c, k in zip(xywhn, confs, clss):
                    if (wn * hn) < 0.01:
                        frame_tiny += 1
                        tiny_box_count += 1
                    if c < 0.40:
                        frame_low_conf += 1
                        low_conf_count += 1
                    cls_labels.append(f"{names.get(int(k), str(k))}:{c:.2f}")
                max_conf = float(confs.max())

            writer.writerow([
                idx,
                getattr(res, "path", ""),
                n_det,
                frame_tiny,
                frame_low_conf,
                "; ".join(cls_labels),
                round(max_conf, 4),
            ])

    summary = {
        "source": source,
        "total_frames": total_frames,
        "frames_with_detections": frames_with_dets,
        "detection_frame_ratio": round(frames_with_dets / total_frames, 4) if total_frames else 0.0,
        "tiny_boxes_lt_1pct_area": tiny_box_count,
        "low_conf_boxes_lt_0_40": low_conf_count,
        "csv_log": str(csv_path),
        "annotated_outputs_dir": str(audit_dir),
    }
    (audit_dir / "drone_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n[PHASE 2 AUDIT] Completed!")
    print(f"                Annotated media : {audit_dir}")
    print(f"                Audit CSV       : {csv_path}")
    print(f"                Frames scanned  : {total_frames} (detections in {frames_with_dets} frames)")
    return csv_path


def write_markdown_report(summary: dict, md_path: Path) -> None:
    lines = [
        "# Phase 1 Baseline Evaluation Report",
        "",
        f"- **Weights**: `{summary['weights']}`",
        f"- **Dataset YAML**: `{summary['data_yaml']}`",
        "",
        "## Split Metrics Summary",
        "",
        "| Split | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Empty-Frame FP Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sp in ("val", "test"):
        if sp not in summary["splits"]:
            continue
        s = summary["splits"][sp]
        fp = s["empty_ballast_fp_audit"]["false_positive_rate"]
        fp_str = f"{fp * 100:.1f}%" if fp is not None else "N/A (no empty frames)"
        lines.append(
            f"| `{sp}` | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | "
            f"{s['mAP50']:.4f} | {s['mAP50_95']:.4f} | {fp_str} |"
        )

    lines.extend(["", "## Per-Class mAP (Test Split)", ""])
    test_pc = summary["splits"].get("test", {}).get("per_class", {})
    if test_pc:
        lines.append("| Class | mAP@50 | mAP@50-95 |")
        lines.append("| :--- | ---: | ---: |")
        for cname, vals in test_pc.items():
            lines.append(f"| `{cname}` | {vals['mAP50']} | {vals['mAP50_95']} |")
    else:
        lines.append("_No per-class test metrics available._")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_model(
    config_path: Path,
    weights_override: Path | None = None,
    drone_source: str | None = None,
) -> Path:
    project_root = config_path.resolve().parent
    cfg = load_config(config_path)
    out_dir = (project_root / cfg["project"].get("output_dir", "runs/phase1_baseline")).resolve()
    data_yaml = (project_root / cfg["dataset"]["processed_dir"] / "data.yaml").resolve()

    weights = (
        weights_override.resolve()
        if weights_override is not None
        else (out_dir / "train" / "weights" / "best.pt").resolve()
    )
    if not weights.exists():
        raise FileNotFoundError(f"Trained weights not found at {weights}. Run `python train.py` first.")

    model = YOLO(str(weights))

    if drone_source:
        return run_phase2_drone_audit(model, drone_source, out_dir, cfg)

    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at {data_yaml}.")

    splits_out: Dict[str, Any] = {}
    for split in ("val", "test"):
        splits_out[split] = evaluate_split(model, data_yaml, split, out_dir, cfg)

    summary = {
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "splits": splits_out,
    }
    json_path = out_dir / "evaluation_summary.json"
    md_path = out_dir / "evaluation_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary, md_path)

    print("\n[EVAL] Evaluation complete!")
    print(f"       JSON summary : {json_path}")
    print(f"       MD report    : {md_path}")
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11 baseline or audit Phase 2 drone footage.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    parser.add_argument("--weights", type=Path, default=None, help="Path to best.pt (defaults to latest train run)")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Phase 2 mode: path to drone video (.mp4) or image folder for failure-analysis inference",
    )
    args = parser.parse_args()
    evaluate_model(args.config, args.weights, args.source)


if __name__ == "__main__":
    main()
