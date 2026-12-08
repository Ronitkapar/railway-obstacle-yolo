#!/usr/bin/env python3
"""
prepare_data.py — Automated Dataset Acquisition, Validation & Leakage-Free Splitting.

Supports:
  1. Roboflow Universe download (via ROBOFLOW_API_KEY in .env or environment)
  2. Direct ZIP URL download (via config.yaml or DATASET_URL in .env)
  3. Local YOLO dataset fallback (data/raw_local)
  4. Optional clean empty-track / ballast hard negatives (data/hard_negatives)

Safeguards:
  - Verifies every image is readable (drops corrupt/0-byte files)
  - Validates and clamps YOLO bounding boxes (drops NaN / degenerate / tiny corrupt boxes)
  - Normalizes class names (merges case duplicates like 'Rock' and 'rock', applies remaps)
  - Preserves empty label files cleanly (writes 0-byte .txt for background/ballast frames)
  - Prevents train/val/test leakage via:
      * Exact SHA-256 deduplication
      * Perceptual 64-bit dHash near-duplicate grouping
      * Roboflow augmentation stem grouping (strips '.rf.<hash>' suffixes)
  - Optional light offline augmentations strictly on the train split (never val/test)
  - Generates processed data.yaml and dataset_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import yaml
from dotenv import load_dotenv
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ROBOFLOW_SUFFIX_RE = re.compile(r"(_jpg|_jpeg|_png)?\.rf\.[0-9a-fA-F]+$", re.IGNORECASE)


@dataclass
class SampleRecord:
    image_path: Path
    label_path: Optional[Path]
    boxes: List[Tuple[int, float, float, float, float]] = field(default_factory=list)
    sha256: str = ""
    dhash: int = 0
    group_key: str = ""
    is_hard_negative: bool = False


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def extract_base_stem(stem: str, strip_roboflow: bool = True) -> str:
    if strip_roboflow:
        stem = ROBOFLOW_SUFFIX_RE.sub("", stem)
    return stem.lower().strip()


def download_from_roboflow(rf_cfg: dict, raw_dir: Path) -> Path:
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not set. Copy .env.example to .env and add your free "
            "Roboflow API key (https://app.roboflow.com/settings/api), or switch "
            "dataset.source in config.yaml to 'url' or 'local'."
        )
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise RuntimeError("Missing 'roboflow' package. Run: pip install -r requirements.txt") from exc

    workspace = rf_cfg["workspace"]
    project_slug = rf_cfg["project"]
    version_num = int(rf_cfg["version"])
    fmt = rf_cfg.get("format", "yolov11")

    target_dir = raw_dir / f"{project_slug}_v{version_num}"
    if target_dir.exists() and any(target_dir.rglob("*.yaml")):
        print(f"[DATA] Reusing cached Roboflow download at: {target_dir}")
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DATA] Downloading Roboflow dataset: {workspace}/{project_slug} (v{version_num}, format={fmt})...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_slug)
    version = project.version(version_num)
    dataset = version.download(fmt, location=str(target_dir), overwrite=True)
    return Path(dataset.location)


def download_from_url(url: str, raw_dir: Path) -> Path:
    target_dir = raw_dir / "url_dataset"
    zip_path = raw_dir / "dataset_download.zip"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if target_dir.exists() and any(target_dir.rglob("*")):
        print(f"[DATA] Reusing cached URL dataset at: {target_dir}")
        return target_dir

    print(f"[DATA] Downloading dataset archive from URL: {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Downloading") as pbar:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    print(f"[DATA] Extracting archive to: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink(missing_ok=True)
    return target_dir


def resolve_dataset_source(cfg: dict, project_root: Path) -> Path:
    ds_cfg = cfg["dataset"]
    mode = ds_cfg.get("source", "auto").lower().strip()
    raw_dir = (project_root / ds_cfg.get("raw_dir", "data/raw")).resolve()
    local_dir = (project_root / ds_cfg.get("local_dir", "data/raw_local")).resolve()
    env_url = os.getenv("DATASET_URL", "").strip()
    cfg_url = (ds_cfg.get("url") or "").strip()
    url = env_url or cfg_url
    has_rf_key = bool(os.getenv("ROBOFLOW_API_KEY", "").strip())

    if mode == "roboflow":
        return download_from_roboflow(ds_cfg["roboflow"], raw_dir)
    if mode == "url":
        if not url:
            raise RuntimeError("dataset.source is 'url', but neither config.yaml dataset.url nor DATASET_URL is set.")
        return download_from_url(url, raw_dir)
    if mode == "local":
        if not local_dir.exists():
            raise RuntimeError(f"Local dataset folder not found: {local_dir}")
        print(f"[DATA] Using local dataset directory: {local_dir}")
        return local_dir

    # Auto mode: Roboflow -> URL -> Local
    if has_rf_key:
        return download_from_roboflow(ds_cfg["roboflow"], raw_dir)
    if url:
        return download_from_url(url, raw_dir)
    if local_dir.exists() and any(local_dir.rglob("*")):
        print(f"[DATA] ROBOFLOW_API_KEY/DATASET_URL not set; falling back to local dataset: {local_dir}")
        return local_dir

    raise RuntimeError(
        "No dataset source available.\n"
        "Choose ONE of the following:\n"
        "  1. Copy .env.example -> .env and set ROBOFLOW_API_KEY (recommended for Phase 1).\n"
        "  2. Set DATASET_URL in .env (or dataset.url in config.yaml) to a direct YOLO .zip link.\n"
        f"  3. Place a local YOLO dataset (images + labels + data.yaml) into: {local_dir}"
    )


def discover_source_class_names(source_dir: Path) -> Dict[int, str]:
    yaml_candidates = sorted(source_dir.rglob("*.yaml")) + sorted(source_dir.rglob("*.yml"))
    for ypath in yaml_candidates:
        try:
            with open(ypath, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            names = data.get("names")
            if isinstance(names, list) and names:
                return {i: str(name) for i, name in enumerate(names)}
            if isinstance(names, dict) and names:
                return {int(k): str(v) for k, v in names.items()}
        except Exception:
            continue

    classes_txt = list(source_dir.rglob("classes.txt"))
    if classes_txt:
        lines = [ln.strip() for ln in classes_txt[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
        return {i: name for i, name in enumerate(lines)}

    return {}


def build_class_mapping(
    raw_names: Dict[int, str],
    pre_cfg: dict,
) -> Tuple[Dict[int, Optional[int]], Dict[int, str]]:
    """
    Maps raw class IDs -> clean normalized class IDs (or None if ignored).
    """
    lowercase = bool(pre_cfg.get("lowercase_and_strip_classes", True))
    remap_cfg = {
        k.lower().strip(): v.strip()
        for k, v in (pre_cfg.get("class_remap") or {}).items()
    }
    collapse = bool(pre_cfg.get("collapse_to_single_class", False))
    single_name = str(pre_cfg.get("single_class_name", "obstacle")).strip()

    if not raw_names:
        # Fallback if dataset had no data.yaml/classes.txt
        return {}, {0: single_name}

    id_to_target_name: Dict[int, Optional[str]] = {}
    for cid, name in sorted(raw_names.items()):
        norm = name.lower().strip() if lowercase else name.strip()
        if norm in remap_cfg:
            mapped = remap_cfg[norm]
            if mapped == "__ignore__":
                id_to_target_name[cid] = None
                continue
            norm = mapped
        if collapse:
            norm = single_name
        id_to_target_name[cid] = norm

    unique_names = sorted({n for n in id_to_target_name.values() if n is not None})
    name_to_new_id = {name: idx for idx, name in enumerate(unique_names)}
    old_to_new_id = {
        old_id: (name_to_new_id[tname] if tname is not None else None)
        for old_id, tname in id_to_target_name.items()
    }
    new_names = {idx: name for name, idx in name_to_new_id.items()}
    return old_to_new_id, new_names


def find_label_for_image(image_path: Path, source_root: Path) -> Optional[Path]:
    # Standard YOLO layout: .../images/<split>/foo.jpg -> .../labels/<split>/foo.txt
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            candidate = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
            if candidate.exists():
                return candidate
    # Same-directory layout: foo.jpg alongside foo.txt
    sibling = image_path.with_suffix(".txt")
    if sibling.exists():
        return sibling
    # Root labels/ fallback
    root_candidate = source_root / "labels" / f"{image_path.stem}.txt"
    if root_candidate.exists():
        return root_candidate
    return None


def parse_and_clean_labels(
    label_path: Optional[Path],
    old_to_new_id: Dict[int, Optional[int]],
    min_box_area: float,
    stats: Counter,
) -> List[Tuple[int, float, float, float, float]]:
    if label_path is None or not label_path.exists():
        return []

    raw_text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw_text:
        return []

    cleaned: List[Tuple[int, float, float, float, float]] = []
    for line in raw_text.splitlines():
        tokens = line.strip().split()
        if len(tokens) < 5:
            stats["malformed_label_lines_dropped"] += 1
            continue
        try:
            old_cls = int(float(tokens[0]))
            # Support standard 5-token detection OR polygon labels (convert polygon -> bbox)
            if len(tokens) == 5:
                xc, yc, w, h = map(float, tokens[1:5])
            else:
                coords = list(map(float, tokens[1:]))
                xs = coords[0::2]
                ys = coords[1::2]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                xc, yc, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
        except ValueError:
            stats["malformed_label_lines_dropped"] += 1
            continue

        if any(np.isnan(v) or np.isinf(v) for v in (xc, yc, w, h)):
            stats["invalid_boxes_dropped"] += 1
            continue

        # Clamp box coordinates cleanly into [0, 1]
        x1 = max(0.0, min(1.0, xc - w / 2.0))
        y1 = max(0.0, min(1.0, yc - h / 2.0))
        x2 = max(0.0, min(1.0, xc + w / 2.0))
        y2 = max(0.0, min(1.0, yc + h / 2.0))
        nw, nh = x2 - x1, y2 - y1
        nxc, nyc = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        if nw <= 0.0 or nh <= 0.0 or (nw * nh) < min_box_area:
            stats["degenerate_boxes_dropped"] += 1
            continue

        if old_to_new_id:
            if old_cls not in old_to_new_id:
                stats["unknown_class_boxes_dropped"] += 1
                continue
            new_cls = old_to_new_id[old_cls]
            if new_cls is None:
                stats["ignored_class_boxes_dropped"] += 1
                continue
        else:
            new_cls = 0

        cleaned.append((new_cls, nxc, nyc, nw, nh))

    return cleaned


def collect_samples(
    source_dir: Path,
    old_to_new_id: Dict[int, Optional[int]],
    pre_cfg: dict,
    stats: Counter,
    is_hard_negative: bool = False,
) -> List[SampleRecord]:
    image_paths = sorted(
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    records: List[SampleRecord] = []
    min_box_area = float(pre_cfg.get("min_box_area", 0.00005))
    treat_unlabeled = bool(pre_cfg.get("treat_unlabeled_as_background", True))
    strip_rf = bool(pre_cfg.get("group_roboflow_variants", True))

    desc = "Scanning hard negatives" if is_hard_negative else "Validating dataset images"
    for img_path in tqdm(image_paths, desc=desc, unit="img"):
        if img_path.stat().st_size == 0:
            stats["corrupt_images_dropped"] += 1
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            stats["corrupt_images_dropped"] += 1
            continue

        if is_hard_negative:
            label_path = None
            boxes: List[Tuple[int, float, float, float, float]] = []
        else:
            label_path = find_label_for_image(img_path, source_dir)
            if label_path is None and not treat_unlabeled:
                stats["unlabeled_images_dropped"] += 1
                continue
            boxes = parse_and_clean_labels(label_path, old_to_new_id, min_box_area, stats)

        records.append(
            SampleRecord(
                image_path=img_path,
                label_path=label_path,
                boxes=boxes,
                sha256=compute_sha256(img_path),
                dhash=compute_dhash(img),
                group_key=extract_base_stem(img_path.stem, strip_roboflow=strip_rf),
                is_hard_negative=is_hard_negative,
            )
        )
    return records


def deduplicate_and_group(
    records: List[SampleRecord],
    pre_cfg: dict,
    stats: Counter,
) -> List[List[SampleRecord]]:
    """
    Removes exact SHA-256 duplicates, then clusters near-duplicates (dHash) and
    same-stem variants (e.g. Roboflow .rf.<hash> augmented copies) into atomic groups
    so no variant ever leaks across train/val/test splits.
    """
    dedup_exact = bool(pre_cfg.get("deduplicate_exact", True))
    dedup_near = bool(pre_cfg.get("deduplicate_near", True))
    hamming_thresh = int(pre_cfg.get("near_dup_hamming_threshold", 4))

    unique_records: List[SampleRecord] = []
    seen_sha = set()
    for rec in records:
        if dedup_exact and rec.sha256 in seen_sha:
            stats["exact_duplicates_removed"] += 1
            continue
        seen_sha.add(rec.sha256)
        unique_records.append(rec)

    # Disjoint-set (Union-Find) to merge same-stem & near-duplicate frames into atomic groups
    n = len(unique_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Group by normalized base stem (prevents Roboflow augmentation leakage)
    stem_first: Dict[str, int] = {}
    for i, rec in enumerate(unique_records):
        if rec.group_key in stem_first:
            union(stem_first[rec.group_key], i)
        else:
            stem_first[rec.group_key] = i

    # 2. Group near-duplicate images by 64-bit dHash
    if dedup_near and n > 1:
        dhashes = [r.dhash for r in unique_records]
        for i in range(n):
            hi = dhashes[i]
            for j in range(i + 1, n):
                if find(i) != find(j) and hamming_distance(hi, dhashes[j]) <= hamming_thresh:
                    union(i, j)
                    stats["near_duplicate_links_grouped"] += 1

    groups_map: Dict[int, List[SampleRecord]] = defaultdict(list)
    for i, rec in enumerate(unique_records):
        groups_map[find(i)].append(rec)

    return list(groups_map.values())


def split_groups(
    groups: List[List[SampleRecord]],
    ratios: dict,
    seed: int,
) -> Dict[str, List[SampleRecord]]:
    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)

    total_imgs = sum(len(g) for g in shuffled)
    target_train = int(round(total_imgs * float(ratios["train"])))
    target_val = int(round(total_imgs * float(ratios["val"])))

    grouped_splits: Dict[str, List[List[SampleRecord]]] = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}
    for grp in shuffled:
        if counts["train"] < target_train:
            grouped_splits["train"].append(grp)
            counts["train"] += len(grp)
        elif counts["val"] < target_val:
            grouped_splits["val"].append(grp)
            counts["val"] += len(grp)
        else:
            grouped_splits["test"].append(grp)
            counts["test"] += len(grp)

    # Move whole atomic groups (never individual images) if val or test is empty
    if len(shuffled) >= 3:
        if not grouped_splits["val"] and len(grouped_splits["train"]) > 1:
            grouped_splits["val"].append(grouped_splits["train"].pop())
        if not grouped_splits["test"] and len(grouped_splits["train"]) > 1:
            grouped_splits["test"].append(grouped_splits["train"].pop())

    return {sp: [rec for g in grps for rec in g] for sp, grps in grouped_splits.items()}


def write_label_file(path: Path, boxes: List[Tuple[int, float, float, float, float]]) -> None:
    if not boxes:
        path.write_text("", encoding="utf-8")
        return
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in boxes]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_light_offline_augment(
    img: np.ndarray,
    boxes: List[Tuple[int, float, float, float, float]],
    aug_cfg: dict,
    rng: random.Random,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    out_img = img.copy()
    out_boxes = list(boxes)

    if aug_cfg.get("horizontal_flip", True) and rng.random() < 0.5:
        out_img = cv2.flip(out_img, 1)
        out_boxes = [(c, 1.0 - xc, yc, w, h) for c, xc, yc, w, h in out_boxes]

    if aug_cfg.get("brightness_contrast", True):
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-18, 18)
        out_img = cv2.convertScaleAbs(out_img, alpha=alpha, beta=beta)

    if aug_cfg.get("slight_blur", True) and rng.random() < 0.3:
        out_img = cv2.GaussianBlur(out_img, (3, 3), 0)

    return out_img, out_boxes


def materialize_splits(
    splits: Dict[str, List[SampleRecord]],
    processed_dir: Path,
    pre_cfg: dict,
    seed: int,
    stats: Counter,
) -> Dict[str, Dict[str, int]]:
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    aug_cfg = pre_cfg.get("offline_train_augment") or {}
    aug_enabled = bool(aug_cfg.get("enabled", False))
    aug_copies = int(aug_cfg.get("copies_per_positive_image", 1))
    rng = random.Random(seed)

    split_summary: Dict[str, Dict[str, int]] = {}

    for split_name, records in splits.items():
        img_out_dir = processed_dir / "images" / split_name
        lbl_out_dir = processed_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        positives = 0
        negatives = 0
        total_boxes = 0
        augmented = 0

        for idx, rec in enumerate(records):
            ext = rec.image_path.suffix.lower()
            prefix = "hn_" if rec.is_hard_negative else ""
            stem = f"{prefix}{split_name}_{idx:06d}_{rec.sha256[:8]}"
            dst_img = img_out_dir / f"{stem}{ext}"
            dst_lbl = lbl_out_dir / f"{stem}.txt"

            shutil.copy2(rec.image_path, dst_img)
            write_label_file(dst_lbl, rec.boxes)

            if rec.boxes:
                positives += 1
                total_boxes += len(rec.boxes)
            else:
                negatives += 1

            # Optional offline light augmentation strictly on train positive frames
            if split_name == "train" and aug_enabled and rec.boxes and not rec.is_hard_negative:
                img_bgr = cv2.imread(str(rec.image_path))
                if img_bgr is not None:
                    for c_idx in range(aug_copies):
                        aug_img, aug_boxes = apply_light_offline_augment(img_bgr, rec.boxes, aug_cfg, rng)
                        aug_stem = f"{stem}_aug{c_idx}"
                        cv2.imwrite(str(img_out_dir / f"{aug_stem}.jpg"), aug_img)
                        write_label_file(lbl_out_dir / f"{aug_stem}.txt", aug_boxes)
                        augmented += 1
                        positives += 1
                        total_boxes += len(aug_boxes)

        split_summary[split_name] = {
            "total_images": positives + negatives,
            "positive_images": positives,
            "background_or_negative_images": negatives,
            "total_boxes": total_boxes,
            "offline_augmented_images": augmented,
        }
        stats[f"{split_name}_images"] = positives + negatives

    return split_summary


def write_data_yaml(processed_dir: Path, project_root: Path, class_names: Dict[int, str]) -> Path:
    data_yaml_obj = {
        "path": str(processed_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {int(k): str(v) for k, v in sorted(class_names.items())},
    }
    processed_yaml = processed_dir / "data.yaml"
    root_yaml = project_root / "data.yaml"

    for target in (processed_yaml, root_yaml):
        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(data_yaml_obj, f, sort_keys=False, allow_unicode=True)

    return processed_yaml


def prepare_dataset(config_path: Path) -> Path:
    load_dotenv()
    project_root = config_path.resolve().parent
    cfg = load_config(config_path)
    pre_cfg = cfg["preprocessing"]
    ds_cfg = cfg["dataset"]
    seed = int(cfg["project"].get("seed", 42))

    source_dir = resolve_dataset_source(cfg, project_root)
    raw_names = discover_source_class_names(source_dir)
    old_to_new_id, clean_names = build_class_mapping(raw_names, pre_cfg)

    print(f"[DATA] Source classes discovered ({len(raw_names)}): {raw_names}")
    print(f"[DATA] Normalized classes ({len(clean_names)}): {clean_names}")

    stats: Counter = Counter()
    records = collect_samples(source_dir, old_to_new_id, pre_cfg, stats, is_hard_negative=False)
    if not records:
        raise RuntimeError(f"No valid images found under: {source_dir}")

    groups = deduplicate_and_group(records, pre_cfg, stats)
    splits = split_groups(groups, pre_cfg["split_ratios"], seed=seed)

    # Optional hard negatives (clean empty railway track / ballast frames)
    hn_dir = (project_root / ds_cfg.get("hard_negatives_dir", "data/hard_negatives")).resolve()
    if hn_dir.exists():
        hn_records = collect_samples(hn_dir, old_to_new_id, pre_cfg, stats, is_hard_negative=True)
        if hn_records:
            hn_groups = deduplicate_and_group(hn_records, pre_cfg, stats)
            eval_ratio = float(ds_cfg.get("hard_negatives_eval_ratio", 0.2))
            hn_ratios = {
                "train": max(0.0, 1.0 - eval_ratio),
                "val": eval_ratio / 2.0,
                "test": eval_ratio / 2.0,
            }
            hn_splits = split_groups(hn_groups, hn_ratios, seed=seed + 1)
            for sp in ("train", "val", "test"):
                splits[sp].extend(hn_splits[sp])
            print(f"[DATA] Added {len(hn_records)} hard-negative empty-track frames across train/val/test.")

    processed_dir = (project_root / ds_cfg.get("processed_dir", "data/processed")).resolve()
    split_summary = materialize_splits(splits, processed_dir, pre_cfg, seed, stats)
    processed_yaml = write_data_yaml(processed_dir, project_root, clean_names)

    # Class distribution per split
    class_counts: Dict[str, Dict[str, int]] = {}
    for sp, recs in splits.items():
        c = Counter(b[0] for r in recs for b in r.boxes)
        class_counts[sp] = {clean_names[cid]: int(cnt) for cid, cnt in sorted(c.items())}

    report = {
        "source_dir": str(source_dir),
        "processed_dir": str(processed_dir),
        "data_yaml": str(processed_yaml),
        "raw_classes": raw_names,
        "normalized_classes": clean_names,
        "split_summary": split_summary,
        "class_box_counts": class_counts,
        "cleaning_audit": dict(stats),
    }
    report_path = processed_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n[DATA] Dataset preparation complete!")
    print(f"       data.yaml : {processed_yaml}")
    print(f"       report    : {report_path}")
    for sp, info in split_summary.items():
        print(
            f"       {sp:5s}     : {info['total_images']} imgs "
            f"({info['positive_images']} pos, {info['background_or_negative_images']} empty/bg, "
            f"{info['total_boxes']} boxes)"
        )
    return processed_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate YOLO railway obstacle dataset.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config.yaml")
    args = parser.parse_args()
    prepare_dataset(args.config)


if __name__ == "__main__":
    main()
