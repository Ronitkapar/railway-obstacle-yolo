#!/usr/bin/env python3
"""
package_project.py — Bundle the Project into a Clean Portable .zip Archive.

By default, packages all code, configs, and README while excluding heavy runtime
directories (.venv, data/raw, data/processed, runs, __pycache__, .env).
Pass `--include-weights` to also include trained best.pt and exported ONNX files.
"""

from __future__ import annotations

import argparse
import zipfile
from datetime import datetime
from pathlib import Path

EXCLUDE_DIRS = {".venv", "venv", "__pycache__", ".git", "data", "runs", "weights"}
EXCLUDE_FILES = {".env", ".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip"}


def package_zip(output_path: Path, include_weights: bool = False) -> Path:
    root = Path(__file__).resolve().parent
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    added = 0
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(root)

            if path.resolve() == output_path:
                continue
            if rel.name in EXCLUDE_FILES or rel.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue

            zf.write(path, arcname=str(Path(root.name) / rel))
            added += 1

        if include_weights:
            runs_dir = root / "runs"
            if runs_dir.exists():
                for pattern in ("**/weights/best.pt", "**/edge_export/*", "**/evaluation_report.md", "**/evaluation_summary.json"):
                    for artifact in sorted(runs_dir.glob(pattern)):
                        if artifact.is_file():
                            rel = artifact.relative_to(root)
                            zf.write(artifact, arcname=str(Path(root.name) / rel))
                            added += 1

    size_kb = output_path.stat().st_size / 1024.0
    print(f"[ZIP] Packaged {added} files -> {output_path} ({size_kb:.1f} KB)")
    return output_path


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description="Package the railway YOLO project into a .zip archive.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(f"railway-obstacle-yolo_{stamp}.zip"),
        help="Output .zip file path",
    )
    parser.add_argument(
        "--include-weights",
        action="store_true",
        help="Also bundle trained best.pt, ONNX export, and evaluation reports from runs/",
    )
    args = parser.parse_args()
    package_zip(args.output, include_weights=args.include_weights)


if __name__ == "__main__":
    main()
