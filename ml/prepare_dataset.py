"""Milestone 1 — source and preprocess vehicle damage images.

Turns a Kaggle "Car Damage Detection & Severity" style annotation file into:

  * YOLO detection labels      (``labels/{split}/*.txt``)  — bounding boxes
  * a severity manifest        (``severity_{split}.csv``) — image → grade
  * a dataset descriptor       (``dataset.yaml``)         — classes for Ultralytics

Both COCO JSON and flat CSV annotations are supported. The module keeps the pure
parsing/conversion helpers free of PIL/OpenCV so they can be unit-tested without
the heavy training dependencies installed.

Usage
-----
    python -m ml.prepare_dataset \
        --images data/raw/images \
        --annotations data/raw/annotations.json \
        --format coco --out data/processed
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from ml.config import (
    DAMAGE_CLASSES,
    DATA_DIR,
    SEVERITY_CLASSES,
    SEVERITY_RANK,
    severity_from_damage,
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def clamp_box(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    """Normalise a box so x1<=x2 and y1<=y2 and every edge is inside the image."""
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)


def box_to_yolo(x1: float, y1: float, x2: float, y2: float, width: float, height: float) -> tuple[float, float, float, float]:
    """Convert absolute pixel corners into YOLO's normalised (cx, cy, w, h)."""
    if width <= 0 or height <= 0:
        raise ValueError("image width/height must be positive")
    x1, y1 = max(0.0, min(x1, width)), max(0.0, min(y1, height))
    x2, y2 = max(0.0, min(x2, width)), max(0.0, min(y2, height))
    w = max(0.0, x2 - x1) / width
    h = max(0.0, y2 - y1) / height
    cx = (x1 + x2) / 2 / width
    cy = (y1 + y2) / 2 / height
    return round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)


def yolo_to_box(cx: float, cy: float, w: float, h: float, width: float, height: float) -> tuple[float, float, float, float]:
    """Inverse of :func:`box_to_yolo` — used by the evaluator and the overlay."""
    x1 = (cx - w / 2) * width
    y1 = (cy - h / 2) * height
    x2 = (cx + w / 2) * width
    y2 = (cy + h / 2) * height
    return x1, y1, x2, y2


def area_fraction(x1: float, y1: float, x2: float, y2: float, width: float, height: float) -> float:
    """Share of the frame covered by the box — the extent signal used in grading."""
    if width <= 0 or height <= 0:
        return 0.0
    return max(0.0, (x2 - x1) * (y2 - y1)) / (width * height)


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return 0.0 if union <= 0 else inter / union


# ---------------------------------------------------------------------------
# Annotation readers
# ---------------------------------------------------------------------------
def read_coco(path: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    """Read a COCO annotation file into (images, image_id -> annotations)."""
    raw = json.loads(Path(path).read_text())
    images = raw.get("images", [])
    by_image: dict[str, list[dict]] = defaultdict(list)
    for ann in raw.get("annotations", []):
        by_image[str(ann["image_id"])].append(ann)
    return images, by_image


def read_csv(path: Path) -> dict[str, list[dict]]:
    """Read flat CSV annotations: filename,xmin,ymin,xmax,ymax,class,width,height."""
    by_image: dict[str, list[dict]] = defaultdict(list)
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_image[row["filename"]].append(
                {
                    "bbox": [float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"])],
                    "category": row.get("class") or row.get("label") or "dent",
                    "width": float(row.get("width") or 0),
                    "height": float(row.get("height") or 0),
                }
            )
    return by_image


def normalise_category(name: str) -> str:
    """Map free-text damage labels onto the model's class list."""
    slug = name.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "scratch": "scratch",
        "scuff": "scratch",
        "dent": "dent",
        "crack": "crack",
        "glass_shatter": "glass_shatter",
        "broken_glass": "glass_shatter",
        "lamp_broken": "lamp_broken",
        "broken_lamp": "lamp_broken",
        "tire_flat": "tire_flat",
        "flat_tyre": "tire_flat",
        "mirror_broken": "mirror_broken",
        "broken_mirror": "mirror_broken",
    }
    return aliases.get(slug, slug if slug in DAMAGE_CLASSES else "dent")


def grade_record(damage_classes: Iterable[str], extent: float) -> str:
    """Worst grade across the boxes on one image, adjusted for extent."""
    worst = "minor"
    for name in damage_classes:
        grade = severity_from_damage(name, extent)
        if SEVERITY_RANK[grade] > SEVERITY_RANK[worst]:
            worst = grade
    return worst


# ---------------------------------------------------------------------------
# Dataset writer
# ---------------------------------------------------------------------------
def build_records(images: list[dict], by_image: dict[str, list[dict]]) -> list[dict]:
    """Flatten COCO images + annotations into one record per image."""
    records = []
    for image in images:
        key = str(image.get("id"))
        file_name = image["file_name"]
        width = float(image.get("width") or 1)
        height = float(image.get("height") or 1)
        boxes = []
        for ann in by_image.get(key, []):
            x, y, w, h = ann["bbox"][:4]
            x1, y1, x2, y2 = clamp_box(x / width, y / height, (x + w) / width, (y + h) / height)
            label = normalise_category(str(ann.get("category") or ann.get("class") or "dent"))
            boxes.append(
                {
                    "class": label,
                    "bbox": [x1, y1, x2, y2],
                    "area_fraction": round(area_fraction(x1, y1, x2, y2, 1, 1), 6),
                }
            )
        if not boxes:
            continue
        extent = max(box["area_fraction"] for box in boxes)
        records.append(
            {
                "file_name": file_name,
                "width": width,
                "height": height,
                "boxes": boxes,
                "severity": grade_record([box["class"] for box in boxes], extent),
            }
        )
    return records


def split_records(records: list[dict], val_fraction: float = 0.2, seed: int = 42) -> dict[str, list[dict]]:
    """Stratified-by-severity split so every split sees all three grades."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        buckets[record["severity"]].append(record)

    splits = {"train": [], "val": []}
    for grade in SEVERITY_CLASSES:
        items = buckets.get(grade, [])[:]
        rng.shuffle(items)
        cut = max(1, int(round(len(items) * val_fraction))) if len(items) > 1 else 0
        splits["val"].extend(items[:cut])
        splits["train"].extend(items[cut:])
    rng.shuffle(splits["train"])
    rng.shuffle(splits["val"])
    return splits


def write_dataset(splits: dict[str, list[dict]], out_dir: Path) -> dict:
    """Write YOLO labels, the severity manifest and dataset.yaml."""
    out_dir = Path(out_dir)
    for split, records in splits.items():
        label_dir = out_dir / "labels" / split
        label_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"severity_{split}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file_name", "severity", "severity_index", "damage_classes", "regions"])
            for record in records:
                lines = []
                for box in record["boxes"]:
                    class_id = DAMAGE_CLASSES.index(box["class"])
                    x1, y1, x2, y2 = box["bbox"]
                    cx, cy, w, h = box_to_yolo(x1, y1, x2, y2, 1, 1)
                    lines.append(f"{class_id} {cx} {cy} {w} {h}")
                stem = Path(record["file_name"]).stem
                (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                writer.writerow(
                    [
                        record["file_name"],
                        record["severity"],
                        SEVERITY_RANK[record["severity"]],
                        "|".join(sorted({box["class"] for box in record["boxes"]})),
                        len(record["boxes"]),
                    ]
                )

    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(DAMAGE_CLASSES)}\n"
        f"names: {json.dumps(DAMAGE_CLASSES)}\n"
    )
    (out_dir / "dataset.yaml").write_text(yaml_text)

    summary = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "classes": DAMAGE_CLASSES,
        "severity_counts": {
            grade: sum(1 for record in splits["train"] if record["severity"] == grade) for grade in SEVERITY_CLASSES
        },
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the Kaggle car-damage dataset for training.")
    parser.add_argument("--images", type=Path, default=DATA_DIR / "raw" / "images")
    parser.add_argument("--annotations", type=Path, default=DATA_DIR / "raw" / "annotations.json")
    parser.add_argument("--format", choices=["coco", "csv"], default="coco")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "processed")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.format == "coco":
        images, by_image = read_coco(args.annotations)
    else:
        images, by_image = [], read_csv(args.annotations)
        for name, anns in by_image.items():
            images.append(
                {
                    "id": name,
                    "file_name": name,
                    "width": anns[0].get("width") or 1,
                    "height": anns[0].get("height") or 1,
                }
            )

    records = build_records(images, by_image)
    splits = split_records(records, args.val_fraction, args.seed)
    summary = write_dataset(splits, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
