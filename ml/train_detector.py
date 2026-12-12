"""Milestone 2a — train the vehicle-part / damage-type detector (YOLOv8).

Ultralytics YOLOv8 is a single-stage detector: it predicts class probabilities
and box offsets on a grid of anchors in one forward pass, which is why it is
fast enough to run on every claim photo at intake.

    python -m ml.train_detector --data data/processed/dataset.yaml

Outputs
-------
artifacts/detector.pt          best checkpoint (drop into the FastAPI service)
artifacts/detector_metrics.json mAP50, mAP50-95, precision, recall per class
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.config import ARTIFACT_DIR, DATA_DIR, DETECTOR, RUNS_DIR


def train(data_yaml: Path, out_dir: Path, epochs: int | None = None) -> dict:
    """Fine-tune YOLOv8n on the damage dataset and return its validation metrics."""
    from ultralytics import YOLO  # imported lazily so unit tests need no torch

    model = YOLO(DETECTOR.base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs or DETECTOR.epochs,
        imgsz=DETECTOR.imgsz,
        batch=DETECTOR.batch,
        patience=DETECTOR.patience,
        seed=DETECTOR.seed,
        project=str(RUNS_DIR),
        name="detector",
        exist_ok=True,
        # Photograph-of-a-car augmentations: claims arrive at odd angles, in
        # poor light and with reflections. Flips are fine, 180° rotation is not
        # (an upside-down car is not a real claim).
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        degrees=8.0,
        translate=0.1,
        scale=0.4,
        mosaic=0.6,
        mixup=0.0,
    )

    metrics = model.val(data=str(data_yaml), conf=DETECTOR.conf, iou=DETECTOR.iou, split="val")
    best = Path(results.save_dir) / "weights" / "best.pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "detector.pt"
    if best.exists():
        target.write_bytes(best.read_bytes())

    summary = {
        "weights": str(target),
        "epochs": epochs or DETECTOR.epochs,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_mAP50": {
            name: round(float(value), 4) for name, value in zip(metrics.names.values(), metrics.box.ap50)
        },
        "severityThresholds": DETECTOR.severity_thresholds,
    }
    (out_dir / "detector_metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the YOLOv8 damage detector.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "processed" / "dataset.yaml")
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.out, args.epochs), indent=2))


if __name__ == "__main__":
    main()
