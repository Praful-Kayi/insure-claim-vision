"""Milestone 2b — train the severity classifier and export Grad-CAM evidence.

A ResNet-18 fine-tuned on the graded crops predicts minor / moderate / severe.
Severity is the label the cost engine prices, so the loss is class-weighted
(severe claims are rare) and the report includes a calibration table — an
adjuster needs to know that "70% severe" really means 70%.

    python -m ml.train_severity --data data/processed

Outputs
-------
artifacts/severity.pt           checkpoint (state_dict + class order + imgsz)
artifacts/severity_metrics.json accuracy, macro-F1, confusion matrix, ECE
artifacts/gradcam_samples/*.png heatmaps for the model card
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18

from ml.config import ARTIFACT_DIR, DATA_DIR, SEVERITY, SEVERITY_CLASSES
from ml.gradcam import GradCAM, downsample_heatmap, overlay_png


class SeverityDataset(Dataset):
    """Reads ``severity_{split}.csv`` produced by ml/prepare_dataset.py."""

    def __init__(self, manifest: Path, image_dir: Path, train: bool):
        import pandas as pd

        frame = pd.read_csv(manifest)
        self.frame = frame[frame["severity"].isin(SEVERITY_CLASSES)].reset_index(drop=True)
        self.image_dir = Path(image_dir)
        augment = [
            transforms.Resize((SEVERITY.imgsz, SEVERITY.imgsz)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(7),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        ] if train else [transforms.Resize((SEVERITY.imgsz, SEVERITY.imgsz))]
        self.transform = transforms.Compose(
            augment + [transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        from PIL import Image

        row = self.frame.iloc[index]
        image = Image.open(self.image_dir / row["file_name"]).convert("RGB")
        label = SEVERITY_CLASSES.index(row["severity"])
        return self.transform(image), label


def class_weights(dataset: SeverityDataset) -> torch.Tensor:
    counts = np.array([sum(dataset.frame["severity"] == grade) for grade in SEVERITY_CLASSES], dtype=np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Mean |accuracy − confidence| across confidence bins (0 = perfect calibration)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    ece, total = 0.0, len(labels)
    for low in np.linspace(0, 1, bins, endpoint=False):
        mask = (confidences > low) & (confidences <= low + 1 / bins)
        if not mask.any():
            continue
        accuracy = float((predictions[mask] == labels[mask]).mean())
        ece += abs(accuracy - float(confidences[mask].mean())) * mask.sum() / total
    return float(ece)


def train(data_dir: Path, out_dir: Path, epochs: int | None = None) -> dict:
    torch.manual_seed(SEVERITY.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = SeverityDataset(data_dir / "severity_train.csv", data_dir / "images" / "train", train=True)
    val_ds = SeverityDataset(data_dir / "severity_val.csv", data_dir / "images" / "val", train=False)

    model = resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, len(SEVERITY_CLASSES))
    model.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_ds).to(device) if SEVERITY.class_balance else None,
        label_smoothing=SEVERITY.label_smoothing,
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=SEVERITY.lr, weight_decay=SEVERITY.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs or SEVERITY.epochs)

    train_loader = DataLoader(train_ds, batch_size=SEVERITY.batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=SEVERITY.batch, shuffle=False, num_workers=2)

    best_f1, best_state = -1.0, None
    for epoch in range(epochs or SEVERITY.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimiser.step()
        scheduler.step()

        metrics = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1}: macro-F1={metrics['macroF1']:.4f} acc={metrics['accuracy']:.4f}")
        if metrics["macroF1"] > best_f1:
            best_f1 = metrics["macroF1"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            best_metrics = metrics

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": best_state,
        "classes": SEVERITY_CLASSES,
        "imgsz": SEVERITY.imgsz,
        "backbone": SEVERITY.backbone,
    }
    torch.save(checkpoint, out_dir / "severity.pt")

    report = {
        "checkpoint": str(out_dir / "severity.pt"),
        "classes": SEVERITY_CLASSES,
        "epochs": epochs or SEVERITY.epochs,
        **best_metrics,
    }
    (out_dir / "severity_metrics.json").write_text(json.dumps(report, indent=2))

    # Evidence for the model card: Grad-CAM on the last residual block.
    model.load_state_dict(best_state)
    model.eval()
    cam = GradCAM(model, model.layer4[-1])
    samples_dir = out_dir / "gradcam_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_rows = val_ds.frame.head(4)
    for _, row in sample_rows.iterrows():
        image_path = data_dir / "images" / "val" / row["file_name"]
        tensor, _ = val_ds[int(row.name)]
        heat = cam(tensor.unsqueeze(0).to(device))
        overlay_png(heat, str(image_path), str(samples_dir / f"gradcam_{Path(row['file_name']).stem}.png"))
    cam.close()

    report["gradcamSamples"] = [str(path.name) for path in sorted(samples_dir.glob("*.png"))]
    report["heatmapGrid"] = downsample_heatmap(heat if len(sample_rows) else np.zeros((SEVERITY.imgsz, SEVERITY.imgsz)))
    (out_dir / "severity_metrics.json").write_text(json.dumps(report, indent=2))
    return report


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score

    model.eval()
    probs, labels_all = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels_all.append(labels.numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, len(SEVERITY_CLASSES)))
    labels = np.concatenate(labels_all) if labels_all else np.zeros((0,), dtype=int)
    predictions = probs.argmax(axis=1) if len(probs) else np.zeros((0,), dtype=int)

    return {
        "accuracy": round(float((predictions == labels).mean()) if len(labels) else 0.0, 4),
        "macroF1": round(float(f1_score(labels, predictions, average="macro", zero_division=0)) if len(labels) else 0.0, 4),
        "confusion": confusion_matrix(labels, predictions, labels=list(range(len(SEVERITY_CLASSES)))).tolist() if len(labels) else [],
        "ece": round(expected_calibration_error(probs, labels) if len(labels) else 0.0, 4),
        "support": {grade: int((labels == index).sum()) for index, grade in enumerate(SEVERITY_CLASSES)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the damage severity classifier.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "processed")
    parser.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.out, args.epochs), indent=2))


if __name__ == "__main__":
    main()
