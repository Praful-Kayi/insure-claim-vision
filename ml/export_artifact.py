"""Milestone 6 — export the trained models into the runtime artifact.

The web application reads a single JSON-shaped artifact (`shared/artifact.js`).
This script merges a training run into that shape, so retraining is a drop-in
swap with no application code change:

    python -m ml.export_artifact --out shared/artifact.generated.json

``merge_artifact`` is pure, so it is covered by the unit tests without torch.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ml.config import ARTIFACT_DIR, FRAUD, REPO


def load_base_artifact(js_path: Path = REPO / "shared" / "artifact.js") -> dict:
    """Read the current runtime artifact by evaluating the ES module with Node."""
    script = (
        f"import('{js_path.as_posix()}').then((m) => process.stdout.write("
        "JSON.stringify(m.ARTIFACT || m.MODEL_ARTIFACT || {})))"
    )
    completed = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)


def merge_artifact(
    base: dict,
    detector_metrics: dict | None = None,
    severity_metrics: dict | None = None,
    fraud_explainer: dict | None = None,
    fraud_metrics: dict | None = None,
    version: str | None = None,
    trained_at: str | None = None,
) -> dict:
    """Fold a training run into the artifact the runtime already understands.

    Only keys the runtime reads are written; everything else stays as-is so a
    partially retrained pipeline (say, fraud only) is a safe operation.
    """
    artifact = json.loads(json.dumps(base))  # deep copy, keep the caller's dict

    if version:
        artifact["artifactVersion"] = version
        artifact["modelVersion"] = f"icv-{version}"
    artifact["trainedAt"] = trained_at or datetime.now(timezone.utc).isoformat(timespec="seconds")

    detector = artifact.setdefault("detector", {})
    if detector_metrics:
        detector["kind"] = "yolov8"
        detector["weights"] = detector_metrics.get("weights", "artifacts/detector.pt")
        detector["metrics"] = {
            key: detector_metrics[key]
            for key in ("mAP50", "mAP50_95", "precision", "recall")
            if key in detector_metrics
        }
        thresholds = detector_metrics.get("severityThresholds")
        if thresholds:
            detector["severityThresholds"] = thresholds
        artifact["partClasses"] = detector_metrics.get("partClasses") or artifact.get("partClasses")
        artifact["damageClasses"] = detector_metrics.get("damageClasses") or artifact.get("damageClasses")

    if severity_metrics:
        artifact["severity"] = {
            "kind": "resnet18",
            "classes": severity_metrics.get("classes", ["minor", "moderate", "severe"]),
            "metrics": {
                key: severity_metrics[key]
                for key in ("accuracy", "macroF1", "ece")
                if key in severity_metrics
            },
            "confusion": severity_metrics.get("confusion"),
            "gradcamSamples": severity_metrics.get("gradcamSamples", []),
        }

    fraud = artifact.setdefault("fraud", {})
    if fraud_explainer:
        # The dashboard's additive bars come from this linear surrogate; the
        # tree ensemble in artifacts/fraud.json remains the scorer of record.
        fraud["means"] = fraud_explainer["means"]
        fraud["scales"] = fraud_explainer["scales"]
        fraud["coefficients"] = fraud_explainer["coefficients"]
        fraud["baseLogit"] = fraud_explainer["baseLogit"]
    if fraud_metrics:
        fraud["booster"] = fraud_metrics.get("booster", FRAUD.booster)
        fraud["metrics"] = {
            key: fraud_metrics[key]
            for key in ("rocAuc", "prAuc", "brier", "baseRate", "rows")
            if key in fraud_metrics
        }
        if fraud_metrics.get("shapRanking"):
            fraud["shapRanking"] = fraud_metrics["shapRanking"]
        if fraud_metrics.get("bands"):
            bands = [{"band": entry["band"], "max": entry["max"]} for entry in fraud_metrics["bands"]]
            fraud.setdefault("thresholds", {})["bands"] = bands

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained models into the runtime artifact.")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--out", type=Path, default=REPO / "shared" / "artifact.generated.json")
    parser.add_argument("--version", default=None)
    args = parser.parse_args()

    def read(name: str) -> dict | None:
        path = args.artifacts / name
        return json.loads(path.read_text()) if path.exists() else None

    artifact = merge_artifact(
        load_base_artifact(),
        detector_metrics=read("detector_metrics.json"),
        severity_metrics=read("severity_metrics.json"),
        fraud_explainer=read("fraud_explainer.json"),
        fraud_metrics=read("fraud_metrics.json"),
        version=args.version,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2))
    print(f"wrote {args.out} (modelVersion={artifact['modelVersion']})")


if __name__ == "__main__":
    main()
