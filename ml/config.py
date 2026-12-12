"""Shared configuration for the InsureClaim Vision training pipeline.

Everything the pipeline needs to reproduce a model run lives here so the
notebooks/scripts and the exported artifact stay in sync.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent

DATA_DIR = Path(os.environ.get("ICV_DATA_DIR", ROOT / "data"))
ARTIFACT_DIR = Path(os.environ.get("ICV_ARTIFACT_DIR", ROOT / "artifacts"))
RUNS_DIR = Path(os.environ.get("ICV_RUNS_DIR", ROOT / "runs"))

# ---------------------------------------------------------------------------
# Milestone 1 — dataset contract
# ---------------------------------------------------------------------------
# Kaggle "Car Damage Detection & Severity" style annotations. The detector
# learns vehicle parts + damage type; the severity head learns the three-band
# grade used by the cost engine.
DAMAGE_CLASSES = [
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "lamp_broken",
    "tire_flat",
    "mirror_broken",
]

PART_CLASSES = [
    "front_bumper",
    "rear_bumper",
    "bonnet",
    "boot_lid",
    "front_door",
    "rear_door",
    "front_wing",
    "rear_quarter",
    "windscreen",
    "rear_windscreen",
    "headlamp",
    "rear_lamp",
    "side_mirror",
    "sill",
    "roof",
    "alloy_wheel",
]

SEVERITY_CLASSES = ["minor", "moderate", "severe"]

# Base grade per damage type before extent/part multipliers are applied.
# A dent on a door is cosmetic-ish; shattered glass or a broken lamp is not.
DAMAGE_BASE_SEVERITY = {
    "scratch": "minor",
    "dent": "moderate",
    "crack": "moderate",
    "glass_shatter": "severe",
    "lamp_broken": "moderate",
    "tire_flat": "moderate",
    "mirror_broken": "severe",
}

# Parts where replacement (not repair) is the default once damaged.
REPLACEMENT_PARTS = {
    "windscreen",
    "rear_windscreen",
    "headlamp",
    "rear_lamp",
    "side_mirror",
    "alloy_wheel",
}

SEVERITY_RANK = {"minor": 0, "moderate": 1, "severe": 2}

# ---------------------------------------------------------------------------
# Milestone 2 — detector / severity hyper-parameters
# ---------------------------------------------------------------------------


@dataclass
class DetectorConfig:
    base_weights: str = "yolov8n.pt"
    epochs: int = 60
    imgsz: int = 640
    batch: int = 16
    patience: int = 12
    seed: int = 42
    conf: float = 0.25
    iou: float = 0.5
    # Severity bands over the 0..1 severity score (mirrors shared/artifact.js).
    severity_thresholds: dict = field(default_factory=lambda: {"moderate": 0.4, "severe": 0.66})
    severity_weights: dict = field(default_factory=lambda: {"peak": 0.5, "area": 0.3, "roughness": 0.2})
    reference_area_fraction: float = 0.12


@dataclass
class SeverityConfig:
    backbone: str = "resnet18"
    epochs: int = 25
    batch: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    imgsz: int = 224
    label_smoothing: float = 0.05
    seed: int = 42
    class_balance: bool = True  # inverse-frequency weights, severity is imbalanced


# ---------------------------------------------------------------------------
# Milestone 4 — fraud-screening feature contract
# ---------------------------------------------------------------------------
# Every feature is explainable to an adjuster: no opaque embeddings, so the
# SHAP attributions map 1:1 onto something a handler can argue with.
FRAUD_FEATURES = [
    "days_to_report",
    "days_policy_age_at_incident",
    "prior_claims_12m",
    "claimed_vs_model_ratio",
    "photo_count",
    "location_mismatch_km",
    "incident_hour",
    "duplicate_photo_match",
    "in_network_repairer",
    "third_party_involved",
    "injury_claim",
    "payment_detail_changed",
]

# Human-readable labels used in the dashboard / SHAP plots.
FRAUD_FEATURE_LABELS = {
    "days_to_report": "Days between incident and report",
    "days_policy_age_at_incident": "Policy age at incident (days)",
    "prior_claims_12m": "Prior claims in last 12 months",
    "claimed_vs_model_ratio": "Claimed amount / model estimate",
    "photo_count": "Photos supplied",
    "location_mismatch_km": "Incident vs registered address (km)",
    "incident_hour": "Incident hour of day",
    "duplicate_photo_match": "Duplicate photo match",
    "in_network_repairer": "In-network repairer used",
    "third_party_involved": "Third party involved",
    "injury_claim": "Injury claim attached",
    "payment_detail_changed": "Payout details recently changed",
}

# Bands over the 0..1 fraud probability.
FRAUD_BANDS = [
    {"band": "low", "max": 0.35},
    {"band": "elevated", "max": 0.55},
    {"band": "high", "max": 0.75},
    {"band": "critical", "max": 1.0},
]


@dataclass
class FraudConfig:
    booster: str = "xgboost"  # "xgboost" | "lightgbm"
    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    min_child_weight: float = 1.0
    reg_lambda: float = 1.0
    test_size: float = 0.2
    seed: int = 42


DETECTOR = DetectorConfig()
SEVERITY = SeverityConfig()
FRAUD = FraudConfig()

# ---------------------------------------------------------------------------
# Milestone 6 — service configuration
# ---------------------------------------------------------------------------
SERVICE = {
    "artifact_path": os.environ.get("ICV_ARTIFACT_PATH", str(ARTIFACT_DIR / "artifact.json")),
    "detector_weights": os.environ.get("ICV_DETECTOR_WEIGHTS", str(ARTIFACT_DIR / "detector.pt")),
    "severity_weights": os.environ.get("ICV_SEVERITY_WEIGHTS", str(ARTIFACT_DIR / "severity.pt")),
    "fraud_model": os.environ.get("ICV_FRAUD_MODEL", str(ARTIFACT_DIR / "fraud.json")),
    "database_url": os.environ.get("DATABASE_URL", ""),
    "log_level": os.environ.get("LOG_LEVEL", "info"),
}

for directory in (DATA_DIR, ARTIFACT_DIR, RUNS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def severity_from_damage(damage_class: str, area_fraction: float) -> str:
    """Combine damage type with its extent into a severity band.

    Extent matters: a scratch over 25% of a panel is not a "minor" repair, and
    a small dent is not a panel replacement. The rule is deterministic so the
    label can be audited, then the CNN learns the same mapping from pixels.
    """
    base = SEVERITY_RANK[DAMAGE_BASE_SEVERITY.get(damage_class, "moderate")]
    bump = 2 if area_fraction >= 0.18 else 1 if area_fraction >= 0.06 else 0
    rank = min(2, base + (1 if bump == 2 else 0) + (1 if bump >= 1 and base == 0 else 0))
    return SEVERITY_CLASSES[rank]
