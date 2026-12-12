"""Fraud-screening feature engineering (milestone 4).

Pure-python (no numpy) so the exact same code runs in training, in the FastAPI
service and in unit tests. Each feature is something an adjuster can verify,
which is what makes the SHAP attributions usable in a claim conversation.
"""
from __future__ import annotations

import math
from typing import Mapping

from ml.config import FRAUD_BANDS, FRAUD_FEATURE_LABELS, FRAUD_FEATURES

# Reference statistics (training-set means / scales). They live with the model
# so the runtime never has to recompute them; export_artifact.py overwrites them
# with the numbers observed in the training run.
DEFAULT_MEANS = {
    "days_to_report": 4.0,
    "days_policy_age_at_incident": 210.0,
    "prior_claims_12m": 0.6,
    "claimed_vs_model_ratio": 1.15,
    "photo_count": 4.0,
    "location_mismatch_km": 6.0,
    "incident_hour": 15.0,
    "duplicate_photo_match": 0.0,
    "in_network_repairer": 1.0,
    "third_party_involved": 0.5,
    "injury_claim": 0.15,
    "payment_detail_changed": 0.0,
}

DEFAULT_SCALES = {
    "days_to_report": 6.0,
    "days_policy_age_at_incident": 180.0,
    "prior_claims_12m": 1.1,
    "claimed_vs_model_ratio": 0.45,
    "photo_count": 2.5,
    "location_mismatch_km": 9.0,
    "incident_hour": 6.5,
    "duplicate_photo_match": 0.5,
    "in_network_repairer": 0.5,
    "third_party_involved": 0.5,
    "injury_claim": 0.35,
    "payment_detail_changed": 0.5,
}

# Log-odds contributions of one standardised unit of each feature. Positive
# values raise the fraud probability. These are the baseline model's
# coefficients; train_fraud.py replaces them with the fitted booster's
# surrogate (see export_artifact.py).
DEFAULT_COEFFICIENTS = {
    "days_to_report": 0.42,
    "days_policy_age_at_incident": -0.28,
    "prior_claims_12m": 0.55,
    "claimed_vs_model_ratio": 0.71,
    "photo_count": -0.18,
    "location_mismatch_km": 0.34,
    "incident_hour": 0.11,
    "duplicate_photo_match": 1.35,
    "in_network_repairer": -0.46,
    "third_party_involved": -0.22,
    "injury_claim": 0.29,
    "payment_detail_changed": 0.63,
}

BASE_LOGIT = -1.85


def _as_float(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def build_features(claim: Mapping, model_estimate: float | None = None) -> dict[str, float]:
    """Derive the model's raw feature vector from a claim record.

    ``claimed_vs_model_ratio`` is only meaningful once the CV + cost stages have
    produced an estimate; when they have not, it defaults to 1.0 (neutral).
    """
    claimed = _as_float(claim.get("claimed_amount"), 0.0)
    estimate = _as_float(model_estimate if model_estimate is not None else claim.get("model_estimate"), 0.0)
    ratio = claimed / estimate if estimate > 0 and claimed > 0 else 1.0

    return {
        "days_to_report": _as_float(claim.get("days_to_report"), 0.0),
        "days_policy_age_at_incident": _as_float(claim.get("policy_age_days"), 365.0),
        "prior_claims_12m": _as_float(claim.get("prior_claims_12m"), 0.0),
        "claimed_vs_model_ratio": ratio,
        "photo_count": _as_float(claim.get("photo_count"), 1.0),
        "location_mismatch_km": _as_float(claim.get("location_mismatch_km"), 0.0),
        "incident_hour": _as_float(claim.get("incident_hour"), 12.0),
        "duplicate_photo_match": 1.0 if claim.get("duplicate_photo_match") else 0.0,
        "in_network_repairer": 1.0 if claim.get("in_network_repairer", True) else 0.0,
        "third_party_involved": 1.0 if claim.get("third_party_involved") else 0.0,
        "injury_claim": 1.0 if claim.get("injury_claim") else 0.0,
        "payment_detail_changed": 1.0 if claim.get("payment_detail_changed") else 0.0,
    }


def standardise(features: Mapping[str, float], means=None, scales=None) -> dict[str, float]:
    """Z-score every feature so coefficients are comparable."""
    means = means or DEFAULT_MEANS
    scales = scales or DEFAULT_SCALES
    return {
        name: (features[name] - means[name]) / (scales[name] or 1.0) for name in FRAUD_FEATURES
    }


def contributions(z: Mapping[str, float], coefficients=None) -> dict[str, float]:
    """Per-feature log-odds contribution: coefficient × standardised value."""
    coefficients = coefficients or DEFAULT_COEFFICIENTS
    return {name: z[name] * coefficients[name] for name in FRAUD_FEATURES}


def logit_to_probability(logit: float) -> float:
    """Numerically stable sigmoid; never overflows for extreme log-odds."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


def score_claim(claim: Mapping, model_estimate: float | None = None, coefficients=None, base_logit: float = BASE_LOGIT) -> dict:
    """Full explainable score: probability, band, and sorted contributions.

    The probability is exactly ``sigmoid(base_logit + Σ contributions)``, so the
    dashboard's bars add up to the decision rather than approximating it.
    """
    features = build_features(claim, model_estimate)
    z = standardise(features)
    parts = contributions(z, coefficients)
    total = base_logit + sum(parts.values())
    probability = logit_to_probability(total)
    ranked = sorted(parts.items(), key=lambda item: abs(item[1]), reverse=True)

    return {
        "probability": round(probability, 4),
        "band": band_for(probability),
        "logit": round(total, 4),
        "baseLogit": round(base_logit, 4),
        "features": features,
        "contributions": [{"feature": name, "label": FRAUD_FEATURE_LABELS[name], "value": round(value, 4)} for name, value in ranked],
    }


def band_for(probability: float) -> str:
    for entry in FRAUD_BANDS:
        if probability <= entry["max"]:
            return entry["band"]
    return FRAUD_BANDS[-1]["band"]
