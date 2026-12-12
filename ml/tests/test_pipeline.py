"""Unit tests for the pure-python parts of the ML pipeline.

Deliberately dependency-free (no torch/numpy/xgboost) so they run in CI and in
the app sandbox: they cover the label maths, the fraud feature contract, the
audit hash chain and the artifact merge that the runtime depends on.

    python -m pytest ml/tests -q
"""
from __future__ import annotations

import math

import pytest

from ml.config import FRAUD_BANDS, SEVERITY_CLASSES, severity_from_damage
from ml.export_artifact import merge_artifact
from ml.fraud_features import band_for, build_features, logit_to_probability, score_claim
from ml.prepare_dataset import area_fraction, box_to_yolo, grade_record, iou, split_records, yolo_to_box
from ml.service.audit import chain_hash, verify_chain


# --- Milestone 1: preprocessing -------------------------------------------------

def test_box_to_yolo_returns_normalised_centre_and_size():
    cx, cy, w, h = box_to_yolo(100, 50, 300, 150, width=400, height=200)
    assert cx == pytest.approx(0.5)
    assert cy == pytest.approx(0.5)
    assert w == pytest.approx(0.5)
    assert h == pytest.approx(0.5)
    assert 0 <= cx <= 1 and 0 <= w <= 1


def test_yolo_roundtrip_recovers_original_box():
    box = (40.0, 30.0, 220.0, 180.0)
    restored = yolo_to_box(*box_to_yolo(*box, width=640, height=480), width=640, height=480)
    assert restored == pytest.approx(box, rel=1e-6)


def test_area_fraction_and_iou_are_bounded():
    assert area_fraction(0, 0, 640, 480, 640, 480) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_grade_record_escalates_with_extent():
    # Scratch: cosmetic when local, a panel repair once it covers 6%+, and a
    # replacement-grade repair at 18%+ of the frame.
    assert grade_record(["scratch"], 0.01) == "minor"
    assert grade_record(["scratch"], 0.1) == "moderate"
    assert grade_record(["scratch"], 0.25) == "severe"
    # Shattered glass is severe regardless of how little of the frame it covers.
    assert grade_record(["glass_shatter"], 0.005) == "severe"
    assert grade_record(["lamp_broken"], 0.005) != "minor"


def test_split_records_is_deterministic_and_covers_every_record():
    grades = SEVERITY_CLASSES
    records = [{"id": f"img-{i}", "severity": grades[i % len(grades)], "regions": []} for i in range(21)]
    first = split_records(records, val_fraction=0.2, seed=7)
    second = split_records(records, val_fraction=0.2, seed=7)
    assert [r["id"] for r in first["train"]] == [r["id"] for r in second["train"]]
    assert len(first["train"]) + len(first["val"]) == len(records)
    # Every grade must appear in both splits so the model sees all three.
    assert {r["severity"] for r in first["val"]} == set(grades)
    assert {r["severity"] for r in first["train"]} == set(grades)


def test_severity_from_damage_returns_a_known_class():
    for damage in ("dent", "scratch", "crack", "glass_shatter", "lamp_broken"):
        assert severity_from_damage(damage, 0.3) in SEVERITY_CLASSES


# --- Milestone 4: fraud features -------------------------------------------------

def test_build_features_matches_declared_feature_order():
    claim = {
        "days_to_report": 9,
        "policy_age_days": 20,
        "prior_claims_12m": 2,
        "claimed_amount": 6000,
        "photo_count": 2,
        "location_mismatch_km": 40,
        "incident_hour": 2,
        "duplicate_photo_match": True,
        "in_network_repairer": False,
        "third_party_involved": False,
        "injury_claim": True,
        "payment_detail_changed": True,
    }
    features = build_features(claim, model_estimate=2000)
    assert features["claimed_vs_model_ratio"] == pytest.approx(3.0)
    assert features["duplicate_photo_match"] == 1.0
    assert features["in_network_repairer"] == 0.0
    assert features["location_mismatch_km"] == 40.0


def test_score_is_exactly_the_sum_of_its_explanation():
    claim = {"days_to_report": 9, "prior_claims_12m": 2, "claimed_amount": 6000, "photo_count": 2}
    result = score_claim(claim, model_estimate=2000)
    reconstructed = result["baseLogit"] + sum(row["value"] for row in result["contributions"])
    assert reconstructed == pytest.approx(result["logit"], abs=1e-3)
    assert 0.0 <= result["probability"] <= 1.0


def test_suspicious_claim_scores_higher_than_clean_claim():
    clean = {"days_to_report": 1, "policy_age_days": 900, "prior_claims_12m": 0, "photo_count": 6, "in_network_repairer": True}
    suspicious = {
        "days_to_report": 12,
        "policy_age_days": 15,
        "prior_claims_12m": 3,
        "photo_count": 1,
        "location_mismatch_km": 60,
        "duplicate_photo_match": True,
        "payment_detail_changed": True,
    }
    assert score_claim(suspicious, 1000)["probability"] > score_claim(clean, 1000)["probability"]


def test_contributions_are_ranked_by_absolute_impact():
    result = score_claim({"duplicate_photo_match": True, "prior_claims_12m": 3}, 1000)
    magnitudes = [abs(row["value"]) for row in result["contributions"]]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_band_for_covers_the_whole_probability_range():
    assert band_for(0.0) == band_for(0.1)
    assert band_for(0.99) != band_for(0.05)
    # Every band boundary is reachable and monotonic in risk.
    bands = [band_for(p / 100) for p in range(0, 101)]
    assert bands == sorted(bands, key=lambda name: [b["band"] for b in FRAUD_BANDS].index(name))


# --- Milestone 6: audit chain ----------------------------------------------------

def test_hash_chain_links_rows_and_detects_tampering():
    payload_a = {"claim": "c1", "decision": "approve"}
    payload_b = {"claim": "c1", "decision": "override"}
    hash_a = chain_hash("0" * 64, payload_a)
    hash_b = chain_hash(hash_a, payload_b)

    rows = [
        {"id": 1, "payload": payload_a, "prev_hash": "0" * 64, "row_hash": hash_a},
        {"id": 2, "payload": payload_b, "prev_hash": hash_a, "row_hash": hash_b},
    ]
    assert verify_chain(rows) == (True, None)

    tampered = [dict(rows[0]), {**rows[1], "payload": {"claim": "c1", "decision": "approve"}}]
    valid, broken = verify_chain(tampered)
    assert valid is False
    assert broken == 2


def test_chain_hash_is_stable_across_key_order():
    assert chain_hash("prev", {"a": 1, "b": 2}) == chain_hash("prev", {"b": 2, "a": 1})


# --- Milestone 6: artifact export ------------------------------------------------

def test_merge_artifact_preserves_base_and_applies_training_metrics():
    base = {
        "artifactVersion": "1.3.0",
        "modelVersion": "icv-baseline-1.3.0",
        "detector": {"kind": "saliency-grid-baseline", "severityThresholds": {"moderate": 0.4, "severe": 0.66}},
        "fraud": {"thresholds": {"bands": [{"band": "low", "max": 0.35}]}},
        "parts": {"views": {"front": []}},
    }
    detector_metrics = {
        "weights": "artifacts/detector.pt",
        "mAP50": 0.71,
        "mAP50_95": 0.48,
        "precision": 0.69,
        "recall": 0.64,
        "severityThresholds": {"moderate": 0.45, "severe": 0.7},
    }
    explainer = {
        "means": {"days_to_report": 4.0},
        "scales": {"days_to_report": 6.0},
        "coefficients": {"days_to_report": 0.5},
        "baseLogit": -1.6,
    }

    merged = merge_artifact(base, detector_metrics=detector_metrics, fraud_explainer=explainer, version="2.0.0")

    assert merged["artifactVersion"] == "2.0.0"
    assert merged["modelVersion"] == "icv-2.0.0"
    assert merged["detector"]["kind"] == "yolov8"
    assert merged["detector"]["metrics"]["mAP50"] == 0.71
    assert merged["detector"]["severityThresholds"]["severe"] == 0.7
    assert merged["fraud"]["coefficients"]["days_to_report"] == 0.5
    assert merged["fraud"]["baseLogit"] == -1.6
    # Untouched sections survive so a partial retrain is safe.
    assert merged["parts"]["views"]["front"] == []
    assert base["artifactVersion"] == "1.3.0"  # input not mutated


def test_merge_artifact_without_training_data_keeps_baseline():
    base = {"artifactVersion": "1.3.0", "modelVersion": "icv-baseline-1.3.0", "detector": {"kind": "saliency-grid-baseline"}}
    merged = merge_artifact(base)
    assert merged["detector"]["kind"] == "saliency-grid-baseline"
    assert merged["trainedAt"]


def test_logit_to_probability_is_bounded_and_monotonic():
    assert logit_to_probability(-50) < 0.001
    assert logit_to_probability(50) > 0.999
    assert logit_to_probability(0) == pytest.approx(0.5)
    assert logit_to_probability(1) > logit_to_probability(0)
    assert not math.isnan(logit_to_probability(-1000))
