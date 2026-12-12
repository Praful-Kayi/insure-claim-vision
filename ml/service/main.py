"""Milestone 6 — FastAPI inference service.

Wraps the trained models in an HTTP API with structured logging, Prometheus
metrics and an audit trail. The React dashboard can call this service instead of
the in-process JS baseline by setting ``INFERENCE_URL``.

    uvicorn ml.service.main:app --host 0.0.0.0 --port 8000

Endpoints
---------
GET  /health          liveness + which models actually loaded
POST /v1/detect       YOLOv8 part/damage boxes for one image
POST /v1/severity     severity grade + Grad-CAM grid for one crop
POST /v1/fraud        explainable fraud probability from claim metadata
POST /v1/assess       full pipeline: detect → grade → price → screen → decide
GET  /metrics         Prometheus text exposition
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
from collections import Counter
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from ml.config import ARTIFACT_DIR, DAMAGE_CLASSES, SEVERITY_CLASSES, SERVICE, severity_from_damage
from ml.fraud_features import score_claim
from ml.service.audit import AuditLog

logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
log = logging.getLogger("icv.service")

app = FastAPI(title="InsureClaim Vision inference", version="1.0.0")
audit = AuditLog()

# Process-local counters: cheap, dependency-free Prometheus exposition.
COUNTERS: Counter[str] = Counter()
LATENCIES: dict[str, list[float]] = {}
MODELS: dict[str, Any] = {}


class ImageRequest(BaseModel):
    image_base64: str = Field(..., description="Raw base64 or data URL of the claim photo")
    conf: float = 0.25


class SeverityRequest(ImageRequest):
    damage_class: str | None = None


class FraudRequest(BaseModel):
    claim: dict[str, Any]
    model_estimate: float | None = None


class AssessRequest(ImageRequest):
    claim_id: str = "unknown"
    claim: dict[str, Any] = Field(default_factory=dict)
    actor: str = "service"


def decode_image(payload: str):
    """Decode a data URL or bare base64 string into a PIL image."""
    from PIL import Image

    if "," in payload and payload.strip().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - surface as a 400, not a 500
        raise HTTPException(status_code=400, detail=f"invalid image payload: {exc}") from exc


def load_models() -> dict[str, Any]:
    """Load checkpoints once; report what is available instead of failing hard.

    A missing checkpoint is normal on a fresh clone — the service then answers
    503 on that stage and the caller falls back to the baseline runtime.
    """
    if MODELS:
        return MODELS

    detector_path = ARTIFACT_DIR / "detector.pt"
    if detector_path.exists():
        from ultralytics import YOLO

        MODELS["detector"] = YOLO(str(detector_path))
        log.info("detector_loaded %s", detector_path)

    severity_path = ARTIFACT_DIR / "severity.pt"
    if severity_path.exists():
        import torch

        checkpoint = torch.load(severity_path, map_location="cpu")
        from torchvision.models import resnet18

        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(checkpoint.get("classes", SEVERITY_CLASSES)))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        MODELS["severity"] = {"model": model, "classes": checkpoint.get("classes", SEVERITY_CLASSES), "imgsz": checkpoint.get("imgsz", 224)}

    return MODELS


def timed(stage: str, started: float) -> None:
    LATENCIES.setdefault(stage, []).append((time.perf_counter() - started) * 1000)
    COUNTERS[f"{stage}_total"] += 1


@app.on_event("startup")
def startup() -> None:
    load_models()
    audit.ensure_schema()
    log.info("service_ready models=%s", sorted(MODELS))


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "models": sorted(MODELS),
        "missing": [name for name in ("detector", "severity") if name not in MODELS],
        "artifactDir": str(ARTIFACT_DIR),
        "audit": audit.enabled,
    }


@app.post("/v1/detect")
def detect(request: ImageRequest) -> dict:
    started = time.perf_counter()
    if "detector" not in load_models():
        COUNTERS["detect_unavailable_total"] += 1
        raise HTTPException(status_code=503, detail="detector checkpoint not trained yet (run ml/train_detector.py)")

    image = decode_image(request.image_base64)
    result = MODELS["detector"].predict(image, conf=request.conf, verbose=False)[0]
    width, height = image.size
    regions = []
    for box, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
        x1, y1, x2, y2 = box
        regions.append(
            {
                "box": {"x": x1 / width, "y": y1 / height, "w": (x2 - x1) / width, "h": (y2 - y1) / height},
                "confidence": round(float(score), 4),
                "class": result.names[int(cls)],
            }
        )
    timed("detect", started)
    return {"regions": regions, "width": width, "height": height, "model": "yolov8"}


@app.post("/v1/severity")
def severity(request: SeverityRequest) -> dict:
    started = time.perf_counter()
    loaded = load_models()
    if "severity" not in loaded:
        raise HTTPException(status_code=503, detail="severity checkpoint not trained yet (run ml/train_severity.py)")

    import torch
    from torchvision import transforms

    from ml.gradcam import GradCAM, downsample_heatmap

    bundle = loaded["severity"]
    image = decode_image(request.image_base64)
    transform = transforms.Compose(
        [
            transforms.Resize((bundle["imgsz"], bundle["imgsz"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = transform(image).unsqueeze(0)

    cam = GradCAM(bundle["model"], bundle["model"].layer4[-1])
    heat = cam(tensor)
    cam.close()

    with torch.no_grad():
        probabilities = torch.softmax(bundle["model"](tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    timed("severity", started)
    return {
        "grade": bundle["classes"][index],
        "confidence": round(float(probabilities[index]), 4),
        "probabilities": {grade: round(float(probabilities[i]), 4) for i, grade in enumerate(bundle["classes"])},
        "heatmap": downsample_heatmap(heat),
        "model": "resnet18",
    }


@app.post("/v1/fraud")
def fraud(request: FraudRequest) -> dict:
    started = time.perf_counter()
    explainer_path = ARTIFACT_DIR / "fraud_explainer.json"
    explainer = json.loads(explainer_path.read_text()) if explainer_path.exists() else {}
    result = score_claim(
        request.claim,
        request.model_estimate,
        coefficients=explainer.get("coefficients"),
        base_logit=explainer.get("baseLogit", -1.85),
    )
    timed("fraud", started)
    return {**result, "model": explainer.get("booster", "logistic-surrogate")}


@app.post("/v1/assess")
def assess(request: AssessRequest) -> dict:
    """Run the whole pipeline and write an auditable decision record."""
    started = time.perf_counter()
    payload = request.claim

    try:
        detection = detect(ImageRequest(image_base64=request.image_base64, conf=request.conf))
    except HTTPException:
        detection = {"regions": [], "model": "unavailable"}

    regions = []
    for region in detection["regions"]:
        grade = severity_from_damage(region["class"], region["box"]["w"] * region["box"]["h"])
        regions.append({**region, "grade": grade})

    estimate = float(payload.get("claimed_amount") or 0.0)
    fraud_result = fraud(FraudRequest(claim=payload, model_estimate=estimate))

    decision = {
        "recommendation": "refer" if fraud_result["band"] in {"high", "critical"} else "approve",
        "reason": "fraud band " + fraud_result["band"],
        "modelVersion": payload.get("modelVersion", "icv-trained"),
    }

    record = {
        "claimId": request.claim_id,
        "regions": regions,
        "fraud": fraud_result,
        "decision": decision,
        "latencyMs": round((time.perf_counter() - started) * 1000, 1),
    }
    audit.record(request.claim_id, "machine_assessment", request.actor, decision["modelVersion"], record)
    timed("assess", started)
    return record


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    lines = ["# TYPE icv_requests_total counter"]
    for name, value in sorted(COUNTERS.items()):
        lines.append(f'icv_requests_total{{stage="{name}"}} {value}')
    lines.append("# TYPE icv_stage_latency_ms gauge")
    for stage, samples in sorted(LATENCIES.items()):
        recent = samples[-50:]
        lines.append(f'icv_stage_latency_ms{{stage="{stage}"}} {sum(recent) / len(recent):.1f}')
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=SERVICE.get("host", "0.0.0.0"), port=int(os.environ.get("PORT", SERVICE.get("port", 8000))))
