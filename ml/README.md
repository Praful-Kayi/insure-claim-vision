# Python ML pipeline (`ml/`)

Trains the models that the dashboard can consume, and serves them over HTTP.
The web app ships with a deterministic baseline runtime so it works on a fresh
clone; this pipeline replaces that baseline with trained weights.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ml/requirements.txt
pip install scikit-learn xgboost shap pandas matplotlib fastapi uvicorn psycopg[binary] psycopg-pool
```

CPU-only by default. For GPU training install torch from the CUDA index first.

## Run the pipeline

```bash
# 1. Dataset: COCO JSON or flat CSV → YOLO labels + severity manifests
python -m ml.prepare_dataset --coco data/raw/annotations.json --images data/raw/images --out data/processed

# 2. Detector: parts + damage types (YOLOv8n fine-tune)
python -m ml.train_detector --data data/processed/dataset.yaml

# 3. Severity: minor / moderate / severe + Grad-CAM evidence
python -m ml.train_severity --data data/processed

# 4. Fraud: gradient-boosted trees + SHAP attribution
python -m ml.train_fraud --claims data/claims.csv

# 5. Export: merge the run into the runtime artifact contract
python -m ml.export_artifact --version 2.0.0
```

`ml.export_artifact` reads `shared/artifact.js`, merges the new metrics and
writes `shared/artifact.generated.json`. Copy those values into
`shared/artifact.js` (or point the loader at the generated file) and the whole
web app — detector thresholds, cost basis, fraud coefficients — runs on the
retrained models with no application code change.

## Expected dataset layout

```
data/raw/
  annotations.json          # COCO: images[] + annotations[] with bbox + category
  images/*.jpg
data/processed/             # written by prepare_dataset
  dataset.yaml              # Ultralytics config (nc, names, train/val paths)
  labels/{train,val}/*.txt  # class cx cy w h  (normalised)
  severity_{train,val}.csv  # file_name, severity, regions
  images/{train,val}/       # symlinked/copied frames
data/claims.csv             # fraud training rows + fraud_confirmed label
```

Column contract for `claims.csv`: `days_to_report`, `policy_age_days`,
`prior_claims_12m`, `claimed_amount`, `photo_count`, `location_mismatch_km`,
`incident_hour`, `duplicate_photo_match`, `in_network_repairer`,
`third_party_involved`, `injury_claim`, `payment_detail_changed`,
`fraud_confirmed`.

## Artifacts produced

| File | Used by |
| --- | --- |
| `artifacts/detector.pt` | `/v1/detect` (YOLOv8 weights) |
| `artifacts/detector_metrics.json` | mAP50, mAP50-95, P, R → model card |
| `artifacts/severity.pt` | `/v1/severity` (ResNet-18 state_dict) |
| `artifacts/severity_metrics.json` | accuracy, macro-F1, confusion, ECE |
| `artifacts/gradcam_samples/*.png` | heatmap evidence for the model card |
| `artifacts/fraud.json` | booster weights (XGBoost/LightGBM) |
| `artifacts/fraud_explainer.json` | linear surrogate the dashboard renders |
| `artifacts/fraud_metrics.json` | ROC-AUC, PR-AUC, Brier, SHAP ranking |
| `artifacts/shap_summary.png` | global attribution plot |

Checkpoints are git-ignored (they are large and reproducible from the scripts).

## Serve

```bash
uvicorn ml.service.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | which checkpoints loaded; `missing[]` lists what is absent |
| `POST /v1/detect` | `{image_base64}` → part/damage boxes + confidences |
| `POST /v1/severity` | `{image_base64}` → grade, probabilities, Grad-CAM grid |
| `POST /v1/fraud` | `{claim, model_estimate}` → probability + ranked contributions |
| `POST /v1/assess` | full pipeline + audit record write |
| `GET /metrics` | Prometheus text exposition |

The service degrades honestly: with no checkpoints it answers `503` on that
stage and `/health` names the missing file, rather than returning a plausible
but fake prediction. Every `/v1/assess` call appends to the PostgreSQL audit
chain (`decision_audit`, `prev_hash`/`row_hash`, verifiable with
`AuditLog.verify`).

## Tests

```bash
python -m pytest ml/tests -q     # 16 tests, no torch/numpy needed
```

They cover label maths (box normalisation, IoU, extent-driven grading,
stratified splits), the fraud feature contract (contributions sum exactly to the
log-odds), the audit hash chain (including tamper detection) and the artifact
merge.

## Docker

```bash
docker build -f ml/Dockerfile -t icv-inference .
docker run -p 8000:8000 -e DATABASE_URL=... -v $PWD/ml/artifacts:/app/ml/artifacts icv-inference
```

This image is Debian-based on purpose: PyTorch publishes no musl wheels, so an
Alpine build of torch is a source build. It is a self-hosted inference service,
separate from the Alpine Node image AppJet builds for the React dashboard.
