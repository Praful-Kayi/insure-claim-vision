# InsureClaim Vision

**Motor claims damage assessment, fraud screening and adjuster decision platform.**

A claim photo goes in. Out comes a graded damage map, an itemised repair estimate, a
fraud probability with the reasons that produced it, and a routing recommendation —
which a human adjuster approves, edits or overrides. Every decision, human or machine,
is written to a tamper-evident audit chain.

**Live app:** https://pnq6hcm73p.dev.onappjet.com

| Demo account | PIN | Role |
| --- | --- | --- |
| `adjuster@insureclaim.io` | `4242` | Adjuster — assess, approve, override |
| `senior@insureclaim.io` | `5151` | Senior adjuster — high-value authority |
| `siu@insureclaim.io` | `7373` | Special Investigations Unit — fraud queue |

---

## 1. The workflow, end to end

```
claimant / repairer photo
        │
        ▼
[1] INTAKE ── policy, incident time, location, amount claimed, photo set
        │      duplicate-photo check (perceptual hash, dHash)
        ▼
[2] DETECT ── locate damaged panels/damage types → bounding boxes + confidence
        │      baseline runtime: saliency grid · trained: YOLOv8 (ml/train_detector.py)
        ▼
[3] GRADE  ── severity per region: minor / moderate / severe
        │      score from damage type, extent, panel, depth + Grad-CAM-style heatmap
        ▼
[4] PRICE  ── parts + labour hours + refinish + materials + betterment + tax
        │
        ▼
[5] SCREEN ── fraud probability from 12 claim-metadata features
        │      exact per-feature contributions (log-odds), ranked by impact
        ▼
[6] DECIDE ── policy: auto-approve · adjuster review · SIU referral
        │
        ▼
[7] HUMAN  ── adjuster approves / overrides with a written reason
        │
        ▼
[8] AUDIT  ── append-only hash chain: who decided what, on which model version
```

## 2. How each stage actually works

### 2.1 Intake and duplicate detection
Each uploaded photo is reduced to a 64-bit **dHash** (difference hash): the image is
greyscaled, resized to 9×8, and each pixel is compared with its right neighbour to give
one bit. Two hashes are compared by **Hamming distance** (count of differing bits);
a small distance means "the same photo was submitted twice", a classic recycled-image
fraud signal that ends up as the `duplicate_photo_match` feature.

### 2.2 Damage localisation (milestone 1–2)
The deployed runtime uses a **saliency-grid baseline**: the image is cut into 8×8-pixel
cells; for each cell it computes luminance deviation, edge energy, texture roughness and
chroma spread against a reference model of a clean vehicle panel. Cells whose combined
anomaly score exceeds `mean + k·σ` become seeds, neighbouring seeds are merged
(1-cell gap), and each merged component becomes a **region proposal** with a
**bounding box** — the rectangle `(x1, y1, x2, y2)` that encloses the damage.

The training pipeline swaps this for a real **YOLOv8** detector (`ml/train_detector.py`),
which learns part and damage classes from labelled boxes. The runtime consumes whichever
artifact is present, so retraining needs no application change.

### 2.3 Severity grading (milestone 2)
Each region is scored from four weighted factors — damage type, extent (fraction of the
panel's reference area), panel value, and depth cue — then banded by thresholds
(`moderate ≥ 0.40`, `severe ≥ 0.66` in the shipped artifact). The thresholds travel with
each assessment so an adjuster can see exactly which score produced which grade.

A **heatmap** accompanies the grade: the same cell scores normalised to 0..1, rendered as
a translucent overlay so the adjuster sees *where* the evidence sits, not just the label.
The trained model produces the equivalent via **Grad-CAM** (`ml/gradcam.py`).

### 2.4 Repair cost estimation (milestone 3)
```
parts        = Σ (part price × replacement/repair factor)
labour       = Σ (panel hours × severity multiplier) × labour rate
refinish     = panels painted × refinish hours × rate + paint/materials
betterment   = parts cost × betterment % (new part on an old vehicle)
subtotal     = parts + labour + refinish + betterment
estimate     = subtotal × (1 + GST 18%)          rounded to the nearest rupee
```
Every line is itemised in the dashboard, so an adjuster can challenge a single line
instead of the whole number — the estimate is an argument, not a black box.

### 2.5 Fraud screening (milestone 4)
A gradient-boosted tree model (**XGBoost/LightGBM**, `ml/train_fraud.py`) scores 12
claim-metadata features: reporting delay, policy age, prior claims in 12 months, claimed
amount vs model estimate, photo count, location mismatch distance, incident hour,
duplicate photo match, in-network repairer, third party involved, injury claimed, and
payment-detail change.

The score is a **log-odds** value passed through a sigmoid to give a probability, and it
decomposes *exactly*:
```
logit = base_logit + Σ (standardised_feature × coefficient)
P(fraud) = sigmoid(logit)
```
The runtime ships a linear surrogate of the tree ensemble, so the ranked bars in the UI
sum precisely to the score shown. In training, **SHAP** attributions explain the tree
model itself and are exported alongside it, so the surrogate can be re-fitted whenever
the trees are retrained.

### 2.6 Decision policy (milestone 5)
Deterministic, auditable rules — not a model — decide the route:

| Condition | Route |
| --- | --- |
| fraud ≥ 0.65, or duplicate photo, or amount ≫ estimate | **SIU referral** |
| estimate > authority limit, or any severe region, or fraud ≥ 0.35 | **Adjuster review** |
| clean, in-authority, low fraud | **Auto-approve** (still reversible) |

The machine *recommends*; the human *decides*. Approve/override captures the adjuster,
a reason code and free text, and stores both the machine recommendation and the human
outcome so disagreement can be measured.

### 2.7 Audit trail (milestone 6)
```
row_hash = sha256(prev_hash ‖ canonical_json(payload))
```
Each entry links to its predecessor, so deleting or editing any row breaks every
subsequent hash. `GET /api/audit/verify` recomputes the chain and reports the first
broken link; the dashboard shows the result.

---

## 3. Where each milestone lives

| Milestone | Implementation |
| --- | --- |
| 1. Source & preprocess images, boxes, severity labels | `ml/prepare_dataset.py`, `ml/config.py` |
| 2. YOLOv8 detector + severity grading | `ml/train_detector.py`, `ml/train_severity.py`, `shared/inference/vision.js` |
| 3. Repair cost module | `shared/inference/cost.js`, `ml/config.py` (parts/labour tables) |
| 4. Fraud classifier (XGBoost/LightGBM) | `ml/train_fraud.py`, `ml/fraud_features.py`, `shared/inference/fraud.js` |
| 5. React adjuster dashboard, overlays, human-in-the-loop | `client/` (`Queue`, `ClaimDetail`, `PhotoOverlay`, `Insights`, `ModelPage`) |
| 6. FastAPI + Docker, logging, metrics, audit | `ml/service/main.py`, `ml/service/audit.py`, `server/api.js`, `Dockerfile`, `ml/Dockerfile` |
| PostgreSQL persistence | `db/schema.sql`, `server/store-postgres.js` |

## 4. Repository layout

```
client/                 React + Vite adjuster dashboard
  pages/                Login, Queue, NewClaim, ClaimDetail, Insights, AuditPage, ModelPage, Glossary
  components/           PhotoOverlay (boxes + heatmap), Card, Badge, RiskMeter, ContributionBars…
server/                 Express API, auth, store (JSON or PostgreSQL), logger, metrics
shared/inference/       vision · cost · fraud · decision · phash · artifact loader
shared/artifact.js      model artifact contract (thresholds, part prices, fraud coefficients)
ml/                     Python training pipeline + FastAPI inference service
db/schema.sql           PostgreSQL tables (claims, assessments, decisions, audit chain)
tests/api.test.js       end-to-end API tests (node:test)
ml/tests/               pipeline unit tests (pytest)
```

## 5. Running it

```bash
npm install
npm run dev          # Vite dev server + API on :3000
npm run build        # production bundle into dist/
npm start            # serve dist/ + /api on $PORT (0.0.0.0)
```

Optional PostgreSQL: set `DATABASE_URL` and apply `db/schema.sql`; without it the app
persists to `data/store.json`. Without it the app still runs — that is a deliberate
fallback, not a silent failure: the model page reports which store is active.

Training and the inference service: see [`ml/README.md`](ml/README.md).

## 6. API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/auth/login` | email + PIN → session cookie |
| `GET` | `/api/me` | current adjuster + authority limit |
| `GET` | `/api/claims` | queue with assessment status |
| `POST` | `/api/claims` | create claim (metadata + photos) |
| `GET` | `/api/claims/:id` | claim + latest assessment + decision history |
| `POST` | `/api/claims/:id/assess` | run detect → grade → price → screen → decide |
| `POST` | `/api/claims/:id/decision` | approve / override / refer, with reason |
| `GET` | `/api/metrics` | portfolio aggregates for the insights page |
| `GET` | `/api/audit` | audit entries (newest first) |
| `GET` | `/api/audit/verify` | recompute the hash chain → `{ok, valid, …}` |
| `GET` | `/api/model` | artifact: thresholds, part tables, fraud coefficients |

## 7. Glossary — every term in the model, explained

**Assessment** — one run of the pipeline over a claim's photos, stored with its model
version so it can be reproduced.

**Anchor** — a reference box shape YOLO uses as a starting guess; the network predicts
offsets from anchors rather than absolute coordinates.

**Artifact** — the versioned bundle of everything inference needs (thresholds, part
prices, labour rates, fraud coefficients). Retraining writes a new artifact; no code edit.

**Audit chain** — append-only log where each row hashes the previous row's hash. Editing
history is detectable, not just discouraged.

**Auto-approve** — a route for clean, low-value, low-risk claims; still reversible by a
human.

**Betterment** — the portion of a repair that improves the vehicle beyond its prior
condition (e.g. a new panel on a 10-year-old car); the insurer may deduct it.

**Bounding box** — the rectangle `(x1, y1, x2, y2)` around a detected damage region.

**Calibration (ECE)** — expected calibration error: how far predicted probabilities sit
from observed frequencies. "70% severe" should be right about 70% of the time.

**Class activation map** — see Grad-CAM.

**CNN (convolutional neural network)** — a network that slides learned filters over the
image, so it recognises shapes wherever they appear. The severity model is a ResNet-18.

**Confidence** — the model's own probability for a prediction; shown so an adjuster can
weigh weak detections differently.

**dHash (difference hash)** — 64-bit perceptual fingerprint of an image used for
duplicate-photo detection.

**Detector** — the component that answers *where* damage is (boxes), as opposed to the
classifier that answers *how bad* it is.

**Extent** — fraction of a panel's reference area covered by damage; escalates severity.

**False negative / false positive** — a missed fraud (payout leakage) versus a wrongly
flagged honest claim (customer harm). The fraud threshold trades one against the other.

**Fraud probability** — sigmoid of the fraud logit; the chance this claim's *metadata*
pattern resembles confirmed fraud cases.

**Grad-CAM** — gradient-weighted class activation mapping: gradients of the winning class
score with respect to the last conv feature map give channel weights; their weighted sum,
ReLU'd and normalised, is a heatmap of what the network attended to.

**Hamming distance** — number of differing bits between two hashes; used to compare photo
fingerprints.

**Heatmap overlay** — the visual rendering of region attention/saliency on the photo.

**Human-in-the-loop** — a human must confirm or override before a claim is settled; the
model never pays out on its own.

**IoU (intersection over union)** — overlap between two boxes divided by their union;
the standard detection-quality measure, and the basis of mAP.

**Log-odds (logit)** — the score before the sigmoid: `log(p/(1-p))`. Additive, which is
why contributions can be summed honestly.

**mAP50 / mAP50-95** — mean average precision at 50% IoU, and averaged over 50–95% IoU in
steps; the standard detector accuracy metric.

**Minor / moderate / severe** — the three damage grades; they set the labour multiplier,
whether a part is repaired or replaced, and the routing rules.

**Model version** — the artifact identity (e.g. `icv-baseline-1.3.0`) stamped on every
assessment and audit row.

**Override** — a human decision that departs from the machine recommendation; requires a
reason and is recorded as a disagreement for review.

**Panel** — a discrete body part (bonnet, front bumper, door skin…); the unit of pricing.

**Perceptual hash** — see dHash.

**Precision / recall** — of the flagged claims, how many were truly fraudulent (precision);
of the truly fraudulent, how many were caught (recall).

**Probability band** — low / elevated / high fraud risk derived from the probability;
drives the routing policy.

**Region proposal** — a candidate damage area produced by the localiser before grading.

**Repair vs replace** — a policy decision per part: replace when damage exceeds repair
economics (windscreens, lamps, alloy wheels are replace-by-default).

**ResNet-18** — an 18-layer CNN with residual (skip) connections; small enough for CPU
inference, strong enough to fine-tune on a modest dataset.

**ROC-AUC / PR-AUC** — ranking quality of the fraud classifier; PR-AUC is the honest
metric on imbalanced fraud data.

**Saliency** — how much a pixel/cell stands out from the expected appearance of a clean
panel; the baseline localiser's raw signal.

**SHAP** — Shapley additive explanations: game-theoretic per-feature credit for one
prediction, with the property that contributions sum to the output minus the baseline.

**Sigmoid** — `1/(1+e^-x)`, maps any logit to 0..1.

**SIU** — Special Investigations Unit; receives high-risk referrals.

**Stratified split** — train/validation split that keeps the severity class mix in both
parts, so rare "severe" cases appear in validation.

**Threshold** — the cut-off that turns a continuous score into a grade, band or route.

**Underwriting / authority limit** — the maximum estimate an adjuster may approve alone;
above it the claim escalates to a senior adjuster.

**YOLO** — "You Only Look Once": a single-pass detector that predicts boxes and classes
together, fast enough for intake-time inference.

**XGBoost / LightGBM** — gradient-boosted decision tree libraries; the fraud classifier.
Strong on tabular data and explainable via SHAP.

## 8. Tests

```bash
npm test                      # 7 end-to-end API tests (auth, assess, decide, audit chain, metrics)
python3 -m pytest ml/tests -q # 16 pipeline tests (labels, fraud maths, audit chain, artifact merge)
```

## 9. Honest limitations

- The **deployed runtime is a deterministic baseline** (saliency localiser + rule-based
  severity + linear fraud surrogate). It is fully functional and explainable, but it is
  not trained on the Kaggle dataset. The Python pipeline in `ml/` trains the real
  YOLOv8 / ResNet-18 / XGBoost models; exporting its artifact swaps them in.
- The pipeline's training scripts need the dataset and GPU/CPU time; they are not run at
  build time, and checkpoints are git-ignored.
- Cost tables and labour rates are UK-style illustrative figures, not a real insurer's
  schedule.
- The demo accounts are seeded credentials for evaluation, not production identity
  management.
