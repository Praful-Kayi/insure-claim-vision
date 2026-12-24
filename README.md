# InsureClaim Vision

**Motor claims damage assessment, fraud screening and adjuster decision platform.**

InsureClaim Vision turns motor-insurance claim photos into an explainable assessment:
a vehicle-only photo gate, damage localisation and severity grading, an itemised
repair-cost estimate in **Indian Rupees (INR)**, a fraud-risk score with exact
per-feature contributions, a routing recommendation, and a human adjuster workbench.
Every action — machine assessment or human decision — is recorded in a
tamper-evident audit chain.

- **Live demo (AppJet hosting):** <https://pnq6hcm73p.dev.onappjet.com>
- **Primary stack:** React + Vite, Node.js + Express, shared JS inference runtime,
  Python + PyTorch/Ultralytics/scikit-learn/XGBoost/LightGBM/SHAP, FastAPI, PostgreSQL
- **Currency:** INR (₹), including parts, labour, GST, excess and authority limits

> **Demo accounts** (seeded for evaluation only)

| Email | PIN | Role | Team / authority |
| --- | --- | --- | --- |
| `adjuster@insureclaim.io` | `4242` | Adjuster — Maya Okafor | Motor Fast Track; may act on any claim (below-authority decisions are flagged) |
| `senior@insureclaim.io` | `5151` | Senior adjuster — Daniel Reyes | Motor Complex; senior-referral authority |
| `siu@insureclaim.io` | `7373` | SIU investigator — Priya Nair | Special Investigations; SIU referrals |

---

## Table of contents

1. [The problem and the solution](#1-the-problem-and-the-solution)
2. [Feature overview](#2-feature-overview)
3. [End-to-end workflow](#3-end-to-end-workflow)
4. [How the model works, stage by stage](#4-how-the-model-works-stage-by-stage)
5. [The adjuster dashboard](#5-the-adjuster-dashboard)
6. [Architecture and repository layout](#6-architecture-and-repository-layout)
7. [File-by-file guide](#7-file-by-file-guide)
8. [Datasets and sample files](#8-datasets-and-sample-files)
9. [Python ML pipeline](#9-python-ml-pipeline)
10. [FastAPI inference service](#10-fastapi-inference-service)
11. [Repair-cost model (INR)](#11-repair-cost-model-inr)
12. [Fraud-screening model](#12-fraud-screening-model)
13. [Decision policy and human-in-the-loop](#13-decision-policy-and-human-in-the-loop)
14. [API reference](#14-api-reference)
15. [Database and persistence](#15-database-and-persistence)
16. [Configuration](#16-configuration)
17. [Running locally](#17-running-locally)
18. [Docker deployment](#18-docker-deployment)
19. [Tests and verification](#19-tests-and-verification)
20. [Milestone map](#20-milestone-map)
21. [Glossary — every term explained](#21-glossary--every-term-explained)
22. [Limitations, security notes and honest caveats](#22-limitations-security-notes-and-honest-caveats)

---

## 1. The problem and the solution

Insurers still inspect many motor claims manually. That is slow, inconsistent between
adjusters, and lets inflated or fraudulent claims slip through — delaying honest
customers and increasing leakage.

InsureClaim Vision compresses that process into a single auditable workflow:

1. **Read the photo** — accept only a photo that looks like a car or a damaged car part,
   reject selfies, documents, scenery and blank images.
2. **Find and grade damage** — draw bounding boxes around damaged regions, assign the
   affected part (bonnet, bumper, door, lamp…), and grade each region
   **minor / moderate / severe** with a heatmap showing where the evidence sits.
3. **Price the repair** — map detections to a parts catalogue plus labour, paint,
   materials, betterment, diagnostics, sundries and 18% GST in INR.
4. **Screen for fraud** — score 12 claim-metadata features and show exactly how each
   one moved the score up or down.
5. **Recommend a route** — straight-through eligible, adjuster review, senior review
   or SIU referral.
6. **Keep a human in charge** — any signed-in adjuster can approve, override the price,
   refer for investigation or reject the claim; the machine never pays a claim on its
   own.
7. **Prove what happened** — every claim, assessment, decision and profile change is
   written to an append-only hash-chained audit trail.

The web application ships with a deterministic, explainable **baseline runtime** so a
fresh clone is fully usable without model checkpoints. The `ml/` pipeline contains the
training code for YOLOv8, ResNet-18, XGBoost/LightGBM, SHAP and Grad-CAM, plus a
FastAPI service that serves those trained checkpoints when present.

---

## 2. Feature overview

### What works in the web application

- **Vehicle-only photo gate** (`vehicle-gate-2.0.0`) — validates uploads before
  assessment. It accepts real-style car photos and close-ups of damaged body panels,
  including white cars on overcast backgrounds, night-time flash photos and workshop
  close-ups. It rejects documents, selfies, landscapes, blank frames and images with a
  side shorter than 160 px, returning a human-readable reason and feature summary.
- **Damaged-area highlight** — once the photo passes the gate, the preview dims the
  rest of the frame and highlights the detected damaged regions with boxes, part labels,
  severity and a heatmap.
- **Demo assessment on any accepted vehicle photo** — the adjuster can run an
  assessment on seeded claims or on any uploaded car/damaged-car-part photo, as requested
  for the demo workflow.
- **Four human decisions** — `approve`, `override` (change the approved amount),
  `refer` (send for investigation) and `reject`. Reasons are captured and stored.
- **Adjuster profile editing** — name, title, phone, team and email can be edited from
  `/profile`, and the login PIN can be rotated by confirming the current PIN.
- **No Glossary or Model & Threshold dashboard pages** — those pages were intentionally
  removed from the UI per earlier feedback. This README is the single reference for all
  terms, thresholds and model details.
- **Portfolio insights** — queue counts, status distribution, routing mix, cost totals
  and audit results.
- **Audit trail** — filterable event log plus a “verify chain” action.
- **PostgreSQL or JSON storage** — PostgreSQL when `DATABASE_URL` is set; otherwise a
  local JSON file for zero-setup demos.

---

## 3. End-to-end workflow

```text
claimant / repairer photo + claim metadata
                    │
                    ▼
[1] INTAKE
    New claim form → policyholder, policy number, vehicle, incident time/location,
    claimed amount (₹), repairer, view, notes, optional photo
                    │
                    ▼
[2] PHOTO GATE + PERCEPTUAL HASH
    decode image → validate vehicle photo (>160 px, vehicle cues, not skin/document/
    scenery/blank) → accept or reject with reason
    accepted photo → compute 64-bit average hash (aHash) → duplicate check by Hamming
    distance against other claims → highlight damaged region in preview
                    │
                    ▼
[3] DETECT
    saliency-grid baseline: extract 8×8 px cells → luminance, edge energy, texture,
    chroma, rust features → robust z-scores → threshold mask → connected components →
    merge nearby cells → up to 8 region proposals with bounding boxes + confidence
    (trained path: YOLOv8 detector)
                    │
                    ▼
[4] ASSIGN PART + GRADE SEVERITY
    view-conditioned part anchors (front / rear / side) → nearest part by Gaussian
    proximity → score peak, area extent and roughness → minor / moderate / severe
    thresholds (moderate ≥ 0.40, severe ≥ 0.66) → region heatmap
                    │
                    ▼
[5] PRICE (INR)
    part catalogue × severity factor + labour hours × rate + paint + materials +
    sundries + diagnostics − betterment + GST 18% → itemised total, confidence band,
    excess, net settlement, repair-to-value ratio
                    │
                    ▼
[6] FRAUD SCREEN
    12 metadata features → standardise → additive log-odds model →
    sigmoid(probability) → ranked exact contributions → red flags → risk band
                    │
                    ▼
[7] POLICY RECOMMENDATION
    SIU referral / senior review / adjuster review / straight-through eligible,
    with explicit reasons, blocking issues and recommended amount
                    │
                    ▼
[8] HUMAN ADJUSTER
    inspect overlay + heatmap + line items + contributions → approve / override /
    refer / reject with a written reason → authority override flagged if below the
    recommended authority level
                    │
                    ▼
[9] AUDIT
    append-only hash chain: claim created, photo gate result, assessment run, decision
    made, profile changes → chain can be verified from the dashboard or API
```

### User journey in the dashboard

1. **Sign in** at `/` with a demo email and PIN.
2. **Open Claims queue** (`/`) to see seeded and newly created claims, filter by status
   and search by reference, insured name or registration.
3. **Create a new claim** (`/claims/new`) or open an existing claim and run the demo
   assessment on its generated vehicle image.
4. **Upload a photo**: the client sends it to `POST /api/photo/validate`; a rejected
   image shows the gate's reason and cannot be assessed. An accepted photo is previewed
   with the damaged area highlighted.
5. **Run assessment**: `POST /api/claims/:id/assess` returns bounding boxes, heatmap,
   grades, itemised INR estimate, fraud probability with contributions, red flags and
   a routing recommendation. A non-vehicle upload returns `422` and stores nothing.
6. **Review the evidence** on the claim detail page: photo overlay (highlight, heatmap,
   boxes), part-level repair lines, cost breakdown, fraud bars and recommendation.
7. **Record a decision**: approve the recommendation, override the amount, refer to SIU
   or reject. Override/ref/reject require a reason; below-authority sign-off is allowed
   but flagged as an authority override for audit.
8. **Edit profile** at `/profile` or rotate PIN.
9. **Check the audit trail** at `/audit` and verify the hash chain.
10. **Review portfolio insights** at `/insights`.

---

## 4. How the model works, stage by stage

### 4.1 Photo gate (what images are accepted)

The gate is deterministic and runs in `shared/inference/vehicle.js`. It does not use a
trained classifier; it computes measurable image cues directly from decoded pixel data:

- minimum image dimensions (`MIN_SIDE = 160`) so tiny or corrupted thumbnails are rejected;
- skin-tone / face-region evidence to reject selfies and people photos;
- document-like high-contrast text and page-background patterns to reject photographed
  pages and screenshots;
- scenery and blank-frame checks (flat luminance, low edge diversity);
- vehicle/bodywork cues such as broad smooth painted surfaces, glass reflections,
  horizon/asphalt context and localised panel scratches or dents;
- a combined `score` checked against a deliberately low threshold (`0.30`).

The result has the shape:

```js
{
  accepted: true | false,
  score: 0.82,
  threshold: 0.30,
  gateVersion: 'vehicle-gate-2.0.0',
  reasons: [{ code, label, detail }],
  features: { ...numeric measurements... },
  summary: 'human-readable explanation'
}
```

`POST /api/photo/validate` exposes the validator to the client. `POST
/api/claims/:id/assess` runs it again server-side and returns `422` with the reasons if
the image is not a vehicle photo, so the gate cannot be bypassed by calling the API
directly.

### 4.2 Perceptual duplicate detection

`shared/inference/phash.js` computes a **64-bit average hash** (`averageHash`) of the
accepted photo: it reduces the image to an 8×8 luminance grid, compares each cell with
the average luminance to produce one bit per cell, and compares two hashes with
**Hamming distance** (number of differing bits). `isDuplicate(a, b, tolerance = 6)`
flags likely recycled photos. The duplicate signal becomes the `duplicatePhoto` fraud
feature and also increments photo history on related claims.

### 4.3 Damage localisation (`shared/inference/vision.js`)

The shipped baseline is an interpretable saliency-grid localiser:

1. **Cell extraction** — the image is divided into 8×8-pixel cells. For each cell the
   runtime records brightness, edge energy, texture roughness, chroma spread and a
   rust-colour cue.
2. **Robust scoring** — cell features are normalised with robust z-scores
   (median/MAD-based) so outliers are not hidden by a few bright pixels. Weighted
   signals (`edge 0.30`, `texture 0.30`, `tone 0.22`, `chroma 0.10`, `rust 0.08`)
   produce an anomaly score per cell.
3. **Thresholding and smoothing** — cells above the adaptive threshold
   (`thresholdSigma = 1.1`, `thresholdFloor = 0.30`) are seeds; the grid is lightly
   smoothed and masks are cleaned.
4. **Connected components** — neighbouring seed cells are grouped; components with at
   least `minRegionCells = 3` are kept, and nearby components within `mergeGapCells = 1`
   are merged. At most `maxRegions = 8` proposals survive.
5. **Bounding boxes** — each region becomes a normalised rectangle `(x1, y1, x2, y2)`
   in `[0,1]` coordinates, with a peak anomaly score and confidence.
6. **Part assignment** — each box centre is matched to a view-conditioned part prior
   (front, rear or side view) using Gaussian proximity to normalised part anchors. The
   prior knows where a bonnet, bumper, door, lamp, mirror, sill, roof, glass or wheel is
   likely to sit in a typical claim photo.
7. **Heatmap** — the normalised cell scores are returned as `{cols, rows, values}` and
   rendered as a translucent canvas overlay so the adjuster sees *where* the evidence
   sits.

The trained path in `ml/train_detector.py` fine-tunes **YOLOv8n** to predict part and
damage classes from labelled boxes. The FastAPI service loads `artifacts/detector.pt`
when present and returns real detector boxes. The Node runtime stays on the baseline
unless a trained detector pipeline is connected.

### 4.4 Severity grading

Each damage region gets a severity score from three weighted factors:

```text
severity_score = 0.50 × peak anomaly
               + 0.30 × area extent
               + 0.20 × roughness
```

`area extent` is the region area relative to the `referenceAreaFraction = 0.12`
reference area, clamped to `[0,1]`. The score is banded by the thresholds that travel
in the artifact:

- **minor**: score below `0.40`
- **moderate**: score ≥ `0.40` and below `0.66`
- **severe**: score ≥ `0.66`

The claim's `overallSeverity` is the worst region grade. Each assessment stores the
thresholds and factor scores that produced the grade, so an adjuster can see why a
region was graded as it was.

The trained path in `ml/train_severity.py` fine-tunes a **ResNet-18** classifier on
graded damage crops to predict `minor / moderate / severe`. The PyTorch training
pipeline also computes accuracy, macro-F1, expected calibration error (ECE), a
confusion matrix and **Grad-CAM** heatmap samples. The baseline runtime's heatmap is a
saliency-grid overlay, not true gradient-based Grad-CAM; Grad-CAM is produced by the
trained model pipeline (`ml/gradcam.py`, `/v1/severity`).

### 4.5 Quality and confidence

Image quality is assessed from cell statistics (blur/flatness, exposure, contrast).
Low-quality images still produce an assessment, but the decision stage can add a
“low vision confidence” reason and the claim displays confidence bands around the
estimate. Confidence is shown rather than hidden so adjusters can discount weak
detections.

---

## 5. The adjuster dashboard

The React client is a single-page app with client-side routing (no router dependency):
`window.location.pathname` is matched in `client/App.jsx`.

| Route | Page | What it does |
| --- | --- | --- |
| `/` | `Login` / `Queue` | Sign-in form when unauthenticated; otherwise the claims queue with status filters, search, counts, claimed vs assessed amounts, fraud score and route badges |
| `/claims/new` | `NewClaim` | Create a claim: policyholder, policy, vehicle, incident, claimed amount in ₹, repairer, location, channel, view, notes, optional photo upload and live gate validation |
| `/claims/:id` | `ClaimDetail` | Claim header, photo overlay (highlight, heatmap, boxes), severity badges, itemised repair estimate, fraud contribution bars and red flags, recommendation reasons, approve/override/refer/reject panel with amount, reason and authority warnings, decision history and claim audit |
| `/insights` | `Insights` | Portfolio aggregates: claim/status counts, routing mix, assessed totals, cost bands, fraud distribution, recent high-risk claims |
| `/audit` | `AuditPage` | Audit events with action filter, claim filter, chain status and a “verify chain” button |
| `/profile` | `Profile` | View and edit adjuster profile (name, title, phone, team, email) and rotate PIN with current-PIN confirmation |

`client/components/PhotoOverlay.jsx` renders three modes on the same accepted photo:

- **highlight** — dims the background outside accepted damage regions so the damaged
  part stands out immediately after the model accepts the image;
- **heatmap** — draws the Grad-CAM-style attention grid as a translucent colour ramp;
- **boxes** — draws bounding boxes with part, severity and confidence labels.

`client/components/ui.jsx` contains shared cards, badges, risk meters, progress bars
and other UI primitives. `client/lib/image.js` creates the deterministic demo photos
and prepares uploaded images for upload; `client/lib/format.js` formats INR amounts
with Indian lakh/crore grouping and dates; `client/lib/api.js` wraps `fetch` calls
with credentials.

---

## 6. Architecture and repository layout

```text
Browser
  React + Vite (client/)
        │  /api JSON + session cookie (icv_session)
        ▼
Node.js + Express API (server/)
  ├── auth.js       scrypt PIN hashes, HMAC-signed HttpOnly cookie sessions, role authority
  ├── api.js        routes, validation, photo gate, assessment orchestration, decisions, audit
  ├── index.js      static dist/ serving, JSON body limits, logging, server bootstrap
  ├── store.js      JSON file store + history helpers (fallback)
  ├── store-postgres.js  PostgreSQL driver
  ├── seed.js       five demo claims
  └── logger.js     structured JSON logs
        │
        ├── shared/inference/  pure JS inference runtime
        │     ├── vehicle.js  photo gate
        │     ├── phash.js    average hash + duplicate check
        │     ├── vision.js   saliency localiser, part prior, severity, quality
        │     ├── cost.js     INR repair estimate
        │     ├── fraud.js    12-feature additive fraud model + red flags
        │     ├── decision.js routing policy
        │     └── index.js    runAssessment(), summarizeAssessment()
        │
        ├── shared/artifact.js  versioned model/cost/fraud/policy artifact
        └── shared/money.js     INR money formatting

PostgreSQL (optional; DATABASE_URL)     JSON store (fallback; data/store.json)

Python ML pipeline (ml/) — separate training and inference service
  prepare_dataset.py → train_detector.py → train_severity.py → train_fraud.py
  gradcam.py · fraud_features.py · export_artifact.py · service/ (FastAPI + audit)
```

### Repository tree

```text
.
├── README.md                     ← this document
├── package.json                  scripts, Node >=22, Express/React/Vite dependencies
├── package-lock.json             reproducible npm lockfile
├── vite.config.js                Vite React build, dev proxy /api → 127.0.0.1:3000
├── index.html                    SPA shell
├── Dockerfile                    production web image (node:26-alpine, multi-stage)
├── .gitignore
├── client/
│   ├── main.jsx                  React entry
│   ├── App.jsx                   auth gate, routing, navigation shell
│   ├── styles.css                dashboard styling (desktop and mobile)
│   ├── components/
│   │   ├── PhotoOverlay.jsx      highlight, heatmap, bounding boxes on canvas/image
│   │   └── ui.jsx                shared cards, badges, risk meter, bars
│   ├── lib/
│   │   ├── api.js                fetch wrapper for /api endpoints
│   │   ├── format.js             INR formatting (en-IN) and dates
│   │   └── image.js              demo photo generator + upload decoding/encoding
│   └── pages/
│       ├── Login.jsx             demo account selector, email + PIN login
│       ├── Queue.jsx             claims queue with filters/search
│       ├── NewClaim.jsx          claim intake form + photo gate preview
│       ├── ClaimDetail.jsx       assessment, overlays, estimate, fraud, decisions, history
│       ├── Insights.jsx          portfolio metrics and charts
│       ├── AuditPage.jsx         audit event table + chain verification
│       └── Profile.jsx           editable adjuster profile + PIN rotation
├── server/
│   ├── index.js                  Express app, static serving, body limits, listen
│   ├── api.js                    REST API and orchestration
│   ├── auth.js                   demo users, scrypt PINs, HMAC sessions, authority map
│   ├── logger.js                 structured logger
│   ├── seed.js                   seeded claims and audit records
│   ├── store.js                  JSON store, history derivation, factory
│   └── store-postgres.js         PostgreSQL store implementation
├── shared/
│   ├── artifact.js               model artifact v1.3.0 (INR/INR policy thresholds)
│   ├── money.js                  currency constants and Intl INR formatting
│   └── inference/
│       ├── index.js              runAssessment() pipeline
│       ├── vehicle.js            vehicle-photo gate
│       ├── phash.js              average hash + Hamming distance duplicate check
│       ├── vision.js             damage localiser/severity/heatmap
│       ├── cost.js              repair cost estimation in INR
│       ├── fraud.js              fraud screening + exact contributions + red flags
│       └── decision.js           routing policy + recommended amount
├── db/
│   └── schema.sql                PostgreSQL tables, indexes, views
├── ml/
│   ├── README.md                 focused Python pipeline notes
│   ├── requirements.txt          pinned Python dependencies
│   ├── config.py                 paths, classes, thresholds, training hyperparameters
│   ├── prepare_dataset.py        COCO/CSV → YOLO labels + severity manifests
│   ├── train_detector.py         YOLOv8n fine-tune
│   ├── train_severity.py         ResNet-18 + Grad-CAM + ECE
│   ├── train_fraud.py            XGBoost/LightGBM + SHAP + linear surrogate
│   ├── fraud_features.py         pure-Python feature builder and scoring helpers
│   ├── gradcam.py                Grad-CAM implementation and PNG overlay
│   ├── export_artifact.py        merge run metrics into artifact JSON
│   ├── service/
│   │   ├── main.py               FastAPI inference service
│   │   └── audit.py              PostgreSQL hash-chained audit log
│   ├── tests/
│   │   └── test_pipeline.py      pytest pipeline unit tests
│   └── Dockerfile                self-hosted CPU inference service image
├── tests/
│   ├── api.test.js               end-to-end API tests (node:test)
│   ├── vehicle-gate.test.js      photo-gate acceptance/rejection tests
│   └── fixtures/
│       └── photo-frames.js       synthetic pixel frames for gate tests
└── scripts/
    └── inspect-photo-gate.mjs    prints gate features/scores for tuning
```

> Runtime data such as `data/store.json`, model checkpoints under `artifacts/` and
> Python caches are intentionally not part of the source tree.

---

## 7. File-by-file guide

### Frontend (`client/`)

- **`client/App.jsx`** — session bootstrap (`GET /api/me`), login/logout, navigation
  items (Claims queue, New claim, Portfolio insights, Audit trail, My profile) and
  route switching. Shows the queue badge and signed-in adjuster.
- **`client/pages/Login.jsx`** — email + PIN form with demo-account quick fill and error
  messages.
- **`client/pages/Queue.jsx`** — fetches `/api/claims`, shows cards/table with reference,
  policyholder, vehicle, status, claimed amount (₹), latest route, fraud score, severity
  and quick navigation; filters by status and free-text search.
- **`client/pages/NewClaim.jsx`** — controlled form with validation, view selector,
  photo picker/camera-friendly file input, live `POST /api/photo/validate`, selected
  photo preview with damage highlight, then `POST /api/claims` and redirect to detail.
- **`client/pages/ClaimDetail.jsx`** — loads `/api/claims/:id`; runs
  `POST /api/claims/:id/assess`; renders `PhotoOverlay`; shows itemised cost estimate
  with subtotal, betterment, GST, excess, settlement and confidence range; fraud
  contribution bars; red flags; policy recommendation; decision form with action,
  approved amount, reason; decision history; per-claim audit; authority warnings.
- **`client/pages/Insights.jsx`** — calls `/api/metrics` and displays portfolio metrics
  (status mix, route distribution, total assessed/claimed values, fraud/cost bands,
  recent claims).
- **`client/pages/AuditPage.jsx`** — calls `/api/audit` and `/api/audit/verify`; lists
  events newest-first and shows chain valid/invalid state.
- **`client/pages/Profile.jsx`** — loads `/api/me`; `PATCH /api/me` for editable fields;
  `POST /api/me/pin` to rotate PIN with current-PIN check.
- **`client/components/PhotoOverlay.jsx`** — image/canvas overlay: dim outside accepted
  damage regions (`highlight`), draw attention heatmap, draw part/severity bounding
  boxes and labels.
- **`client/components/ui.jsx`** — reusable UI components (`Card`, `Badge`,
  `RiskMeter`, `ContributionBars`, etc.).
- **`client/lib/api.js`** — JSON fetch helper with `credentials: 'include'`, error
  normalisation and response parsing.
- **`client/lib/format.js`** — INR formatter using `Intl.NumberFormat('en-IN')`,
  percentage and date helpers.
- **`client/lib/image.js`** — deterministic synthetic demo car photos per view and
  file-to-data-URL helpers for uploads.
- **`client/styles.css`** — responsive layout, cards, tables, colour tokens, overlay
  styling.

### Backend (`server/`)

- **`server/index.js`** — creates the Express app, attaches `/api`, parses JSON with a
  body limit, serves built `dist/` and SPA fallback on non-API paths, binds
  `0.0.0.0:$PORT`.
- **`server/api.js`** — all REST routes, validation helpers, photo decode, photo gate
  invocation, assessment orchestration (`runAssessment` with claim history), decision
  rules, audit writing, metrics aggregation and `/api/health`.
- **`server/auth.js`** — demo users (`DEMO_USERS`), `hashPin`/`verifyPin` (scrypt with
  random salt), HMAC-signed session token, `icv_session` cookie (HttpOnly, SameSite=Lax),
  `requireUser` middleware, authority map, `canHandleRoute`.
- **`server/store.js`** — factory choosing PostgreSQL or JSON; `JsonStore` with
  claims/assessments/decisions/audit/users/counters collections; `claimHistory()` for
  repeat-policy, repairer-share, prior-flag and duplicate-photo features; file
  persistence; seed hook.
- **`server/store-postgres.js`** — `PostgresStore` using `pg` pool and `init()` schema
  bootstrap; stores typed columns plus JSONB documents.
- **`server/seed.js`** — creates five demo claims across vehicles, views, amounts and
  fraud characteristics if the store is empty.
- **`server/logger.js`** — structured JSON logs with level filtering (`LOG_LEVEL`).

### Shared inference (`shared/`)

- **`shared/artifact.js`** — complete runtime artifact v1.3.0 (`icv-baseline-1.3.0`):
  detector settings, part catalogue and view anchors, INR cost rates/tax/betterment/
  excess, fraud coefficients/means/scales/bands, and policy thresholds.
- **`shared/money.js`** — `CURRENCY = 'INR'`, `formatMoney()` with Intl `en-IN`.
- **`shared/inference/index.js`** — `runAssessment({claim, image, history, artifact, view})`
  composes vision → cost → fraud → decision into one immutable assessment object, and
  `summarizeAssessment()` for compact display.
- **`shared/inference/vehicle.js`** — `validateVehiclePhoto(image, options)` and
  `NotVehiclePhotoError`; pixel-level gate features and gate version.
- **`shared/inference/phash.js`** — `averageHash`, `hammingDistance`, `isDuplicate`.
- **`shared/inference/vision.js`** — `extractCells`, `scoreCells`, `smoothGrid`,
  `labelComponents`, `mergeComponents`, `assignPart`, `gradeSeverity`,
  `analyzeDamage`, `assessQuality`.
- **`shared/inference/cost.js`** — `groupByPart`, `priceRegion`,
  `vehicleAgeFromClaim`, `computeBetterment`, `estimateRepair`, `costBand`,
  `costShares`.
- **`shared/inference/fraud.js`** — `deriveFeatures`, `screenFraud`,
  `evaluateRedFlags`, `buildNarrative`, `verifyLocalAccuracy`, `haversineKm`,
  `sigmoid`.
- **`shared/inference/decision.js`** — `decide()` routing recommendation, reasons,
  blocking issues, recommended amount and policy snapshot.

### Database (`db/`)

- **`db/schema.sql`** — creates `adjusters`, `claims`, `assessments`, `decisions`,
  `audit_events`, `counters`, indexes, and reporting views for cost items, fraud
  contributions and adjuster performance.

### Python ML pipeline (`ml/`)

- **`ml/config.py`** — paths (`data/`, `artifacts/`), detection classes, severity
  classes, thresholds, and training hyperparameters for detector/severity/fraud.
- **`ml/prepare_dataset.py`** — converts COCO JSON or flat CSV annotations into YOLO
  format (`clamp_box`, `box_to_yolo`, `yolo_to_box`, `area_fraction`, `iou`,
  `grade_record`, `split_records`, `write_dataset`); deterministic splits; writes
  `dataset.yaml`, label files and severity manifests.
- **`ml/train_detector.py`** — YOLOv8n fine-tune on prepared dataset; saves
  `detector.pt` and `detector_metrics.json` (mAP50, mAP50-95, precision, recall).
- **`ml/train_severity.py`** — ResNet-18 severity classifier on crops with class
  weights, AdamW, cosine schedule; saves `severity.pt`, metrics, confusion matrix, ECE
  and Grad-CAM PNG samples.
- **`ml/train_fraud.py`** — feature matrix from `build_features`; XGBoost (default) or
  LightGBM classifier; ROC-AUC, PR-AUC, Brier; SHAP ranking and summary plot; calibrated
  linear surrogate for dashboard contributions; saves booster, explainer and metrics.
- **`ml/fraud_features.py`** — pure-Python 12-feature builder, standardisation,
  contribution decomposition and probability mapping; used by tests without heavy
  dependencies.
- **`ml/gradcam.py`** — `GradCAM` hooks on the last convolution layer, activation/
  gradient capture, ReLU-weighted heatmap, downsample and overlay PNG.
- **`ml/export_artifact.py`** — loads `shared/artifact.js` via Node, merges detector/
  severity/fraud metrics and surrogate into a JSON artifact (`--version`, `--out`).
- **`ml/service/main.py`** — FastAPI inference service with lazy model loading, request
  validation, endpoints `/health`, `/v1/detect`, `/v1/severity`, `/v1/fraud`,
  `/v1/assess`, `/metrics`; structured logs and audit writes.
- **`ml/service/audit.py`** — PostgreSQL audit wrapper with hash chain and verification.
- **`ml/tests/test_pipeline.py`** — pipeline unit tests (geometry, labels, fraud maths,
  hash chain, artifact merge).

### Tests and tools (`tests/`, `scripts/`)

- **`tests/api.test.js`** — end-to-end Node tests exercising auth, claims, assessment,
  photo rejection, authority/decisions, profile edit, PIN rotation, audit verify and
  metrics.
- **`tests/vehicle-gate.test.js`** — gate fixtures for car/panel acceptance and
  document/selfie/landscape/blank/tiny rejection.
- **`tests/fixtures/photo-frames.js`** — synthetic image fixtures used in tests and
  tuning utility.
- **`scripts/inspect-photo-gate.mjs`** — developer tuning helper printing each fixture's
  gate decision, score and measurements.

---

## 8. Datasets and sample files

### Official dataset

The project brief specifies the **Kaggle Car Damage Detection & Severity Dataset**.
Dataset files are not committed to this repository; place them under `data/raw/` using
the layout expected by `ml/prepare_dataset.py`:

```text
data/raw/
  annotations.json              # COCO: images[] + annotations[] with bbox + category
  images/*.jpg                  # claim/damage photos
  (or a flat CSV annotation file supported by prepare_dataset)
data/processed/                 # generated by prepare_dataset.py
  dataset.yaml                  # Ultralytics dataset config (nc, names, train/val paths)
  labels/{train,val}/*.txt      # class cx cy w h, normalised 0..1
  severity_{train,val}.csv      # file_name, severity, regions
  images/{train,val}/           # copied/symlinked frames
artifacts/                      # generated checkpoints + metrics (git-ignored)
  detector.pt
  detector_metrics.json
  severity.pt
  severity_metrics.json
  gradcam_samples/*.png
  fraud.json
  fraud_explainer.json
  fraud_metrics.json
  shap_summary.png
```

### Sample/demo files in the repository

- **Seeded claims**: `server/seed.js` seeds five varied claims (clean low-value,
  overnight high-value, repeat-policy, repeat-repairer, third-party contact cases) with
  no pre-baked assessment. Running the assessment on a demo photo creates the machine
  output honestly at runtime.
- **Demo photos**: `client/lib/image.js` generates deterministic vehicle images for
  front/rear/side demo claims so the workflow can be exercised without external files.
- **Gate fixtures**: `tests/fixtures/photo-frames.js` generates synthetic pixel frames
  (car outdoors with sky/asphalt/grain, white car on overcast sky, dented panel close-up,
  night flash, painted panel, document page, selfie, landscape, flat wall) used for
  deterministic tests. They are test fixtures, not Kaggle dataset samples.

### Training data contracts

- **Detector/severity manifest**: COCO JSON or flat CSV annotations with bounding boxes
  and damage/part categories; `prepare_dataset.py` normalises boxes, grades records
  using damage class + extent, splits deterministically with stratification and writes
  YOLO labels plus severity manifests.
- **Fraud training CSV**: one row per historical claim with raw claim fields consumed by
  `ml.fraud_features.build_features` and a binary `fraud_confirmed` label (1 =
  investigated and upheld fraud, 0 = paid as claimed). The 12 derived feature keys are
  listed in section 12.

---

## 9. Python ML pipeline

### 9.1 Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r ml/requirements.txt
```

CPU-only works by default. For GPU training, install PyTorch from the appropriate CUDA
index before installing the remaining requirements. The pipeline uses Python 3.12 in
the inference Docker image; tests that exercise pure-Python helpers need only pytest.

Key libraries: PyTorch, torchvision (ResNet-18), Ultralytics (YOLOv8), scikit-learn,
XGBoost, LightGBM, SHAP, pandas, NumPy, matplotlib, Pillow, FastAPI, Uvicorn,
psycopg/psycopg-pool.

### 9.2 Run the pipeline

```bash
# 1. Dataset: COCO JSON or CSV → YOLO labels + severity manifests
python -m ml.prepare_dataset \
  --images data/raw/images \
  --annotations data/raw/annotations.json \
  --format coco \
  --out data/processed

# 2. Detector: vehicle parts + damage types (YOLOv8n fine-tune)
python -m ml.train_detector --data data/processed/dataset.yaml

# 3. Severity: minor / moderate / severe (ResNet-18) + Grad-CAM evidence
python -m ml.train_severity --data data/processed

# 4. Fraud: gradient-boosted trees + SHAP attribution + linear surrogate
python -m ml.train_fraud --claims data/claims.csv

# 5. Export: merge run metrics into the runtime artifact contract
python -m ml.export_artifact --version 2.0.0 --out shared/artifact.generated.json
```

`ml.export_artifact` reads `shared/artifact.js`, preserves its baseline sections and
overlays trained detector/severity/fraud metrics and surrogate coefficients, writing
`shared/artifact.generated.json`. The web runtime currently imports the static
`ARTIFACT` from `shared/artifact.js`; copy the relevant generated sections into that
file (or wire your own loader) to change the dashboard's thresholds/coefficients. The
actual trained YOLO/ResNet scoring is served by the FastAPI service below.

Checkpoints and generated files under `artifacts/` are intentionally git-ignored
because they are large and reproducible from the scripts.

### 9.3 Model metrics

- **Detector**: mAP50, mAP50-95, precision and recall from Ultralytics validation.
- **Severity**: accuracy, macro-F1, confusion matrix and expected calibration error
  (ECE). ECE checks whether predicted probabilities match observed frequencies.
- **Fraud**: ROC-AUC, PR-AUC (more informative under class imbalance), Brier score
  (probability calibration), base rate, row/positive counts, SHAP global ranking and
  surrogate fidelity note. A linear logistic surrogate is fitted on the same
  standardised features so the dashboard's additive bars sum exactly to a probability;
  the tree ensemble remains the scorer of record in training.

---

## 10. FastAPI inference service

`ml/service/main.py` is a standalone HTTP inference service for trained checkpoints.

```bash
uvicorn ml.service.main:app --host 0.0.0.0 --port 8000
```

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Reports which checkpoints loaded; `missing[]` names absent artifacts |
| `POST` | `/v1/detect` | `{image_base64}` → YOLOv8 part/damage boxes + confidences |
| `POST` | `/v1/severity` | `{image_base64}` → grade, class probabilities, Grad-CAM heatmap grid |
| `POST` | `/v1/fraud` | `{claim, model_estimate}` → fraud probability + ranked contributions |
| `POST` | `/v1/assess` | Full detect → grade → price → fraud pipeline; writes an audit record when configured |
| `GET` | `/metrics` | Prometheus text metrics (request counts/latencies) |

The service loads `artifacts/detector.pt`, `artifacts/severity.pt` and fraud files
lazily. If a checkpoint is missing it returns `503` for that stage and `/health` lists
the missing file instead of inventing a prediction. It uses structured logging and
`ml/service/audit.py` to append hash-chained decision audit rows to PostgreSQL when
`DATABASE_URL` is available.

---

## 11. Repair-cost model (INR)

Every amount is in Indian rupees and formatted using Indian digit grouping
(`₹1,23,456`). The artifact is calibrated as a demo schedule: values were converted
from an original GBP baseline at ₹105 = £1 and rounded to the nearest ₹500, with
Indian **GST at 18%**. These are illustrative figures, not a real insurer's approved
repair schedule.

### 11.1 Part catalogue and view prior

`shared/artifact.js` defines view-conditioned anchors for `front`, `rear` and `side`
views and a repair catalogue for parts such as:

`roof`, `windscreen`, `rear_windscreen`, `bonnet`, `boot_lid`, `front_bumper`,
`rear_bumper`, `front_wing`, `rear_quarter`, `front_door`, `rear_door`,
`side_mirror`, `headlamp`, `rear_lamp`, `sill`, `alloy_wheel`.

Each catalogue entry carries a part price, labour hours, paint hours, blend hours and
whether the panel is blendable (for example, windscreens and lamps are replace-only,
while painted panels can blend into adjacent panels).

### 11.2 Severity factors

| Grade | Labour factor | Paint factor | Part replacement factor | Blend factor | Operation |
| --- | --- | --- | --- | --- | --- |
| `minor` | 0.45 | 0.50 | 0 | 0.50 | Repair / refinish |
| `moderate` | 0.90 | 0.85 | 0.15 | 1.00 | Repair + blend |
| `severe` | 1.00 | 1.00 | 1.00 | 1.00 | Replace + refinish |

### 11.3 Rates and adjustments

| Setting | Value |
| --- | --- |
| Currency | INR |
| Labour rate | ₹6,090 per hour |
| Paint materials rate | ₹2,835 per hour |
| Diagnostics fee | ₹4,725 |
| Sundries | 8% of base |
| Tax | GST 18% |
| Region multiplier | default 1.00; metro 1.15; tier-2 1.05; tier-3 0.92 |
| Betterment | starts at vehicle age 8 years, 5% of parts cost per year, capped at 35% |
| Default excess | ₹35,000 |
| Confidence spread | minor ±22%, moderate ±18%, severe ±26% |
| Cost bands | low < ₹80,000; medium < ₹2,60,000; high < ₹6,00,000; else very high |

### 11.4 Formula

For each damaged part:

```text
parts       = catalogue part price × severity part factor
labour hrs  = catalogue labour hours × severity labour factor
paint hrs   = catalogue paint hours × severity paint factor
              + (blendable ? catalogue blend hours × severity blend factor : 0)

labour cost = labour hrs × ₹6,090 × region multiplier
paint cost  = paint hrs × ₹6,090 × region multiplier
materials   = paint hrs × ₹2,835 × region multiplier
betterment  = parts cost × betterment % (age-based, capped at 35%)

line subtotal = parts + labour cost + paint cost + materials − betterment
```

Claim totals:

```text
base       = Σ parts + Σ(labour cost + paint cost) + Σ materials
sundries   = base × 0.08
net        = base + sundries + diagnostics fee − Σ betterment
GST        = net × 0.18
total      = net + GST
settlement = max(0, total − excess)
```

`estimateRepair()` returns every line item (part, severity, part cost, labour/paint
hours and cost, materials, betterment, subtotal, confidence), category totals, total
estimate, GST, confidence range, repair-to-value ratio, excess, net settlement,
currency and the rate snapshot used. `writeOffRisk` is raised when the repair estimate
exceeds `maxRepairToValueRatio = 0.62` of the vehicle value. `costShares()` exposes each
part's share of the total for charts.

An adjuster can challenge or override a single number because every line travels with
the assessment and is visible in the claim detail page.

---

## 12. Fraud-screening model

### 12.1 Twelve metadata features

The fraud stage evaluates claim metadata, timing, geography and history — not the
photo's visual content directly (except the duplicate-photo hash). The runtime artifact
defines exactly 12 standardised features:

| Feature key | Meaning | Mean | Scale | Weight (log-odds) | Clip |
| --- | --- | ---: | ---: | ---: | --- |
| `claimToEstimateRatio` | Claimed amount ÷ AI repair estimate | 1.06 | 0.36 | +1.55 | 0–4 |
| `reportLagDays` | Days between incident and report | 4 | 6 | +0.62 | 0–60 |
| `policyAgeDays` | Policy age at incident | 420 | 260 | −0.55 | 0–2200 |
| `claimsLast12m` | Claims on policy in last 12 months | 0.4 | 0.9 | +0.95 | 0–8 |
| `priorFraudFlags` | Prior fraud flags on policy/history | 0.05 | 0.4 | +1.80 | 0–5 |
| `overnightIncident` | Incident between 23:00 and 05:00 | 0.18 | 0.38 | +0.40 | 0–1 |
| `locationMismatchKm` | Distance between incident location and policy address | 12 | 30 | +0.70 | 0–600 |
| `repairerShare` | Share of claims using the same repairer | 0.3 | 0.3 | +0.85 | 0–1 |
| `photoCount` | Number of photos supplied | 4 | 2 | −0.45 | 0–12 |
| `vehicleAgeYears` | Vehicle age in years | 6 | 4 | +0.25 | 0–30 |
| `duplicatePhoto` | Image hash seen on another claim | 0.03 | 0.3 | +2.20 | 0–1 |
| `weekendIncident` | Incident on Saturday/Sunday | 0.32 | 0.35 | +0.25 | 0–1 |

### 12.2 Score and exact decomposition

```text
z_i        = (clip(x_i) − mean_i) / scale_i
logit      = intercept + Σ (weight_i × z_i)       intercept = −2.15
P(fraud)   = sigmoid(logit) = 1 / (1 + e^(−logit))
```

The contribution of feature *i* is `weight_i × z_i` in log-odds. Because the model is
additive in log-odds, the ranked bars in the UI sum **exactly** to the score shown
(`verifyLocalAccuracy()` checks this to within 1e-3). Positive contributions increase
risk; negative contributions decrease it.

Risk bands:

| Band | Probability |
| --- | --- |
| `low` | ≤ 0.25 |
| `medium` | > 0.25 and ≤ 0.50 |
| `high` | > 0.50 and ≤ 0.72 |
| `critical` | > 0.72 |

### 12.3 Red flags and narrative

`evaluateRedFlags()` combines model outputs with deterministic business rules
(duplicate photo, very high claim-to-estimate ratio, short policy age with large claim,
overnight/reporting delay, repeated policy/repairer pattern, location mismatch,
excessive prior flags). Each flag has a severity (`critical`, `high`, `medium`, `low`)
and a plain-English detail. `buildNarrative()` turns the score, band, top contributions
and flags into an adjuster-facing explanation.

### 12.4 Trained fraud classifier

`ml/train_fraud.py` trains XGBoost (default) or LightGBM on the same 12 features, with
a stratified train/test split, class balancing via tree settings/surrogate weighting,
SHAP global attribution, and a logistic surrogate for additive explanations. It exports
the booster, surrogate and metrics. The baseline runtime ships the calibrated linear
surrogate coefficients so the web demo works without trained checkpoints.

---

## 13. Decision policy and human-in-the-loop

`shared/inference/decision.js` applies deterministic, auditable rules from the
artifact's `policy` block. The checks are ordered:

| Order | Condition | Route |
| --- | --- | --- |
| 1 | Any **critical** fraud red flag, or fraud probability ≥ **0.65** (`siuReferralFraud`) | `siu_referral` — “SIU referral” |
| 2 | Repair cost triggers write-off risk (`total / vehicleValue > 0.62`) | `senior_review` — “Senior review” |
| 3 | Estimate > **₹6,00,000** (`seniorReviewAboveAmount`) | `senior_review` — “Senior review” |
| 4 | Estimate ≤ **₹1,50,000**, fraud ≤ **0.25**, overall severity `minor`, no high red flags | `auto_approve` — “Straight-through eligible” |
| 5 | Otherwise | `adjuster_review` — “Adjuster review” |

Additional non-routing reasons are always attached when present: no damage detected,
low vision confidence on a line, claimed amount >15% above the estimate, claimed
amount >15% below the estimate, or an unpriced part. `blockingIssues` lists critical/
high reasons; `recommendedAmount` is `min(claimed amount || total estimate, total
estimate)` in INR.

The machine recommendation is advice, not payment. Every signed-in adjuster can act on
any claim. The role that would normally be required is recorded, and acting below that
authority is allowed but flagged:

| Route | Authority expected |
| --- | --- |
| `auto_approve` | Adjuster, Senior or SIU |
| `adjuster_review` | Adjuster, Senior or SIU |
| `senior_review` | Senior adjuster or SIU |
| `siu_referral` | SIU investigator or Senior adjuster |

### Human actions

| Action | Claim status | Amount required? | Reason required? |
| --- | --- | --- | --- |
| `approve` | `approved` | Yes (defaults to recommended amount) | No |
| `override` | `overridden` | Yes (new approved amount in ₹) | Yes (even if same amount) |
| `refer` | `referred` | No | Yes (≥5 characters) |
| `reject` | `rejected` | No | Yes (≥5 characters) |

A decision below the expected authority needs a written reason; the stored decision
records `withinAuthority`, `authorityOverride`, `authorityRequired`, `actorRole`,
`recommendedAmount`, `amount`, `delta`, `reason` and `modelVersion`. Original machine
recommendation and human outcome are both preserved so disagreement can be analysed.

---

## 14. API reference

All `/api` routes except login and public metadata require the `icv_session` cookie.
Errors return `{ error, message, details? }` with appropriate status codes (`400`
validation, `401` unauthenticated, `403` forbidden, `404` not found, `409` missing
assessment, `413` payload too large, `422` photo gate rejection, `429` rate limited).

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/auth/login` | public | `{email, pin}` → validates PIN, sets session cookie, returns public user |
| `POST` | `/api/auth/logout` | cookie | Clears session |
| `GET` | `/api/me` | required | Current adjuster profile, role, authority info |
| `PATCH` | `/api/me` | required | Edit name, title, phone, team, email |
| `POST` | `/api/me/pin` | required | Rotate PIN using `{currentPin, newPin}` |
| `POST` | `/api/photo/validate` | required | `{image}` (data URL/base64) → gate result `{accepted, score, reasons, summary, features}` |
| `GET` | `/api/adjusters` | public | Public demo adjuster directory (name, email, role, team) |
| `GET` | `/api/model` | public | Artifact metadata, version, thresholds, part/fraud tables |
| `GET` | `/api/claims` | required | Claim queue with latest assessment summary |
| `POST` | `/api/claims` | required | Create a claim from metadata + optional photo; validates photo; stores duplicate history |
| `GET` | `/api/claims/:id` | required | Claim, assessment history, latest assessment, decisions, authority, audit summary |
| `POST` | `/api/claims/:id/assess` | required | `{image?, view?, preview?}`; validates vehicle gate; runs detect → grade → price → screen → decide; stores assessment + audit |
| `GET` | `/api/assessments/:id` | required | Stored assessment JSON |
| `POST` | `/api/claims/:id/decisions` | required | `{assessmentId?, action, amount?, reason?}` → decisions + claim status + audit |
| `GET` | `/api/audit` | required | Audit events newest-first (`limit`, `claimId` filters) |
| `GET` | `/api/audit/verify` | required | Recomputes hash chain → `{ok, valid, ...}` |
| `GET` | `/api/metrics` | required | Portfolio aggregates for insights |
| `GET` | `/api/health` | public | `{ok, modelVersion, artifactVersion, store, ...}` |

Example assessment response shape (abridged):

```json
{
  "assessment": {
    "id": "asm_...",
    "claimId": "clm_...",
    "modelVersion": "icv-baseline-1.3.0",
    "artifactVersion": "1.3.0",
    "currency": "INR",
    "regions": [
      { "part": "front_bumper", "severity": "moderate", "confidence": 0.82,
        "box": { "x1": 0.18, "y1": 0.61, "x2": 0.72, "y2": 0.88 },
        "score": 0.51 }
    ],
    "heatmap": { "cols": 48, "rows": 32, "values": [0.0, 0.4, 1.0] },
    "overallSeverity": "moderate",
    "cost": {
      "currency": "INR",
      "items": [ { "part": "front_bumper", "subtotal": 61200.0 } ],
      "totals": { "subtotal": 61200.0, "gst": 11016.0, "total": 72216.0 },
      "excess": 35000.0,
      "settlement": 37216.0
    },
    "fraud": {
      "score": 0.14,
      "band": "low",
      "logit": -1.82,
      "contributions": [ { "key": "claimToEstimateRatio", "contribution": 0.31 } ],
      "redFlags": []
    },
    "decision": {
      "route": "adjuster_review",
      "routeLabel": "Adjuster review",
      "recommendedAmount": 62000.0,
      "authorityRequired": "Adjuster",
      "reasons": [ { "code": "standard_review", "severity": "info" } ]
    }
  }
}
```

---

## 15. Database and persistence

### PostgreSQL (recommended)

Set `DATABASE_URL` and apply the schema:

```bash
psql "$DATABASE_URL" -f db/schema.sql
```

`db/schema.sql` creates:

- **`adjusters`** — profile, role (`adjuster`, `senior`, `siu`), scrypt salt/hash,
  contact fields, active flag, timestamps;
- **`claims`** — reference, policyholder, policy number, vehicle fields, incident/
  reported times, location, claimed amount, status, channel, view, photo hash, and a
  JSONB `doc` for the complete claim bundle; indexes on policy, status and photo hash;
- **`assessments`** — claim reference, model/artifact versions, route, overall severity,
  totals, fraud score and a JSONB `doc` holding the exact assessment the adjuster saw;
  indexes on claim/recency and route;
- **`decisions`** — claim, assessment, action, amount, recommended amount, delta,
  reason, actor, role, route, authority flags, model version, timestamps;
- **`audit_events`** — append-only hash chain with sequence, previous hash, row hash,
  action, claim, actor, detail JSONB; indexes on claim and action;
- **`counters`** — sequence counters such as claim reference numbering;
- **reporting views** — itemised cost and fraud contribution views plus
  `adjuster_performance`.

`server/store-postgres.js` uses parameterised queries and stores typed columns alongside
JSONB documents so assessments and decisions are faithful evidence bundles.

### JSON fallback (zero setup)

Without `DATABASE_URL`, `server/store.js` uses `data/store.json` (or `DATA_FILE`). It
persists claims, assessments, decisions, audit chain, adjusters and counters to disk.
This is a deliberate demo fallback and is logged as such at startup/health. Because
container filesystems can be recreated on redeploy, PostgreSQL is the durable option
for anything important.

### Audit hash chain

Each audit row is chained:

```text
row_hash = sha256(prev_hash ‖ canonical_json(payload))
```

Changing or deleting a historical row breaks that row and every subsequent hash.
`GET /api/audit/verify` (and the dashboard's audit page) recomputes the chain and
reports the first broken link. The FastAPI audit log implements the same idea in
`ml/service/audit.py`.

---

## 16. Configuration

Environment variables are read directly from the shell/host; no `.env` auto-loader is
bundled.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `3000` | HTTP port for the Express server (must bind `0.0.0.0` in deployment) |
| `DATABASE_URL` | unset | PostgreSQL connection string; when set, PostgreSQL store is used |
| `DATA_FILE` | `./data/store.json` | JSON store path when `DATABASE_URL` is not set |
| `SESSION_SECRET` | ephemeral random | HMAC key for session cookies; set ≥16 characters in production so sessions survive restart |
| `SEED_DEMO` | `true` | Set to `false` to skip seeding demo claims into an empty store |
| `LOG_LEVEL` | `info` | Structured log level (`debug`, `info`, `warn`, `error`) |
| `NODE_ENV` | `development` | Runtime mode reported in logs |
| `PYTHONUNBUFFERED`, `TORCH_HOME` | Docker defaults | Python inference container settings |
| `hidden`/`test` suites | — | Tests use isolated JSON files/ports generated internally |

Model and policy settings live in **`shared/artifact.js`** rather than environment
variables: detector thresholds and weights, part catalogue and view anchors, INR cost
rates/GST/betterment/excess, fraud feature means/scales/weights/bands, and policy
routing thresholds.

---

## 17. Running locally

### Requirements

- Node.js **>= 22** (the container image uses current LTS Node 26)
- Python 3.10+ only if you run `ml/` pipeline/tests; FastAPI image uses Python 3.12
- Optional: PostgreSQL 14+ for durable persistence

### Install and run the web app

```bash
npm install
npm run build        # Vite production bundle into dist/
npm start            # Express serves dist/ + /api on 0.0.0.0:$PORT (default 3000)
```

Open <http://localhost:3000>.

### Development mode

Vite dev server runs on port 5173 and proxies `/api` to `http://127.0.0.1:3000`:

```bash
# terminal 1 — API (Express)
node server/index.js

# terminal 2 — Vite with HMR
npm run dev
```

Open <http://localhost:5173>.

### Quick API smoke test

```bash
curl -s http://localhost:3000/api/health
curl -s -c /tmp/icv.cookies -H 'content-type: application/json' \
  -d '{"email":"adjuster@insureclaim.io","pin":"4242"}' \
  http://localhost:3000/api/auth/login
curl -s -b /tmp/icv.cookies http://localhost:3000/api/claims
```

---

## 18. Docker deployment

### Web app image (root `Dockerfile`)

Multi-stage Alpine build:

```dockerfile
FROM node:26-alpine AS build
RUN apk upgrade --no-cache
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build && npm prune --omit=dev

FROM node:26-alpine
RUN echo "os-refresh 2026-12-12" && apk upgrade --no-cache
WORKDIR /app
COPY --from=build /app ./
ENV NODE_ENV=production
ENV PORT=3000
EXPOSE 3000
RUN mkdir -p /app /home/appjet && chown -R 10001:10001 /app /home/appjet
ENV HOME=/home/appjet
USER 10001:10001
CMD ["npm", "start"]
```

- Builds the client, prunes dev dependencies, copies the result to the runtime stage.
- Runs as non-root UID/GID `10001`.
- Listens on `0.0.0.0:$PORT` (default 3000), serving both `/api` and built `dist/`.
- Uses Alpine and refreshes OS packages in both stages.
- AppJet deploys this root image automatically. Build and push manually if self-hosting:

```bash
docker build -t insureclaim-vision:latest .
docker run --rm -p 3000:3000 \
  -e PORT=3000 \
  -e SESSION_SECRET='replace-with-a-long-random-secret' \
  -e DATABASE_URL='postgres://user:pass@host:5432/insureclaim' \
  insureclaim-vision:latest
```

Set `DATABASE_URL` for durable storage; otherwise the JSON store writes into the
container's writable layer and can be lost on recreation.

### ML inference service image (`ml/Dockerfile`)

Separate self-hosted image for the FastAPI service on port 8000. It intentionally uses
`python:3.12-slim` (Debian) because PyTorch does not publish musl/Alpine wheels; the
web dashboard image does not carry these large dependencies. It installs CPU PyTorch
wheels, FastAPI/Uvicorn/psycopg, runs as UID `10001`, and has a `/health` healthcheck:

```bash
docker build -f ml/Dockerfile -t insureclaim-vision-inference:latest .
docker run --rm -p 8000:8000 \
  -e DATABASE_URL='postgres://user:pass@host:5432/insureclaim' \
  -v "$PWD/artifacts:/app/ml/artifacts:ro" \
  insureclaim-vision-inference:latest
```

Model checkpoints are not baked into the image; mount them at `/app/ml/artifacts` (or
copy them in). Without checkpoints the service reports them in `/health`'s `missing[]`
and returns `503` for unavailable stages.

> AppJet hosting runs the root Node web image. The separate PyTorch inference image is
> for self-hosting the Python service; it is not built by AppJet for the dashboard.

---

## 19. Tests and verification

```bash
npm test                       # Node end-to-end API + vehicle gate tests (node:test)
npm run build                  # Vite production build
npm run check                  # npm test && npm run build
npm run test:py                # python3 -m pytest -q ml/tests
node scripts/inspect-photo-gate.mjs   # print gate measurements for tuning
```

### What the tests cover

- **`tests/api.test.js`** — public health and model card, protected routes rejecting
  anonymous callers, login good/bad PIN, full create → assess → authority check →
  decision → audit chain workflow, malformed image payload validation, photo gate
  accepts vehicle/rejects document, non-vehicle assessment returns `422` and stores
  nothing, profile read/edit, PIN rotation requiring current PIN, portfolio metrics.
- **`tests/vehicle-gate.test.js`** — accepts outdoor car with sky/asphalt/grain, white
  car on bright overcast background, close-up dented panel with workshop floor,
  night-time flash car, painted damaged panel; rejects photographed text, selfie,
  landscape, blank frame, too-small image; every rejection has a human-readable reason;
  deterministic and input-validating.
- **`ml/tests/test_pipeline.py`** — YOLO box conversion roundtrip, area fraction/IoU
  bounds, severity escalation, deterministic dataset split, known severity classes,
  fraud feature order, exact score decomposition, suspicious vs clean ranking,
  contribution ranking, probability bands, hash-chain tamper detection, canonical hash
  ordering, artifact merge preservation, logit/sigmoid monotonicity.

---

## 20. Milestone map

| Brief milestone | Where it lives | What is implemented |
| --- | --- | --- |
| 1. Source/preprocess vehicle damage images with boxes, masks, severity labels | `ml/prepare_dataset.py`, `ml/config.py`, `tests/fixtures/photo-frames.js` | COCO/CSV parsing, box clamping and YOLO conversion, extent-based severity grading, deterministic stratified split, YOLO labels, severity manifests, dataset YAML; photo-gate fixtures; no committed dataset |
| 2. Train CV model (YOLOv8 / Mask R-CNN) for parts + minor/moderate/severe | `ml/train_detector.py`, `ml/train_severity.py`, `shared/inference/vision.js`, `shared/inference/vehicle.js` | YOLOv8n detector training, ResNet-18 severity training with class weights/ECE/Grad-CAM, baseline saliency localiser + part prior + severity grading + photo gate |
| 3. Repair-cost estimation mapping damage to parts and labour rates | `shared/inference/cost.js`, `shared/artifact.js` | INR parts catalogue, view anchors, severity factors, labour/paint rates, betterment, diagnostics, sundries, GST 18%, excess, settlement, confidence range |
| 4. Fraud classifier on metadata, timestamps, location, frequency | `ml/train_fraud.py`, `ml/fraud_features.py`, `shared/inference/fraud.js` | 12 features, XGBoost/LightGBM training, SHAP ranking, linear surrogate, exact additive runtime scoring, risk bands, red flags |
| 5. React adjuster dashboard: bounding boxes, Grad-CAM heatmaps, human-in-the-loop | `client/`, `shared/inference/decision.js`, `server/api.js` | Login, queue, new claim, claim detail with highlight/heatmap/boxes, cost/fraud explanations, approve/override/refer/reject, profile edit, insights, audit; no glossary/model pages in UI |
| 6. FastAPI + Docker, structured logging, metrics, decision audit | `ml/service/main.py`, `ml/service/audit.py`, `server/logger.js`, `server/api.js`, `Dockerfile`, `ml/Dockerfile` | FastAPI endpoints, Prometheus `/metrics`, JSON application logs, hash-chained audit chain in both services, PostgreSQL schema, Alpine web + Debian CPU inference images |
| PostgreSQL persistence | `db/schema.sql`, `server/store-postgres.js`, `server/store.js` | Tables, indexes, reporting views, typed rows + JSONB evidence documents, JSON fallback |

---

## 21. Glossary — every term explained

This glossary is documentation only; the dashboard intentionally has no glossary page.

### Artificial intelligence and computer vision

- **Model** — a learned or rule-based function that maps inputs (image pixels, claim
  metadata) to predictions (boxes, grades, probabilities).
- **Machine learning (ML)** — building models by fitting patterns from data rather than
  writing every rule by hand.
- **Computer vision (CV)** — extracting meaning from images, here finding and grading
  vehicle damage.
- **PyTorch** — the deep-learning framework used for ResNet-18, Grad-CAM and image
  transforms in `ml/`.
- **torchvision** — PyTorch's vision package providing ResNet architecture and image
  transforms.
- **CNN (convolutional neural network)** — a network that slides learned filters over
  an image, recognising local shapes everywhere; ResNet-18 is a CNN.
- **ResNet-18** — an 18-layer CNN with residual (skip) connections; compact enough for
  CPU inference and fine-tuning on modest datasets. Used for severity grading.
- **YOLO (“You Only Look Once”)** — a single-pass object detector that predicts boxes
  and classes together, fast enough for intake-time inference.
- **YOLOv8 / YOLOv8n** — Ultralytics' YOLO generation 8; `n` is the nano variant used
  by `ml/train_detector.py`.
- **Detectron2** — Facebook AI's Mask R-CNN-based vision library mentioned as an
  alternative in the brief; not used here because YOLOv8n was selected.
- **Mask R-CNN** — an object detector that also predicts pixel-level segmentation
  masks; mentioned as an alternative in the brief.
- **Detector** — component answering *where* damage is (bounding boxes and classes), as
  opposed to the classifier answering *how bad* it is.
- **Classifier** — model assigning a label (minor/moderate/severe) to an image/crop.
- **Anchor** — a reference box shape or location used as a starting guess. YOLO learns
  offsets from anchors; the baseline part prior uses normalised part anchors.
- **Bounding box** — rectangle `(x1, y1, x2, y2)` around a detected damage region,
  normalised to the image in the runtime.
- **Region proposal** — candidate damage area produced by the localiser before grading
  and pricing.
- **Saliency** — how much a pixel/cell stands out from the expected appearance of a
  clean panel; the baseline localiser's raw signal.
- **Grid / cell** — small image patch (8×8 px in the baseline) whose features are
  scored for anomalies.
- **Robust z-score** — outlier-resistant normalisation using median and median absolute
  deviation (MAD) rather than mean/standard deviation.
- **Threshold** — cut-off turning a continuous score into a grade, band, gate decision
  or route.
- **Connected component** — group of neighbouring above-threshold cells treated as one
  damage region.
- **Confidence** — the model's own certainty for a prediction, shown so adjusters can
  weigh weak detections differently.
- **IoU (intersection over union)** — overlap between two boxes divided by their union;
  the basis for detection-quality matching and mAP.
- **mAP50** — mean average precision at 50% IoU, a standard detector metric.
- **mAP50-95** — mean average precision averaged over IoU thresholds from 50% to 95%,
  stricter than mAP50.
- **Precision / recall** — of flagged positives, how many were truly positive
  (precision); of truly positive cases, how many were caught (recall).
- **Stratified split** — train/validation split preserving class proportions so rare
  severe/fraud cases appear in both sets.
- **Calibration / ECE (expected calibration error)** — how far predicted probabilities
  sit from observed frequencies; a well-calibrated “70% severe” should be right about
  70% of the time.
- **Grad-CAM** — gradient-weighted class activation mapping: gradients of the winning
  class score with respect to the last convolution feature map weight its channels; the
  weighted sum, ReLU'd and normalised, is a heatmap of what the network attended to.
- **Heatmap overlay** — visual rendering of region attention/saliency on the photo; the
  baseline runtime uses a saliency-grid heatmap, trained severity models use Grad-CAM.
- **Class activation map** — see Grad-CAM.
- **Grad-CAM-style attention heatmap** — the dashboard overlay that looks and behaves
  like Grad-CAM, coloured from low attention to high attention.

### Photo gate and image intake

- **Photo gate / vehicle-photo gate** — deterministic validator (`vehicle.js`) that
  accepts only car/damaged-car-part photos and rejects non-vehicle images with reasons.
- **Data URL / Base64 image** — image bytes encoded as text (`data:image/jpeg;base64,…`)
  for JSON upload.
- **Pixel decoder** — `shared/inference/...`/client code that turns encoded bytes into
  RGBA pixel arrays the vision/gate code can inspect.
- **Skin locus** — colour range typical of human skin; used to reject selfies/people.
- **dHash / aHash / perceptual hash** — compact fingerprint of an image used for
  duplicate detection. This project uses a 64-bit average hash (`averageHash`): each
  cell of an 8×8 luminance grid becomes a bit by comparison with the average.
- **Hamming distance** — number of differing bits between two hashes; small distance
  means likely duplicate photo.
- **Duplicate-photo match** — photo hash close enough to another claim's photo to be
  flagged as recycled (`duplicatePhoto` fraud feature and red flag).
- **Highlight mode** — dimming the background outside accepted damage regions so the
  damaged part stands out after the model accepts the image.

### Severity and damage assessment

- **Assessment** — one complete run of the pipeline over a claim's photo (localise →
  grade → price → fraud → decide), stored immutably with model version and evidence.
- **Minor / moderate / severe** — the three damage grades; they set labour/paint/part
  multipliers, whether a part is repaired or replaced, and influence routing.
- **Severity score** — weighted combination of peak anomaly, area extent and
  roughness (0.5/0.3/0.2), banded by thresholds 0.40 and 0.66 in artifact v1.3.0.
- **Peak anomaly** — strongest cell anomaly within a region.
- **Extent / area fraction** — fraction of a panel's reference area covered by damage;
  escalates severity.
- **Roughness** — texture variation within a cell/region indicating dent or scratch.
- **Overall severity** — worst grade among all detected regions.
- **Quality score** — image-quality estimate from sharpness, exposure and contrast.
- **Heatmap grid** — `{cols, rows, values}` normalised attention scores for overlay.
- **Artifact** — versioned bundle of everything inference needs (thresholds, part
  catalogue and prices, cost rates, fraud coefficients, policy thresholds). The
  shipped artifact is `icv-baseline-1.3.0`; retraining produces a new artifact rather
  than hard-coded code edits.
- **Model version** — artifact identity (e.g. `icv-baseline-1.3.0`) stamped on every
  assessment, decision and audit row.

### Repair cost estimation (INR)

- **Parts catalogue** — per-part price and hours (labour, paint, blend, blendable)
  stored in `shared/artifact.js`.
- **Panel / part** — discrete body component (bonnet, front bumper, door skin, lamp,
  alloy wheel…); the unit of pricing.
- **Labour rate** — cost per hour of body-shop labour (₹6,090/h in the demo artifact).
- **Paint materials rate** — cost per hour of paint consumables (₹2,835/h).
- **Refinish** — painting/preparation work after repair or replacement.
- **Blend** — feathering paint into adjacent panels so the new finish matches; blendable
  panels add blend hours.
- **Severity factor** — multiplier applying catalogue hours/part replacement based on
  minor/moderate/severe.
- **Repair vs replace** — policy choice per part/severity: minor/moderate repair,
  severe replacement; windscreens, lamps, wheels are replace-only.
- **Betterment** — depreciation deduction for fitting a new part to an older vehicle;
  starts at age 8 years, 5% of parts cost per year, capped at 35%.
- **Sundries** — consumables allowance (8% of base in the demo artifact).
- **Diagnostics fee** — inspection/scan fee (₹4,725 flat in the demo artifact).
- **GST (Goods and Services Tax)** — Indian consumption tax applied here at 18% on net
  repair cost.
- **Excess** — policy deductible paid by the insured (default ₹35,000); net settlement
  is estimate minus excess.
- **Settlement** — amount payable after excess (`max(0, total − excess)`).
- **Repair-to-value ratio** — repair estimate divided by vehicle value; above 0.62
  triggers a potential write-off / senior review.
- **Write-off risk** — repair cost high enough relative to vehicle value that the
  insurer should consider writing the vehicle off.
- **Cost band** — low (<₹80k), medium (<₹2.6L), high (<₹6L), very high (≥₹6L).
- **Confidence range** — low/high estimate around the total based on vision confidence
  spread.
- **INR / ₹** — Indian Rupee; all money formatting uses `Intl.NumberFormat('en-IN')`
  (lakh/crore grouping).

### Fraud screening and explainability

- **Fraud probability** — sigmoid of the fraud logit; estimated chance that this
  claim's *metadata* pattern resembles confirmed fraud.
- **Feature** — one model input metric derived from claim metadata/history (e.g.
  reporting lag).
- **Standardisation / z-score** — `(x − mean) / scale`, putting features on comparable
  scales before weighting.
- **Log-odds / logit** — score before sigmoid: `log(p/(1−p))`; additive, so feature
  contributions can be summed honestly.
- **Sigmoid** — `1 / (1 + e^(−x))`, maps any logit to a probability between 0 and 1.
- **Additive model** — linear-in-log-odds scoring so each feature contribution is
  exact and interpretable.
- **Contribution / Shapley value** — feature's signed effect on the logit; positive
  pushes risk up, negative down; ranked by absolute impact in the UI.
- **Exact decomposition** — base logit + sum of contributions equals the score shown
  before sigmoid.
- **Linear surrogate** — calibrated logistic regression over the same features fitted
  alongside a boosted tree so the dashboard can show additive explanations; the tree
  remains the training scorer of record.
- **Surrogate fidelity** — how closely the linear surrogate's probabilities track the
  tree ensemble's probabilities.
- **XGBoost** — gradient-boosted decision-tree library used for the fraud classifier;
  strong on tabular data.
- **LightGBM** — alternative gradient-boosted tree library supported by
  `ml/train_fraud.py` via config; strong on tabular data, faster on large datasets.
- **Gradient-boosted trees** — ensemble of shallow decision trees added sequentially,
  each fitting the errors of the previous ones.
- **scikit-learn** — general ML library used for splits, metrics (ROC-AUC, PR-AUC,
  Brier) and the logistic surrogate.
- **SHAP** — Shapley additive explanations: game-theoretic per-feature credit for a
  prediction; `TreeExplainer` gives exact tree ensemble attributions.
- **SHAP summary plot** — global feature-importance plot (mean absolute SHAP per
  feature).
- **ROC-AUC** — probability a random fraudulent claim ranks higher than a random honest
  one; ranking quality across thresholds.
- **PR-AUC** — precision-recall area; more informative than ROC-AUC on imbalanced fraud
  data.
- **Brier score** — mean squared error of predicted probabilities; lower is better; a
  calibration metric.
- **Base rate** — prevalence of confirmed fraud in training data.
- **Probability band / risk band** — low ≤0.25, medium ≤0.50, high ≤0.72, critical
  >0.72 in the shipped artifact.
- **Red flag** — deterministic rule-based warning separate from the statistical score
  (critical/high/medium/low severity) with plain-English detail.
- **False negative / false positive** — a missed fraud (payout leakage) vs a wrongly
  flagged honest claim (customer harm).
- **Claim-to-estimate ratio** — claimant's amount divided by the AI repair estimate;
  a key inflation signal.
- **Report lag** — days between incident and report.
- **Policy age** — days from policy start to incident; very new policies carry more
  risk.
- **Location mismatch** — Haversine distance between incident location and policy
  address; anomalous geography raises risk.
- **Haversine distance** — great-circle distance between two lat/long points; used in
  `haversineKm()`.

### Policy, human-in-the-loop and governance

- **Route / routing recommendation** — deterministic outcome from policy rules:
  `auto_approve`, `adjuster_review`, `senior_review` or `siu_referral`.
- **Auto-approve / straight-through eligible** — clean, low-cost, minor-damage,
  low-fraud claims flagged for fast-track adjuster approval (never paid with no human
  record).
- **Adjuster review** — standard review route.
- **Senior review** — route for high-value estimates above ₹6,00,000 or write-off risk.
- **SIU** — Special Investigations Unit; receives critical/high fraud referrals.
- **Human-in-the-loop (HITL)** — a human must confirm, override or reject before a
  claim is settled; the model never pays a claim on its own.
- **Agent / adjuster** — signed-in claims handler; role is `adjuster`, `senior` or
  `siu`.
- **Authority / authority limit** — minimum role expected for a route; threshold amounts
  live in artifact policy (`autoApproveMaxAmount`, `seniorReviewAboveAmount`).
- **Approve** — accept the current recommendation/estimate (amount required).
- **Override** — human decision that departs from the recommendation/amount; requires
  a written reason and records the delta from the recommended amount.
- **Refer** — send the claim for investigation; requires a reason.
- **Reject** — reject the claim; requires a reason.
- **Authority override flag** — recorded when an adjuster acts below the expected
  authority for the route; allowed for the demo but requires a written reason and is
  visible in the audit trail.
- **Reason code / written reason** — structured/free-text justification stored on the
  decision.
- **Disagreement** — human outcome differing from the machine recommendation; preserved
  for review/measurement.
- **Audit chain / audit trail** — append-only log where each row hashes the previous
  row's hash; editing history is detectable.
- **Tamper-evident** — breaking the chain is detectable via hash verification.
- **Structured logging** — machine-readable JSON logs with event names and fields.
- **Metrics** — Prometheus-format counters/latencies exposed by the FastAPI service and
  portfolio aggregates exposed by `/api/metrics`.

### Platform and engineering

- **React** — frontend UI library used for the adjuster dashboard.
- **Vite** — frontend dev server and production bundler; dev proxy forwards `/api` to
  port 3000.
- **SPA (single-page application)** — one HTML shell with client-side route switching.
- **Express** — Node.js HTTP framework serving `/api` and static `dist/`.
- **Node.js** — JavaScript runtime for the web server (requires Node >= 22; container
  uses Node 26).
- **JSONB** — PostgreSQL binary JSON column storing complete assessment/claim evidence
  documents alongside queryable columns.
- **PostgreSQL** — relational database used for durable storage, reporting views and
  audit chain; configured via `DATABASE_URL`.
- **psycopg** — PostgreSQL driver for Python used by the ML service audit log.
- **scrypt** — password/PIN key-derivation function with per-user salt used to store
  demo PINs safely.
- **HMAC-signed session** — stateless signed token proving login; stored in
  `icv_session` HttpOnly SameSite=Lax cookie; forged/expired tokens are rejected.
- **Rate limiting** — login attempts are throttled with `429` after repeated failures.
- **FastAPI** — Python web framework providing the trained-model inference service and
  auto-generated OpenAPI docs.
- **Uvicorn** — ASGI server running FastAPI.
- **Prometheus metrics** — text exposition format (`/metrics`) for request counts and
  latencies.
- **Docker** — container packaging. Root image serves the web app; `ml/Dockerfile`
  serves the CPU inference service.
- **Alpine / musl** — lightweight Linux base (`node:26-alpine`) used for the web image;
  PyTorch has no musl wheels so the ML image uses Debian `python:3.12-slim`.
- **Non-root container** — images run as UID/GID 10001 with only required paths owned
  by that user.
- **Data URL preview** — displaying the accepted image in the browser before/after
  upload without a separate file server.
- **Demo seed** — five initial claims in `server/seed.js` so the queue is populated on
  first start; assessments are generated only when the model runs.

---

## 22. Limitations, security notes and honest caveats

### Model and data limitations

- **The deployed web runtime is a deterministic baseline.** The saliency-grid
  localiser, rule-based severity score, INR cost model and linear fraud surrogate are
  fully functional and explainable, but they are not trained on the Kaggle dataset.
  They are not a clinical-grade or production-certified damage assessment.
- **The training pipeline is complete code, not committed checkpoints.** YOLOv8,
  ResNet-18 and XGBoost/LightGBM training require the Kaggle dataset, optional GPU/CPU
  time and Python dependencies; checkpoints under `artifacts/` are git-ignored. The
  FastAPI service reports missing checkpoint files honestly and returns `503` rather
  than faking predictions.
- **The web app and FastAPI service are separate runtimes.** The Node dashboard runs
  the baseline artifact and does not automatically call a deployed FastAPI service.
  `ml.export_artifact` produces `shared/artifact.generated.json` for merging metrics
  back into the artifact contract; trained detector/severity inference is served by
  `ml/service/main.py`.
- **Photo gate is heuristic, not a trained semantic classifier.** It accepts typical
  car photos and damaged-panel close-ups and rejects common non-vehicle images
  deterministically, but unusual lighting/angles or unusual car colours could still be
  misjudged. The gate returns reasons and scores so thresholds can be tuned with
  `scripts/inspect-photo-gate.mjs`. The demo can still be overridden by an adjuster on
  any accepted vehicle photo.
- **Cost figures are illustrative INR demo rates.** They were converted from an
  original GBP baseline at ₹105 = £1, rounded to the nearest ₹500, with GST 18%; they
  are not an insurer's approved repair schedule and should be recalibrated against
  local repairer quotes.
- **Demo identity is not production IAM.** Accounts and PINs are seeded for evaluation;
  there is no password reset, MFA, or user administration UI. Set a strong
  `SESSION_SECRET` in production; without it sessions are ephemeral and reset on
  restart.
- **In-memory/JSON/container storage is not durable.** Without `DATABASE_URL` the JSON
  store writes to the container writable layer; re-deploying or recreating a container
  can discard data. Use PostgreSQL for durable claims and audit evidence.
- **Not production-scaled.** AppJet hosting is for development/testing; for production
  traffic use a production platform and managed PostgreSQL, run the ML service
  separately, and size resources accordingly.

### Security notes

- PINs are stored as scrypt hashes with per-user random salts (`server/auth.js`);
  sessions use HMAC-signed HttpOnly SameSite=Lax cookies named `icv_session`; login
  attempts are rate-limited.
- Never commit real credentials, `.env` files, database URLs or session secrets. Use
  host/settings environment variables for `DATABASE_URL`, `SESSION_SECRET`,
  `DATA_FILE`, `PORT`, `LOG_LEVEL` and `SEED_DEMO`.
- Uploaded images are validated by the vehicle gate server-side before assessment; a
  non-vehicle image returns `422` and stores no assessment. JSON request size is
  limited; photos should be under 10 MB.
- Decisions below the expected authority are allowed for the demo workflow but require
  a written reason and are explicitly flagged in the decision and audit records.
- Every human decision, claim creation, assessment and profile change is written to
  the hash-chained audit log; use `/api/audit/verify` to detect tampering.
- **Upstream Python dependency advisories (last scan, Dec 2026):** the optional ML
  training stack includes `lightgbm <= 4.7.0` (high, GHSA-fhjh-xqqj-cjf5) and
  `pillow <= 13.0.0` (moderate, GHSA-rr9w-vmjp-9cg9); both were last affected at the
  latest PyPI releases at scan time with no fixed version available. They are not used
  by the Node baseline runtime. Revisit and upgrade when patched upstream releases
  publish; pinning arbitrary versions or suppressing findings is not a fix.

### What is intentionally absent from the UI

- **Glossary page** and **Model & Threshold page** were removed from the dashboard per
  earlier product feedback. Model versions, thresholds and full term explanations live
  here and in `shared/artifact.js` / `GET /api/model`.
- **No automatic payout** — decisions are always recorded by a signed-in human.

---

*Built as the InsureClaim Vision project: a full-stack demonstration of explainable
computer vision, repair costing, fraud screening and human-in-the-loop claim decisions.
For the focused Python pipeline notes, see [`ml/README.md`](ml/README.md).*
