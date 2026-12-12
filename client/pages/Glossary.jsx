import React, { useState } from 'react';
import { Badge, Card } from '../components/ui.jsx';

/**
 * Every term used anywhere in the platform, defined for a claims reviewer rather than an
 * ML engineer. Kept in the app (not only the README) so an adjuster can look a number up
 * while signing a claim off.
 */
const SECTIONS = [
  {
    title: 'Computer vision & damage detection',
    terms: [
      ['Bounding box', 'The smallest axis-aligned rectangle around a detected damage region, stored in normalised coordinates (0–1) so it maps onto any display size. The coloured rectangles on the claim photo.'],
      ['Region proposal', 'A candidate area the detector believes contains damage, before grading. Many proposals are generated; only those above the confidence threshold survive.'],
      ['Segmentation mask', 'A pixel-level outline of the damaged area. Here it is stored as the set of 8×8 grid cells the region covers, which is what draws the tinted fill inside each box.'],
      ['Cell grid', 'The photo is divided into small cells (8×8 px at working resolution). The model reasons about statistics per cell instead of per pixel, which is fast and noise-resistant.'],
      ['Texture variance', 'How rough or grainy a patch is. Dents, cracks and scuffed paint break the smooth gradient of a painted panel, so variance rises locally.'],
      ['Edge density', 'How much strong brightness change a cell contains. Panel gaps and paint cracks create hard edges; intact paint does not.'],
      ['Colour deviation', 'How far a cell’s colour is from the panel’s dominant colour. Scratches expose primer or bare metal and read as a colour shift.'],
      ['Robust z-score', 'A standardised score using the median and median absolute deviation instead of mean and standard deviation, so a few genuinely damaged cells cannot inflate the "normal" baseline and hide themselves.'],
      ['Connected component', 'Anomalous cells that touch each other are merged into one region. Two damaged areas on the same door therefore count as two regions, not forty cells.'],
      ['Anomaly score', 'The 0–1 evidence strength of a region: weighted combination of peak anomaly, mean anomaly and extent. It is a confidence in "something is wrong here", not a severity.'],
      ['Severity score', 'A separate 0–1 grade combining peak anomaly, mean anomaly and the region’s area fraction, then thresholded into minor / moderate / severe.'],
      ['Severity grade', 'The three-band label used by the cost engine: minor (cosmetic, polish or smart repair), moderate (panel repair and refinish), severe (replacement or structural work).'],
      ['Confidence', 'How sure the detector is that the region is real damage, derived from anomaly strength and region size. Low confidence widens the cost range and can block straight-through approval.'],
      ['View conditioning', 'The part prior depends on which side of the car the photo shows (front / rear / side), because the same screen position means different panels in different views.'],
      ['Part prior', 'The probability that a region at a given position belongs to a given panel, learned from labelled boxes. It converts coordinates into a part label.'],
      ['Heatmap / Grad-CAM-style overlay', 'A coarse map of where the model’s evidence is concentrated, drawn as a translucent colour ramp over the photo. Grad-CAM in the trained CNN is the gradient of the class score w.r.t. the last convolution; here the runtime shows the same information as cell-level anomaly energy.'],
      ['Photo quality score', 'A 0–1 estimate of how usable the image is (resolution, blur via edge energy, exposure), which feeds the routing policy.'],
      ['Perceptual hash', 'A 64-bit fingerprint of the image from its average-hash. Near-identical photos produce near-identical hashes, which detects the same photo reused across claims.'],
      ['Working resolution', 'The fixed width the photo is downscaled to before inference, so results do not depend on the upload size.'],
    ],
  },
  {
    title: 'Severity grading & model training',
    terms: [
      ['YOLO / YOLOv8', 'A single-stage object detector that predicts bounding boxes and class probabilities in one forward pass. The training pipeline fine-tunes YOLOv8 for panel + damage classes.'],
      ['Mask R-CNN', 'A two-stage detector that adds a pixel-level mask branch to Faster R-CNN; the alternative to YOLO when instance segmentation is required.'],
      ['Detectron2', 'Meta’s detection/segmentation library (Mask R-CNN and friends). Listed as the segmentation alternative.'],
      ['PyTorch', 'The deep-learning framework the detector and severity CNN are trained in.'],
      ['CNN', 'Convolutional neural network — layers of learned filters that extract spatial features from images.'],
      ['Grad-CAM', 'Gradient-weighted Class Activation Mapping: uses gradients flowing into the last convolution layer to produce a coarse heatmap of the pixels that drove a class score.'],
      ['Backbone / fine-tuning', 'The pretrained feature extractor and the process of continuing its training on the insurer’s own labelled damage photos.'],
      ['mAP (mean Average Precision)', 'Object-detection accuracy metric: average precision over classes and IoU thresholds. Higher is better.'],
      ['IoU', 'Intersection over Union — overlap between predicted and ground-truth boxes; ≥ 0.5 usually counts as a correct localisation.'],
      ['Precision / recall', 'Of the boxes predicted, how many were right (precision); of the real boxes, how many were found (recall).'],
      ['Class imbalance', 'Far more "no damage" than "severe" examples. Handled with class weights and severity-stratified sampling.'],
      ['Calibration', 'Whether a predicted probability matches observed frequency. A 30% fraud score should be right about 30% of the time.'],
      ['Holdout / cross-validation', 'Data withheld from training to measure generalisation honestly; k-fold CV rotates the holdout.'],
      ['Model version / artifact', 'The immutable bundle of weights and parameters a decision was made with. Every assessment records it.'],
    ],
  },
  {
    title: 'Fraud screening & explainability',
    terms: [
      ['XGBoost / LightGBM', 'Gradient-boosted decision-tree libraries. Trees are built sequentially, each fitting the previous ensemble’s errors. The production fraud champion.'],
      ['Gradient boosting', 'An ensemble method: many shallow trees, each correcting the residual error of the ones before it.'],
      ['Logistic regression', 'A linear model producing log-odds that map to a probability through the sigmoid. Used here as the exported, exactly-explainable surrogate.'],
      ['Log-odds', 'The log of the odds of fraud. Additive across features, which is what makes explanations exact.'],
      ['Sigmoid', 'The function 1 / (1 + e^−x) that turns log-odds into a 0–1 probability.'],
      ['SHAP / Shapley value', 'A fair-credit allocation from cooperative game theory: a feature’s average marginal contribution across all orderings of features. SHAP is its model-agnostic application. For a linear model the value has a closed form (weight × standardised deviation), so it is exact rather than sampled.'],
      ['Base value', 'The model’s average output before any feature is known — the starting point every explanation bar moves away from.'],
      ['Contribution', 'One feature’s signed effect on log-odds. Positive pushes the fraud score up, negative pulls it down; base value + all contributions = model output.'],
      ['Feature standardisation (z-score)', 'Rescaling a feature to (value − mean) / scale so features on different units are comparable.'],
      ['Red flag', 'A deterministic business rule evaluated alongside the statistical score (late report, duplicate photo, amount above estimate, repeat claims). Explainable to a regulator without reference to model weights.'],
      ['Fraud band', 'Low / medium / high / critical, cut from the model probability, used for routing and authority.'],
      ['Claim-to-estimate ratio', 'Claimed amount divided by the AI repair estimate. Above 1.6 suggests inflation.'],
      ['Report lag', 'Days between the incident and the notification. Long lags are a classic fraud signal.'],
      ['Prior claims count', 'How many claims the policyholder has made in the lookback window.'],
      ['Channel risk', 'The intake channel (web, broker, phone, mobile app) weighted by historical fraud rates.'],
      ['Location anomaly', 'Distance between the incident location and the policyholder’s registered address.'],
      ['Repeat-photo signal', 'Perceptual-hash match against other claims in the book, indicating a reused image.'],
      ['Human-in-the-loop', 'The design principle that the model recommends and a human decides; every override is captured as training signal and audit evidence.'],
      ['Override / delta', 'A human decision that differs from the machine recommendation; the delta is the signed difference in settlement amount.'],
    ],
  },
  {
    title: 'Repair costing',
    terms: [
      ['Parts catalogue', 'The insurer’s standard list of panels with OEM part price, remove-and-refit hours, refinish hours and the default operation.'],
      ['Labour rate', 'Cost per hour of body-shop labour; multiplied by remove-and-refit hours.'],
      ['Refinish hours', 'Paint labour for a panel: preparation, base coat, clear coat.'],
      ['Blend', 'Painting into the neighbouring panel so a colour match is invisible. Added hours on adjacent panels.'],
      ['Paint materials', 'Consumables (paint, thinner, lacquer) charged as a percentage of paint labour.'],
      ['Sundries', 'Workshop consumables charged as a percentage of parts plus labour.'],
      ['Betterment', 'A deduction because a worn part was replaced with a new one, so the policyholder is not better off than before the incident.'],
      ['Diagnostics', 'Fixed scan/recalibration charge, e.g. for ADAS sensors after bumper work.'],
      ['Severity factor', 'Multiplier applied to part price, labour and paint hours for minor / moderate / severe damage.'],
      ['Estimate spread', 'The ± range around the point estimate, driven by damage confidence and catalogue variance.'],
      ['Write-off risk', 'Whether repair cost approaches the vehicle’s value: none / watch / likely, from the repair-to-value ratio.'],
      ['Settlement', 'What the insurer should pay after deductibles and betterment — distinct from the repair cost.'],
      ['Currency / tax label', 'Money is stored in minor units with an explicit currency and tax label (VAT), never as a bare float.'],
    ],
  },
  {
    title: 'Platform, API & operations',
    terms: [
      ['FastAPI', 'Python web framework used by the ML inference service; typed request/response models with automatic OpenAPI docs.'],
      ['Express', 'The Node.js HTTP framework serving this dashboard and its JSON API.'],
      ['PostgreSQL / JSONB', 'Relational database; JSONB stores the immutable assessment payload while relational columns support querying.'],
      ['Document store (JSON driver)', 'The zero-infrastructure fallback store used when DATABASE_URL is absent, so the demo runs anywhere.'],
      ['Structured logging', 'One JSON object per log line with stable keys (claimId, latencyMs, route) so logs are queryable, not grep-only.'],
      ['Correlation id', 'A per-request id echoed in the x-request-id header and in every log line, so one claim’s journey can be traced end to end.'],
      ['Audit trail / hash chain', 'Append-only event log where each event stores the hash of its predecessor. Editing history breaks the chain and is detected by the verify endpoint.'],
      ['Immutable evidence bundle', 'The claim + assessment snapshot a decision references, never mutated after the fact.'],
      ['Routing', 'The machine’s recommended path: straight-through eligible, adjuster review, senior review, or SIU referral.'],
      ['Authority level', 'The minimum role allowed to sign a route: adjuster, senior adjuster, or special investigations unit.'],
      ['Straight-through processing', 'Auto-eligible claims under the amount limit with low fraud risk and good photo quality.'],
      ['SIU', 'Special Investigations Unit — the team that handles suspected fraud.'],
      ['Role-based access control', 'Adjusters, senior adjusters and SIU each see and sign off only what their authority permits; enforced server-side, not just in the UI.'],
      ['Docker', 'Container packaging so the API, dashboard and model artifacts deploy identically everywhere.'],
      ['Health / readiness endpoint', 'Unversioned /api/health used by the platform to confirm the container is serving before traffic arrives.'],
      ['Metrics endpoint', 'Counters and latency aggregates used for dashboards and SLO alerting.'],
      ['Environment variable', 'Runtime configuration (DATABASE_URL, SESSION_SECRET, PORT) injected by the platform, never committed to the repo.'],
    ],
  },
];

export default function Glossary() {
  const [query, setQuery] = useState('');
  const q = query.trim().toLowerCase();

  const filtered = SECTIONS.map((s) => ({
    ...s,
    terms: s.terms.filter(([term, def]) => !q || term.toLowerCase().includes(q) || def.toLowerCase().includes(q)),
  })).filter((s) => s.terms.length);

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Glossary</h1>
          <p>
            Every term the platform uses, in plain language. {SECTIONS.reduce((n, s) => n + s.terms.length, 0)} definitions
            across vision, model training, fraud, costing and operations.
          </p>
        </div>
        <input
          className="input"
          placeholder="Search a term…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ width: 240 }}
        />
      </header>

      {filtered.length === 0 && <Card title="No match">Nothing matches “{query}”.</Card>}

      {filtered.map((section) => (
        <Card key={section.title} title={section.title} hint={`${section.terms.length} terms`} className="mt-18">
          <dl className="glossary">
            {section.terms.map(([term, def]) => (
              <div key={term} className="gloss-item">
                <dt>{term}</dt>
                <dd>{def}</dd>
              </div>
            ))}
          </dl>
        </Card>
      ))}

      <div className="row" style={{ marginTop: 16 }}>
        <Badge tone="info">Tip</Badge>
        <span className="small muted">
          The Model &amp; thresholds page shows the exact numbers behind each of these definitions for the running artifact.
        </span>
      </div>
    </>
  );
}
