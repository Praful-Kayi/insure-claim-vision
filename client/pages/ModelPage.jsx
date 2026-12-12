import React from 'react';
import { currency, pct, titleCase } from '../lib/format.js';
import { Alert, Badge, Card, Spinner } from '../components/ui.jsx';

const PIPELINE = [
  {
    step: '1',
    title: 'Ingest & normalise',
    detail: 'The photo is decoded in the browser, downscaled to a fixed working width and sent as raw RGBA. No EXIF/GPS leaves the device.',
  },
  {
    step: '2',
    title: 'Damage localisation',
    detail: 'The frame is cut into 8×8-pixel cells. Each cell gets texture variance, edge density and colour-deviation features; robust z-scores find anomalous cells, which are grown into connected regions.',
  },
  {
    step: '3',
    title: 'Severity grading',
    detail: 'Each region is scored from its peak anomaly, mean anomaly and extent, then thresholded into minor / moderate / severe.',
  },
  {
    step: '4',
    title: 'Part assignment',
    detail: 'Region position is matched to a view-conditioned prior over 16 vehicle panels, so a top-left hit is a front bumper, not a door.',
  },
  {
    step: '5',
    title: 'Repair costing',
    detail: 'Each graded part is priced: OEM part price, remove & refit hours, refinish hours, paint materials, diagnostics, sundries, betterment and tax.',
  },
  {
    step: '6',
    title: 'Fraud screening',
    detail: '12 claim-metadata features are standardised and passed through the exported linear surrogate of the boosted fraud model; exact Shapley values explain every point of risk.',
  },
  {
    step: '7',
    title: 'Routing & audit',
    detail: 'Amount, fraud risk, severity and photo quality decide the route and the minimum authority. The adjuster approves or overrides, and the decision is hash-chained.',
  },
];

export default function ModelPage({ model }) {
  if (!model) return <Spinner label="Loading model card…" />;
  const { detector, cost, fraud, policy, parts } = model;

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Model &amp; thresholds</h1>
          <p>
            The full model card for the running artifact — every number the pipeline uses is here, so a reviewer can
            reproduce a decision without reading the code.
          </p>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <Badge tone="ok">{model.modelVersion}</Badge>
          <Badge tone="neutral">artifact {model.artifactVersion}</Badge>
        </div>
      </header>

      <Card title="How a claim flows through the pipeline" hint="seven stages, one request">
        <ol className="pipeline">
          {PIPELINE.map((p) => (
            <li key={p.step}>
              <span className="step">{p.step}</span>
              <div>
                <strong>{p.title}</strong>
                <div className="small muted">{p.detail}</div>
              </div>
            </li>
          ))}
        </ol>
      </Card>

      <div className="grid cols-2" style={{ marginTop: 18 }}>
        <Card title="Detector">
          <dl className="kv">
            <dt>Kind</dt><dd className="mono small">{detector.kind}</dd>
            <dt>Cell size</dt><dd>{detector.cellSize} px</dd>
            <dt>Anomaly threshold</dt><dd>{detector.thresholdSigma}σ (floor {detector.thresholdFloor})</dd>
            <dt>Min region cells</dt><dd>{detector.minRegionCells}</dd>
            <dt>Feature weights</dt>
            <dd className="mono small">
              {Object.entries(detector.featureWeights).map(([k, v]) => `${k} ${v}`).join(' · ')}
            </dd>
            <dt>Severity weights</dt>
            <dd className="mono small">
              {Object.entries(detector.severityWeights).map(([k, v]) => `${k} ${v}`).join(' · ')}
            </dd>
            <dt>Severity thresholds</dt>
            <dd>moderate ≥ {detector.severityThresholds.moderate} · severe ≥ {detector.severityThresholds.severe}</dd>
          </dl>
        </Card>

        <Card title="Fraud model" hint={`${fraud.training?.algorithm || 'linear surrogate'}`}>
          <dl className="kv">
            <dt>Intercept (base log-odds)</dt><dd>{fraud.intercept}</dd>
            <dt>Bands</dt>
            <dd>{fraud.thresholds?.bands?.map((b) => `${b.band} < ${b.max}`).join(' · ') || '—'}</dd>
            <dt>AUC (holdout)</dt><dd>{fraud.training?.auc ?? '—'}</dd>
            <dt>Features</dt>
            <dd className="mono small">
              {fraud.features.map((f) => `${f.key} (w ${f.weight}, μ ${f.mean}, σ ${f.scale})`).join(' · ')}
            </dd>
          </dl>
          <Alert tone="info">
            A linear model is additive, so each feature’s Shapley value equals weight × standardised deviation —
            exact, not approximated. That is what the dashboard bars show.
          </Alert>
        </Card>

        <Card title="Cost engine">
          <dl className="kv">
            <dt>Labour rate</dt><dd>{currency(cost.rates.labourRate)}/h</dd>
            <dt>Paint rate</dt><dd>{currency(cost.rates.paintRate)}/h</dd>
            <dt>Materials</dt><dd>{pct(cost.rates.materialsRate)} of paint</dd>
            <dt>Sundries</dt><dd>{pct(cost.rates.sundriesRate)} of parts + labour</dd>
            <dt>Betterment</dt><dd>{pct(cost.rates.bettermentRate)} of part price</dd>
            <dt>Tax</dt><dd>{pct(cost.rates.taxRate)} — {cost.taxLabel}</dd>
            <dt>Diagnostics</dt><dd>{currency(cost.rates.diagnostics)} per claim</dd>
          </dl>
        </Card>

        <Card title="Decision policy">
          <dl className="kv">
            <dt>Auto-approve limit</dt><dd>{currency(policy.autoApproveMaxAmount)}</dd>
            <dt>Auto-approve fraud cap</dt><dd>{pct(policy.autoApproveMaxFraud)}</dd>
            <dt>Senior review above</dt><dd>{currency(policy.seniorReviewAboveAmount)}</dd>
            <dt>SIU referral fraud</dt><dd>{pct(policy.siuReferralFraud)}</dd>
            <dt>Max repair / value</dt><dd>{pct(policy.maxRepairToValueRatio)}</dd>
            <dt>Min photo quality</dt><dd>{pct(policy.minPhotoQuality)}</dd>
          </dl>
          <Alert tone="warn">
            These are governance settings, not code. Changing them re-routes claims without retraining anything.
          </Alert>
        </Card>
      </div>

      <Card title="Parts catalogue" hint={`${Object.keys(parts.catalogue).length} standard panels`} bodyClass="" className="mt-18">
        <table className="data">
          <thead>
            <tr>
              <th>Key</th>
              <th>Panel</th>
              <th className="num">Part price</th>
              <th className="num">R&amp;R hours</th>
              <th className="num">Refinish hours</th>
              <th className="num">Blend hours</th>
              <th>Blendable</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(parts.catalogue).map(([key, p]) => (
              <tr key={key}>
                <td className="mono small">{key}</td>
                <td>{parts.labels[key] || titleCase(key)}</td>
                <td className="num">{currency(p.part)}</td>
                <td className="num">{p.labour}</td>
                <td className="num">{p.paint}</td>
                <td className="num">{p.blend}</td>
                <td className="small">{p.blendable ? 'yes' : 'no'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </>
  );
}
