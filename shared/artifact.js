/**
 * InsureClaim Vision — runtime model artifact.
 *
 * This file is the contract between the Python training pipeline (`ml/`) and the
 * inference runtime (`shared/inference/`). `ml/export/export_artifacts.py` writes a
 * file with exactly this shape; swapping in a retrained artifact is therefore a
 * drop-in change with no application code edits.
 *
 * Sections
 *  - detector   : saliency-grid damage localiser (baseline runtime of the CV stage)
 *  - parts      : view-conditioned part prior + repair catalogue (cost stage)
 *  - cost       : labour/paint rates, severity factors, taxes, betterment
 *  - fraud      : standardisation + coefficients of the fraud-screening model
 *  - policy     : human-in-the-loop routing thresholds
 *
 * Every money figure here is a calibrated default in Indian rupees (INR, Indian motor market,
 * 2026): part prices, labour/paint rates, fees, excess and the policy authority thresholds are
 * all in the same currency, so an estimate, a claimed amount and a routing limit are directly
 * comparable. The values are the original GBP baseline converted at ₹105 = £1 and rounded to
 * the nearest ₹500; re-calibrate them against local repairer quotes when `ml/` exports a fresh
 * artifact. Tax is Indian GST (18%) rather than VAT.
 * See README.md → "Model card" for provenance and how to replace each section.
 */

export const ARTIFACT = {
  artifactVersion: '1.3.0',
  modelVersion: 'icv-baseline-1.3.0',
  trainedAt: '2026-12-12T00:00:00Z',
  currency: 'INR',
  task: 'motor-claim-damage-assessment',

  detector: {
    kind: 'saliency-grid-baseline',
    description:
      'Cell-level anomaly localiser over luminance, edge energy, texture roughness and chroma. ' +
      'Produces region proposals that are graded and priced downstream.',
    cellSize: 8,
    minRegionCells: 3,
    mergeGapCells: 1,
    maxRegions: 8,
    thresholdSigma: 1.1,
    thresholdFloor: 0.3,
    featureWeights: { edge: 0.3, texture: 0.3, tone: 0.22, chroma: 0.1, rust: 0.08 },
    severityThresholds: { moderate: 0.4, severe: 0.66 },
    severityWeights: { peak: 0.5, area: 0.3, roughness: 0.2 },
    referenceAreaFraction: 0.12,
  },

  // View-conditioned part prior: where each part typically sits in a claim photo.
  // Anchors are normalised (x right, y down) and a region is assigned to the part
  // with the highest Gaussian proximity score. A trained YOLOv8 detector replaces
  // this prior with real part boxes (`ml/train/train_detector.py`).
  parts: {
    views: {
      'front': [
        { part: 'roof', anchors: [[0.5, 0.18]] },
        { part: 'windscreen', anchors: [[0.5, 0.34]] },
        { part: 'bonnet', anchors: [[0.5, 0.52]] },
        { part: 'side_mirror', anchors: [[0.12, 0.42], [0.88, 0.42]] },
        { part: 'front_wing', anchors: [[0.1, 0.64], [0.9, 0.64]] },
        { part: 'headlamp', anchors: [[0.2, 0.68], [0.8, 0.68]] },
        { part: 'front_bumper', anchors: [[0.5, 0.82]] },
        { part: 'alloy_wheel', anchors: [[0.14, 0.9], [0.86, 0.9]] },
      ],
      'rear': [
        { part: 'roof', anchors: [[0.5, 0.16]] },
        { part: 'rear_windscreen', anchors: [[0.5, 0.32]] },
        { part: 'boot_lid', anchors: [[0.5, 0.56]] },
        { part: 'rear_quarter', anchors: [[0.1, 0.58], [0.9, 0.58]] },
        { part: 'rear_lamp', anchors: [[0.2, 0.68], [0.8, 0.68]] },
        { part: 'rear_bumper', anchors: [[0.5, 0.84]] },
        { part: 'alloy_wheel', anchors: [[0.14, 0.92], [0.86, 0.92]] },
      ],
      'side': [
        { part: 'roof', anchors: [[0.5, 0.2]] },
        { part: 'side_mirror', anchors: [[0.74, 0.34]] },
        { part: 'front_wing', anchors: [[0.84, 0.58]] },
        { part: 'front_door', anchors: [[0.62, 0.55]] },
        { part: 'rear_door', anchors: [[0.4, 0.55]] },
        { part: 'rear_quarter', anchors: [[0.16, 0.54]] },
        { part: 'boot_lid', anchors: [[0.08, 0.4]] },
        { part: 'front_bumper', anchors: [[0.95, 0.62]] },
        { part: 'rear_bumper', anchors: [[0.04, 0.62]] },
        { part: 'sill', anchors: [[0.5, 0.8]] },
        { part: 'alloy_wheel', anchors: [[0.32, 0.86], [0.68, 0.86]] },
      ],
    },
    // Gaussian falloff (normalised units) for anchor proximity.
    proximitySigma: 0.34,
    labels: {
      roof: 'Roof panel',
      windscreen: 'Front windscreen',
      rear_windscreen: 'Rear windscreen',
      bonnet: 'Bonnet / hood',
      boot_lid: 'Boot lid / tailgate',
      front_bumper: 'Front bumper',
      rear_bumper: 'Rear bumper',
      front_wing: 'Front wing / fender',
      rear_quarter: 'Rear quarter panel',
      front_door: 'Front door',
      rear_door: 'Rear door',
      side_mirror: 'Door mirror',
      headlamp: 'Headlamp unit',
      rear_lamp: 'Rear lamp cluster',
      sill: 'Sill / rocker panel',
      alloy_wheel: 'Alloy wheel / tyre',
    },
    // Standard repair catalogue, priced in ₹. `part` = new OEM part price,
    // `labour` = R&R hours, `paint` = refinish hours, `blend` = adjacent panel blend hours.
    catalogue: {
      roof: { part: 67000, labour: 5.4, paint: 3.2, blend: 0.6, blendable: true },
      windscreen: { part: 33500, labour: 1.6, paint: 0, blend: 0, blendable: false },
      rear_windscreen: { part: 30500, labour: 1.6, paint: 0, blend: 0, blendable: false },
      bonnet: { part: 54500, labour: 3.0, paint: 2.4, blend: 0.8, blendable: true },
      boot_lid: { part: 45000, labour: 2.6, paint: 2.0, blend: 0.6, blendable: true },
      front_bumper: { part: 44000, labour: 3.2, paint: 2.0, blend: 0.6, blendable: true },
      rear_bumper: { part: 40000, labour: 3.0, paint: 2.0, blend: 0.6, blendable: true },
      front_wing: { part: 27500, labour: 2.4, paint: 1.6, blend: 0.8, blendable: true },
      rear_quarter: { part: 41000, labour: 4.2, paint: 2.2, blend: 1.0, blendable: true },
      front_door: { part: 50500, labour: 2.8, paint: 1.8, blend: 0.8, blendable: true },
      rear_door: { part: 48000, labour: 2.6, paint: 1.8, blend: 0.8, blendable: true },
      side_mirror: { part: 12500, labour: 0.6, paint: 0.4, blend: 0, blendable: false },
      headlamp: { part: 35500, labour: 1.2, paint: 0, blend: 0, blendable: false },
      rear_lamp: { part: 22000, labour: 1.0, paint: 0, blend: 0, blendable: false },
      sill: { part: 31500, labour: 3.6, paint: 1.4, blend: 0.6, blendable: true },
      alloy_wheel: { part: 22000, labour: 0.8, paint: 0.6, blend: 0, blendable: false },
    },
  },

  cost: {
    labourRatePerHour: 6090,
    paintMaterialRatePerHour: 2835,
    // Severity → how much of the catalogue is consumed, and whether the part is replaced.
    severityFactors: {
      minor: { labour: 0.45, paint: 0.5, part: 0, blend: 0.5, operation: 'Repair / refinish' },
      moderate: { labour: 0.9, paint: 0.85, part: 0.15, blend: 1, operation: 'Repair + blend' },
      severe: { labour: 1, paint: 1, part: 1, blend: 1, operation: 'Replace + refinish' },
    },
    diagnosticsFee: 4725,
    sundriesPct: 0.08,
    taxPct: 0.18,
    taxLabel: 'GST',
    // Betterment: on older vehicles the insurer funds only the depreciated share of parts.
    betterment: { startAgeYears: 8, pctPerYear: 0.05, maxPct: 0.35 },
    regionMultiplier: { default: 1, metro: 1.15, tier_2: 1.05, tier_3: 0.92 },
    confidenceSpreadPct: { minor: 0.22, moderate: 0.18, severe: 0.26 },
    excessDefault: 35000,
  },

  fraud: {
    kind: 'logistic-additive-v1',
    description:
      'Calibrated logistic screening model over claim metadata, timing, geography and history. ' +
      'Exported from the XGBoost champion (ml/train/train_fraud.py) as a monotone linear ' +
      'surrogate so every score is exactly decomposable into per-feature Shapley values.',
    intercept: -2.15,
    baseRate: 0.104,
    // mean/scale are the training-set standardisation statistics (z = (x - mean) / scale).
    // weight is in log-odds per standardised unit.
    features: [
      { key: 'claimToEstimateRatio', label: 'Claimed amount ÷ AI estimate', mean: 1.06, scale: 0.36, weight: 1.55, clip: [0, 4], unit: 'ratio' },
      { key: 'reportLagDays', label: 'Incident-to-report lag', mean: 4, scale: 6, weight: 0.62, clip: [0, 60], unit: 'days' },
      { key: 'policyAgeDays', label: 'Policy age at incident', mean: 420, scale: 260, weight: -0.55, clip: [0, 2200], unit: 'days' },
      { key: 'claimsLast12m', label: 'Claims in last 12 months', mean: 0.4, scale: 0.9, weight: 0.95, clip: [0, 8], unit: 'count' },
      { key: 'priorFraudFlags', label: 'Prior fraud flags', mean: 0.05, scale: 0.4, weight: 1.8, clip: [0, 5], unit: 'count' },
      { key: 'overnightIncident', label: 'Incident between 23:00–05:00', mean: 0.18, scale: 0.38, weight: 0.4, clip: [0, 1], unit: 'flag' },
      { key: 'locationMismatchKm', label: 'Incident distance from policy address', mean: 12, scale: 30, weight: 0.7, clip: [0, 600], unit: 'km' },
      { key: 'repairerShare', label: 'Share of claims at this repairer', mean: 0.3, scale: 0.3, weight: 0.85, clip: [0, 1], unit: 'ratio' },
      { key: 'photoCount', label: 'Photos supplied', mean: 4, scale: 2, weight: -0.45, clip: [0, 12], unit: 'count' },
      { key: 'vehicleAgeYears', label: 'Vehicle age', mean: 6, scale: 4, weight: 0.25, clip: [0, 30], unit: 'years' },
      { key: 'duplicatePhoto', label: 'Image hash seen on another claim', mean: 0.03, scale: 0.3, weight: 2.2, clip: [0, 1], unit: 'flag' },
      { key: 'weekendIncident', label: 'Weekend incident', mean: 0.32, scale: 0.35, weight: 0.25, clip: [0, 1], unit: 'flag' },
    ],
    bands: [
      { band: 'low', max: 0.25, label: 'Low' },
      { band: 'medium', max: 0.5, label: 'Medium' },
      { band: 'high', max: 0.72, label: 'High' },
      { band: 'critical', max: 1.01, label: 'Critical' },
    ],
  },

  policy: {
    autoApproveMaxAmount: 150000,
    autoApproveMaxFraud: 0.25,
    seniorReviewAboveAmount: 600000,
    siuReferralFraud: 0.65,
    maxRepairToValueRatio: 0.62,
  },
};

export default ARTIFACT;
