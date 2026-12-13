/**
 * Stage 2 — repair cost estimation.
 *
 * Maps graded damage regions onto the standard parts catalogue (new OEM part price,
 * remove & refit labour hours, refinish hours, adjacent-panel blend hours), applies
 * severity factors, regional labour multipliers, paint materials, sundries, betterment
 * and tax. Every line is itemised so an adjuster can challenge a single number.
 */

import { ARTIFACT } from '../artifact.js';
import { clamp } from './vision.js';

const round2 = (v) => Math.round(v * 100) / 100;

/**
 * Collapse multiple regions on the same part into one repair line.
 * Two scuffs on the same door are one repair job, not two — this prevents the
 * classic "double-count the panel" over-estimate.
 */
export function groupByPart(regions) {
  const rank = { minor: 0, moderate: 1, severe: 2 };
  const map = new Map();
  for (const region of regions) {
    const existing = map.get(region.part);
    if (!existing) {
      map.set(region.part, { ...region, regionIds: [region.id] });
      continue;
    }
    existing.regionIds.push(region.id);
    existing.areaFraction = round2(existing.areaFraction + region.areaFraction);
    existing.confidence = Math.max(existing.confidence, region.confidence);
    if (rank[region.severity] > rank[existing.severity]) {
      existing.severity = region.severity;
      existing.severityScore = region.severityScore;
    }
  }
  return [...map.values()];
}

/**
 * Price a single graded region.
 * @returns {object} itemised repair line
 */
export function priceRegion(region, claim, artifact = ARTIFACT) {
  const catalogue = artifact.parts.catalogue[region.part];
  const factors = artifact.cost.severityFactors[region.severity];
  const regionMultiplier =
    artifact.cost.regionMultiplier[claim.region] ?? artifact.cost.regionMultiplier.default;

  if (!catalogue) {
    return {
      part: region.part,
      partLabel: region.partLabel,
      severity: region.severity,
      operation: 'Manual review — part not in catalogue',
      partPrice: 0,
      labourHours: 0,
      paintHours: 0,
      labourCost: 0,
      paintCost: 0,
      materialsCost: 0,
      subtotal: 0,
      betterment: 0,
      confidence: region.confidence,
      unpriced: true,
    };
  }

  const partPrice = catalogue.part * factors.part;
  const labourHours = catalogue.labour * factors.labour;
  const paintHours = catalogue.paint * factors.paint + (catalogue.blendable ? catalogue.blend * factors.blend : 0);

  const labourCost = labourHours * artifact.cost.labourRatePerHour * regionMultiplier;
  const paintCost = paintHours * artifact.cost.labourRatePerHour * regionMultiplier;
  const materialsCost = paintHours * artifact.cost.paintMaterialRatePerHour * regionMultiplier;

  const vehicleAge = claim.vehicleAgeYears ?? vehicleAgeFromClaim(claim);
  const betterment = computeBetterment(partPrice, vehicleAge, artifact);

  return {
    part: region.part,
    partLabel: region.partLabel,
    severity: region.severity,
    severityScore: region.severityScore,
    operation: factors.operation,
    regionIds: region.regionIds || [region.id],
    partPrice: round2(partPrice),
    labourHours: round2(labourHours),
    paintHours: round2(paintHours),
    labourCost: round2(labourCost),
    paintCost: round2(paintCost),
    materialsCost: round2(materialsCost),
    betterment: round2(betterment),
    subtotal: round2(partPrice + labourCost + paintCost + materialsCost - betterment),
    confidence: region.confidence,
    confidenceBand: region.confidence >= 0.75 ? 'high' : region.confidence >= 0.55 ? 'medium' : 'low',
    unpriced: false,
  };
}

export function vehicleAgeFromClaim(claim = {}) {
  const year = Number(claim.vehicleYear);
  if (!year) return 6;
  const incident = claim.incidentAt ? new Date(claim.incidentAt) : new Date();
  return Math.max(0, incident.getUTCFullYear() - year);
}

/** Betterment: the insured funds the depreciated share of parts on older vehicles. */
export function computeBetterment(partPrice, vehicleAge, artifact = ARTIFACT) {
  const b = artifact.cost.betterment;
  if (!partPrice || vehicleAge < b.startAgeYears) return 0;
  const pct = Math.min(b.maxPct, (vehicleAge - b.startAgeYears + 1) * b.pctPerYear);
  return partPrice * pct;
}

/**
 * Full repair estimate.
 *
 * @param {{regions:object[], claim:object, artifact?:object}} input
 */
export function estimateRepair({ regions, claim = {}, artifact = ARTIFACT }) {
  const grouped = groupByPart(regions || []);
  const items = grouped.map((region) => priceRegion(region, claim, artifact));

  const partsTotal = items.reduce((a, i) => a + i.partPrice, 0);
  const labourTotal = items.reduce((a, i) => a + i.labourCost + i.paintCost, 0);
  const materialsTotal = items.reduce((a, i) => a + i.materialsCost, 0);
  const bettermentTotal = items.reduce((a, i) => a + i.betterment, 0);
  const diagnostics = items.length ? artifact.cost.diagnosticsFee : 0;

  const base = partsTotal + labourTotal + materialsTotal;
  const sundries = base * artifact.cost.sundriesPct;
  const net = base + sundries + diagnostics - bettermentTotal;
  const tax = net * artifact.cost.taxPct;
  const total = net + tax;

  const worst = items.reduce(
    (acc, i) => (rank(i.severity) > rank(acc) ? i.severity : acc),
    items.length ? 'minor' : 'minor'
  );
  const spread = artifact.cost.confidenceSpreadPct[worst] ?? 0.2;
  const lowConfidence = items.length ? Math.min(...items.map((i) => i.confidence)) : 1;

  const vehicleValue = Number(claim.vehicleValue) || null;
  const repairToValueRatio = vehicleValue ? total / vehicleValue : null;
  const excess = Number(claim.excess) || artifact.cost.excessDefault;
  const settlement = Math.max(0, total - excess);
  const claimed = Number(claim.claimedAmount) || null;

  return {
    currency: artifact.currency,
    items,
    totals: {
      parts: round2(partsTotal),
      labour: round2(labourTotal),
      materials: round2(materialsTotal),
      sundries: round2(sundries),
      diagnostics: round2(diagnostics),
      betterment: round2(bettermentTotal),
      net: round2(net),
      tax: round2(tax),
      taxLabel: artifact.cost.taxLabel,
      total: round2(total),
    },
    confidence: {
      low: round2(total * (1 - spread)),
      high: round2(total * (1 + spread)),
      spreadPct: spread,
      minItemConfidence: lowConfidence,
      note:
        lowConfidence < 0.55
          ? 'At least one damage line has low vision confidence — verify with a closer photo before approving.'
          : 'Estimate confidence is consistent with the graded damage.',
    },
    excess: round2(excess),
    settlement: round2(settlement),
    claimedAmount: claimed,
    repairToValueRatio: repairToValueRatio ? Number(repairToValueRatio.toFixed(3)) : null,
    writeOffRisk: Boolean(repairToValueRatio && repairToValueRatio > artifact.policy.maxRepairToValueRatio),
    worstSeverity: worst,
    rates: {
      labourRate: artifact.cost.labourRatePerHour,
      paintRate: artifact.cost.paintMaterialRatePerHour,
      taxRate: artifact.cost.taxRate ?? null,
    },
    currencyMultiplier: artifact.cost.regionMultiplier[claim.region] ?? artifact.cost.regionMultiplier.default,
    region: claim.region || 'default',
  };
}

function rank(severity) {
  return severity === 'severe' ? 2 : severity === 'moderate' ? 1 : 0;
}

/** Human-readable cost band used on the dashboard badges (INR). */
export function costBand(total) {
  if (total <= 0) return 'none';
  if (total < 80000) return 'low';
  if (total < 260000) return 'medium';
  if (total < 600000) return 'high';
  return 'very-high';
}

/** Percentage of the estimate that each damage line represents. */
export function costShares(estimate) {
  const total = estimate.totals.total || 1;
  return estimate.items.map((i) => ({ ...i, share: clamp(round2(i.subtotal / total), 0, 1) }));
}
