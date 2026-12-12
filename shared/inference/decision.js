/**
 * Stage 4 — decision policy (the human-in-the-loop router).
 *
 * Combines vision severity, priced cost and fraud risk into a routing recommendation.
 * The machine never pays a claim: it produces a recommendation, the evidence behind it,
 * and the minimum human authority required. Every threshold lives in the artifact so
 * underwriting/claims governance can tune it without a code change.
 */

import { ARTIFACT } from '../artifact.js';

const round2 = (v) => Math.round(v * 100) / 100;

/**
 * @param {{assessment:object, cost:object, fraud:object, claim?:object, artifact?:object}} input
 */
export function decide({ assessment, cost, fraud, claim = {}, artifact = ARTIFACT }) {
  const policy = artifact.policy;
  const total = cost?.totals?.total ?? 0;
  const claimed = Number(claim.claimedAmount) || total;
  const reasons = [];
  const add = (code, label, detail, severity = 'info') => reasons.push({ code, label, detail, severity });

  const criticalFlags = (fraud?.redFlags || []).filter((f) => f.severity === 'critical');
  const highFlags = (fraud?.redFlags || []).filter((f) => f.severity === 'high');

  let route = 'adjuster_review';

  if (criticalFlags.length || (fraud?.score ?? 0) >= policy.siuReferralFraud) {
    route = 'siu_referral';
    add('fraud_threshold', 'Refer to Special Investigations Unit',
      criticalFlags.length
        ? `Critical rule hit: ${criticalFlags.map((f) => f.label).join('; ')}.`
        : `Fraud risk ${(fraud.score * 100).toFixed(1)}% is at or above the SIU threshold of ${(policy.siuReferralFraud * 100).toFixed(0)}%.`,
      'critical');
  } else if (cost?.writeOffRisk) {
    route = 'senior_review';
    add('write_off', 'Senior review — potential write-off',
      `Repair estimate is ${(cost.repairToValueRatio * 100).toFixed(0)}% of the vehicle value (limit ${(policy.maxRepairToValueRatio * 100).toFixed(0)}%).`,
      'high');
  } else if (total > policy.seniorReviewAboveAmount) {
    route = 'senior_review';
    add('value_threshold', 'Senior review — above adjuster authority',
      `Estimate ${fmt(total, cost?.currency)} exceeds the ${fmt(policy.seniorReviewAboveAmount, cost?.currency)} adjuster limit.`,
      'medium');
  } else if (
    total <= policy.autoApproveMaxAmount &&
    (fraud?.score ?? 1) <= policy.autoApproveMaxFraud &&
    assessment?.overallSeverity === 'minor' &&
    !highFlags.length
  ) {
    route = 'auto_approve';
    add('straight_through', 'Straight-through eligible',
      `Low-cost (${fmt(total, cost?.currency)}), minor damage and fraud risk ${(fraud.score * 100).toFixed(1)}% — safe to fast-track for adjuster approval.`);
  } else {
    route = 'adjuster_review';
    add('standard_review', 'Standard adjuster review',
      `Estimate ${fmt(total, cost?.currency)}, worst grade ${assessment?.overallSeverity || 'none'}, fraud risk ${(fraud?.score * 100 || 0).toFixed(1)}%.`);
  }

  if (!assessment?.regions?.length) {
    add('no_damage', 'No damage detected in the supplied photo',
      'The vision stage found no damage region — request additional evidence before paying.', 'high');
  }
  if (cost?.confidence?.minItemConfidence < 0.55) {
    add('low_vision_confidence', 'Low vision confidence on at least one line',
      'At least one repair line is based on a low-confidence detection.', 'medium');
  }
  if (claimed > total * 1.15) {
    add('amount_above_estimate', 'Claimed amount above the assessed cost',
      `Claimed ${fmt(claimed, cost?.currency)} vs assessed ${fmt(total, cost?.currency)} (${round2((claimed / Math.max(1, total) - 1) * 100)}% higher).`, 'medium');
  }
  if (claimed < total * 0.85 && claimed > 0) {
    add('amount_below_estimate', 'Claimed amount below the assessed cost',
      `The insured claimed ${fmt(claimed, cost?.currency)}; the assessed repair is ${fmt(total, cost?.currency)}. Check for unreported damage.`, 'low');
  }
  if (cost?.items?.some((i) => i.unpriced)) {
    add('unpriced_part', 'A detected part is not in the price catalogue',
      'Manual pricing required for at least one detected part.', 'medium');
  }

  // The recommendation never exceeds what the insured asked for unless the damage
  // evidence supports more, in which case the adjuster is prompted to confirm.
  const recommendedAmount = round2(Math.min(claimed || total, total));
  const authority = {
    auto_approve: 'Adjuster (1-click)',
    adjuster_review: 'Adjuster',
    senior_review: 'Senior adjuster / team leader',
    siu_referral: 'SIU investigator + adjuster',
  }[route];

  const confidence = round2(
    Math.max(0.2, Math.min(0.97,
      (assessment?.quality?.score ?? 0.7) * 0.35 +
        (assessment?.regions?.length ? averageConfidence(assessment.regions) : 0.3) * 0.4 +
        (1 - (fraud?.score ?? 0.5)) * 0.25))
  );

  return {
    route,
    routeLabel: {
      auto_approve: 'Straight-through eligible',
      adjuster_review: 'Adjuster review',
      senior_review: 'Senior review',
      siu_referral: 'SIU referral',
    }[route],
    authorityRequired: authority,
    recommendation: route === 'siu_referral' ? 'hold_for_investigation' : 'approve',
    recommendedAmount,
    claimedAmount: claimed || null,
    difference: round2((claimed || total) - total),
    currency: cost?.currency || artifact.currency,
    confidence,
    reasons,
    blockingIssues: reasons.filter((r) => r.severity === 'critical' || r.severity === 'high').map((r) => r.label),
    policy: {
      autoApproveMaxAmount: policy.autoApproveMaxAmount,
      autoApproveMaxFraud: policy.autoApproveMaxFraud,
      seniorReviewAboveAmount: policy.seniorReviewAboveAmount,
      siuReferralFraud: policy.siuReferralFraud,
      maxRepairToValueRatio: policy.maxRepairToValueRatio,
    },
  };
}

function averageConfidence(regions) {
  return regions.reduce((a, r) => a + r.confidence, 0) / regions.length;
}

function fmt(amount, currency = 'GBP') {
  return `${currency === 'GBP' ? '£' : ''}${Number(amount || 0).toLocaleString('en-GB', { maximumFractionDigits: 0 })}`;
}
