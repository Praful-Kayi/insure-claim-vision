/**
 * InsureClaim Vision — assessment orchestrator.
 *
 * One call runs the whole machine pipeline over a claim photo and its metadata:
 *
 *   pixels ─► [1] damage localisation + severity grading      (vision.js)
 *          ─► [2] repair cost estimation                     (cost.js)
 *          ─► [3] fraud screening + Shapley explanations     (fraud.js)
 *          ─► [4] routing / authority decision policy         (decision.js)
 *          ─► [5] perceptual photo digest                     (phash.js)
 *
 * The result is the single object persisted as an "assessment" and rendered by the
 * adjuster dashboard. It is deliberately self-describing: model versions, thresholds,
 * per-item cost maths and per-feature fraud contributions all travel with the record so
 * a decision can be audited months later without the model that produced it.
 */

import { ARTIFACT } from '../artifact.js';
import { analyzeDamage } from './vision.js';
import { estimateRepair } from './cost.js';
import { screenFraud, verifyLocalAccuracy } from './fraud.js';
import { decide } from './decision.js';
import { averageHash } from './phash.js';

export * from './vision.js';
export * from './cost.js';
export * from './fraud.js';
export * from './decision.js';
export * from './phash.js';
export { ARTIFACT };

/**
 * @param {{claim:object, image:{width:number,height:number,data:Uint8Array|number[]},
 *          history?:object, artifact?:object, view?:string}} input
 */
export function runAssessment({ claim = {}, image, history = {}, artifact = ARTIFACT, view } = {}) {
  const started = Date.now();
  const chosenView = view || claim.view || 'front';

  const damage = analyzeDamage(image, { view: chosenView, artifact });
  const cost = estimateRepair({ regions: damage.regions, claim, artifact });
  const fraud = screenFraud({
    claim,
    assessment: { regions: damage.regions, overallSeverity: damage.overallSeverity, cost },
    history,
    artifact,
  });
  const decision = decide({ assessment: damage, cost, fraud, claim, artifact });
  const photo = averageHash(image);

  const result = {
    modelVersion: artifact.modelVersion,
    artifactVersion: artifact.artifactVersion,
    generatedAt: new Date().toISOString(),
    latencyMs: Date.now() - started,
    input: {
      imageWidth: damage.image.width,
      imageHeight: damage.image.height,
      view: chosenView,
      pixelDigest: photo.hash,
      regionCount: damage.regions.length,
    },
    damage,
    cost,
    fraud,
    decision,
    photo,
    explanations: {
      vision: {
        method: 'cell-anomaly saliency map (Grad-CAM-style attention overlay)',
        note: 'Heatmap values are the per-cell anomaly score normalised to 0–1 and rendered over the photo.',
      },
      fraud: {
        method: 'exact Shapley decomposition of the additive logistic surrogate',
        localAccuracyVerified: verifyLocalAccuracy(fraud),
      },
    },
  };

  return result;
}

/** Compact list projection used by the claims queue. */
export function summarizeAssessment(assessment) {
  if (!assessment) return null;
  return {
    id: assessment.id,
    createdAt: assessment.createdAt || assessment.generatedAt,
    modelVersion: assessment.modelVersion,
    overallSeverity: assessment.damage?.overallSeverity,
    regionCount: assessment.damage?.regions?.length ?? 0,
    total: assessment.cost?.totals?.total ?? 0,
    currency: assessment.cost?.currency || 'INR',
    fraudScore: assessment.fraud?.score ?? 0,
    fraudBand: assessment.fraud?.band || 'low',
    route: assessment.decision?.route,
    routeLabel: assessment.decision?.routeLabel,
    confidence: assessment.decision?.confidence ?? 0,
    redFlagCount: assessment.fraud?.redFlags?.length ?? 0,
    qualityScore: assessment.damage?.quality?.score ?? 1,
  };
}
