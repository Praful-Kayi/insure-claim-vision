/**
 * Vehicle-photo acceptance gate.
 *
 * The damage pipeline must only run on photographs of a vehicle. This module inspects the
 * decoded pixels *before* any inference and answers one question: does this frame show a car
 * or a car part rather than something else?
 *
 * Design (v2): negative evidence. A real claim photo is a phone picture — it has noise, JPEG
 * artefacts, a bright sky, asphalt, shadows, reflections and often people or clutter in the
 * background. An earlier version demanded large synthetic "smooth painted panel" coverage,
 * which real photographs rarely satisfy, so genuine car photos were rejected. The gate now
 * accepts by default and only refuses a frame when it can point at a specific, measured
 * disqualifier:
 *
 *   1. resolution      — too few pixels to grade damage
 *   2. not_blank       — a flat frame (lens cap, blank wall, pure colour)
 *   3. no_people       — one large contiguous skin region: a selfie/portrait
 *   4. not_document    — a near-white, colourless field: page, receipt, screenshot
 *   5. not_landscape   — bright sky band above busy ground with no vehicle structure
 *   6. vehicle_structure — some surface, edge, gloss or trim evidence exists
 *   7. vehicle_score   — combined evidence clears a deliberately low threshold
 *
 * Honest scope: this is a heuristic screen, not a trained "is this a car" classifier — that is
 * the YOLOv8 detector in `ml/`, whose exported artifact replaces the baseline scorer. It is
 * biased towards accepting: wrongly rejecting an honest claim costs the customer and the
 * adjuster, while a stray wrong photo is caught later by the damage stage finding no regions.
 */

export const GATE_VERSION = 'vehicle-gate-2.0.0';

/** Longest side of the analysis grid. Each grid cell becomes one feature sample. */
const GRID = 72;
/** Minimum edge length, in pixels, for a gradeable claim photo. */
export const MIN_SIDE = 160;

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const round3 = (v) => Math.round(v * 1000) / 1000;

/* ------------------------------------------------------------------ pixel helpers */

function downsample(image, grid = GRID) {
  const { width, height, data } = image;
  const scale = Math.min(1, grid / Math.max(width, height));
  const w = Math.max(8, Math.round(width * scale));
  const h = Math.max(8, Math.round(height * scale));
  const out = new Float32Array(w * h * 3);
  const stepX = width / w;
  const stepY = height / h;

  for (let y = 0; y < h; y++) {
    const y0 = Math.floor(y * stepY);
    const y1 = Math.min(height, Math.max(y0 + 1, Math.floor((y + 1) * stepY)));
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor(x * stepX);
      const x1 = Math.min(width, Math.max(x0 + 1, Math.floor((x + 1) * stepX)));
      let r = 0;
      let g = 0;
      let b = 0;
      let n = 0;
      for (let yy = y0; yy < y1; yy++) {
        const rowBase = yy * width * 4;
        for (let xx = x0; xx < x1; xx++) {
          const i = rowBase + xx * 4;
          r += data[i] || 0;
          g += data[i + 1] || 0;
          b += data[i + 2] || 0;
          n += 1;
        }
      }
      const o = (y * w + x) * 3;
      out[o] = r / n / 255;
      out[o + 1] = g / n / 255;
      out[o + 2] = b / n / 255;
    }
  }
  return { width: w, height: h, data: out };
}

/** Per-cell luminance / saturation / hue / skin mask over the downsampled grid. */
function sampleCells(grid) {
  const { width: w, height: h, data } = grid;
  const n = w * h;
  const lum = new Float32Array(n);
  const sat = new Float32Array(n);
  const hue = new Float32Array(n);
  const skin = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const r = data[i * 3];
    const g = data[i * 3 + 1];
    const b = data[i * 3 + 2];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const delta = max - min;
    lum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sat[i] = max === 0 ? 0 : delta / max;

    let hu = 0;
    if (delta > 1e-6) {
      if (max === r) hu = ((g - b) / delta) % 6;
      else if (max === g) hu = (b - r) / delta + 2;
      else hu = (r - g) / delta + 4;
      hu *= 60;
      if (hu < 0) hu += 360;
    }
    hue[i] = hu;

    // YCbCr skin locus — the classic, deliberately conservative range.
    const R = r * 255;
    const G = g * 255;
    const B = b * 255;
    const cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B;
    const cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B;
    skin[i] = cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173 && lum[i] > 0.18 && lum[i] < 0.95 ? 1 : 0;
  }

  // Sobel gradient magnitude per cell (borders reuse their neighbour).
  const grad = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const at = (xx, yy) => lum[Math.min(h - 1, Math.max(0, yy)) * w + Math.min(w - 1, Math.max(0, xx))];
      const gx =
        -at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1) +
        at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1);
      const gy =
        -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1) +
        at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
      grad[y * w + x] = Math.hypot(gx, gy) / 4;
    }
  }

  return { width: w, height: h, lum, sat, hue, skin, grad, count: n };
}

/** Largest 4-connected skin region, as a fraction of the frame (a face/neck blob). */
function largestSkinBlob(skin, w, h) {
  const seen = new Uint8Array(skin.length);
  let best = 0;
  for (let start = 0; start < skin.length; start++) {
    if (!skin[start] || seen[start]) continue;
    let size = 0;
    const stack = [start];
    seen[start] = 1;
    while (stack.length) {
      const i = stack.pop();
      size += 1;
      const x = i % w;
      const y = (i - x) / w;
      const neighbours = [
        x > 0 ? i - 1 : -1,
        x < w - 1 ? i + 1 : -1,
        y > 0 ? i - w : -1,
        y < h - 1 ? i + w : -1,
      ];
      for (const j of neighbours) {
        if (j >= 0 && skin[j] && !seen[j]) {
          seen[j] = 1;
          stack.push(j);
        }
      }
    }
    if (size > best) best = size;
  }
  return best / skin.length;
}

/* ------------------------------------------------------------------ features */

function computeFeatures(image) {
  const cells = sampleCells(downsample(image));
  const { width: w, height: h, lum, sat, hue, skin, grad, count } = cells;

  let skinCount = 0;
  let whiteCount = 0;
  let midtoneCount = 0;
  let darkCount = 0;
  let glossCount = 0;
  let panelCount = 0;
  let edgeCells = 0;
  let satSum = 0;
  let lumSum = 0;
  let skyCount = 0;

  const hueBins = new Array(18).fill(0);
  let hueWeight = 0;

  for (let i = 0; i < count; i++) {
    const L = lum[i];
    const S = sat[i];
    const E = grad[i];
    skinCount += skin[i];
    satSum += S;
    lumSum += L;
    if (L > 0.86 && S < 0.12) whiteCount += 1;
    if (L < 0.10) darkCount += 1;
    if (L > 0.25 && L < 0.75) midtoneCount += 1;

    // Sky, an overcast white field or paper: bright and colourless, or bright saturated blue.
    const skyLike = (L > 0.86 && S < 0.12) || (L > 0.62 && S > 0.12 && hue[i] > 185 && hue[i] < 262);
    if (skyLike) skyCount += 1;

    // Specular highlight on paint or glass: bright, slightly saturated, smooth — but not sky.
    if (L > 0.70 && S > 0.05 && E < 0.10 && !skyLike) glossCount += 1;

    // Body panel: smooth painted metal. Saturated paint, or a shaded mid/dark tone.
    // Bright colourless cells are excluded — that is sky, a white wall or paper, not paint.
    if (E < 0.045 && L > 0.05 && L < 0.92 && !skyLike && (S > 0.06 || L < 0.70)) panelCount += 1;

    if (E > 0.10) edgeCells += 1;
    if (S > 0.15) {
      const bin = Math.min(17, Math.floor(hue[i] / 20));
      hueBins[bin] += 1;
      hueWeight += 1;
    }
  }

  const meanLum = lumSum / count;
  let variance = 0;
  for (let i = 0; i < count; i++) variance += (lum[i] - meanLum) ** 2;
  const lumStd = Math.sqrt(variance / count);

  const hueCount = hueBins.filter((v) => hueWeight > 0 && v / hueWeight >= 0.06).length;

  // Sky-over-ground scenery: a flat bright top band above a busy lower band.
  const topRows = Math.max(1, Math.floor(h * 0.3));
  const bottomStart = Math.floor(h * 0.55);
  let topFlat = 0;
  let topCells = 0;
  let topSky = 0;
  let bottomEdge = 0;
  let bottomCells = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (y < topRows) {
        topCells += 1;
        if (grad[i] < 0.04) topFlat += 1;
        const L = lum[i];
        const S = sat[i];
        const blueish = hue[i] > 185 && hue[i] < 262 && S > 0.12 && L > 0.55;
        if (blueish || (L > 0.80 && S < 0.12)) topSky += 1;
      } else if (y >= bottomStart) {
        bottomCells += 1;
        if (grad[i] > 0.16) bottomEdge += 1;
      }
    }
  }
  const topFlatRatio = topFlat / Math.max(1, topCells);
  const skyRatio = topSky / Math.max(1, topCells);
  const bottomEdgeRatio = bottomEdge / Math.max(1, bottomCells);

  const skinFraction = skinCount / count;
  const skinBlobFraction = largestSkinBlob(skin, w, h);
  const whiteFraction = whiteCount / count;
  const midtoneFraction = midtoneCount / count;
  const darkFraction = darkCount / count;
  const glossFraction = glossCount / count;
  const panelFraction = panelCount / count;
  const edgeDensity = edgeCells / count;
  const meanSat = satSum / count;
  const skyFraction = skyCount / count;

  // A person: one large contiguous skin region (face + neck) rather than a hand or a face in
  // the background of a car photo.
  const personScore = clamp01((skinBlobFraction - 0.10) / 0.20);
  // A page, receipt or screenshot: a large near-white field with no colour, few mid-tones and
  // no specular highlights. A white car keeps shading and reflections, so it escapes.
  const paperField =
    clamp01((whiteFraction - 0.42) / 0.28) *
    (1 - clamp01(meanSat / 0.10)) *
    (1 - clamp01(midtoneFraction / 0.30)) *
    (1 - clamp01(glossFraction / 0.012));
  // Text on paper: a big colourless white field broken up by many thin edges and, crucially,
  // no specular highlight anywhere — paint reflects light, paper does not.
  const textOnPaper =
    clamp01((whiteFraction - 0.50) / 0.20) *
    (1 - clamp01(meanSat / 0.06)) *
    (1 - clamp01(glossFraction / 0.02)) *
    clamp01((edgeDensity - 0.04) / 0.10);
  const documentScore = Math.max(paperField, textOnPaper);
  // Scenery: bright sky band above textured ground, with no vehicle structure in frame.
  // The panel and dark-trim terms keep a real car in frame — even a distant or partly
  // cropped one — from being mistaken for a landscape.
  const landscapeScore = Math.max(
    clamp01((skyRatio - 0.35) / 0.4) *
      clamp01((topFlatRatio - 0.4) / 0.35) *
      clamp01((bottomEdgeRatio - 0.15) / 0.3) *
      (1 - clamp01(panelFraction / 0.15)) *
      (1 - clamp01(darkFraction / 0.06)) *
      (1 - clamp01(glossFraction / 0.03)),
    // A large bright sky area with no painted surface, trim or reflection below it. This does
    // not depend on cell-level texture, which downsampling can smooth away in foliage.
    clamp01((skyFraction - 0.25) / 0.15) *
      (1 - clamp01(panelFraction / 0.25)) *
      (1 - clamp01(darkFraction / 0.06)) *
      (1 - clamp01(glossFraction / 0.03))
  );
  // Blank frame or single-colour wall.
  const flatScore = lumStd < 0.012 && edgeDensity < 0.015 ? 1 : 0;

  // Positive vehicle evidence, each term generous so real photographs clear it easily.
  const vehicleEvidence = Math.max(
    clamp01(panelFraction / 0.25),
    clamp01(glossFraction / 0.02),
    clamp01(edgeDensity / 0.12),
    clamp01(darkFraction / 0.15),
    clamp01(meanSat / 0.18)
  );

  const score = clamp01(
    0.30 +
      0.34 * clamp01(panelFraction / 0.28) +
      0.16 * clamp01(glossFraction / 0.02) +
      0.14 * clamp01(edgeDensity / 0.12) +
      0.10 * clamp01(darkFraction / 0.20) -
      0.90 * personScore -
      0.85 * documentScore -
      0.95 * flatScore -
      0.85 * landscapeScore
  );

  return {
    grid: { cols: w, rows: h },
    skinFraction,
    skinBlobFraction,
    whiteFraction,
    midtoneFraction,
    darkFraction,
    glossFraction,
    panelFraction,
    edgeDensity,
    meanSat,
    meanLum,
    lumStd,
    hueCount,
    skyFraction,
    personScore,
    documentScore,
    landscapeScore,
    flatScore,
    vehicleEvidence,
    score,
  };
}

/* ------------------------------------------------------------------ gate */

/**
 * Decide whether a decoded claim photo may enter the damage pipeline.
 *
 * @param {{width:number,height:number,data:Uint8Array|number[]}} image decoded RGBA pixels
 * @param {{threshold?:number}} [options]
 * @returns {{accepted:boolean, score:number, threshold:number, gateVersion:string,
 *            reasons:Array<{code:string,label:string,detail:string}>,
 *            checks:Array<{id:string,label:string,passed:boolean,detail:string}>,
 *            features:object, summary:string}}
 */
export function validateVehiclePhoto(image, { threshold = 0.30 } = {}) {
  if (!image || !Number.isFinite(image.width) || !Number.isFinite(image.height) || !image.data) {
    throw new Error('validateVehiclePhoto requires a decoded image {width, height, data}.');
  }
  const features = computeFeatures(image);
  const minSide = Math.min(image.width, image.height);
  const pct = (v) => `${(v * 100).toFixed(1)}%`;

  const checks = [
    {
      id: 'resolution',
      label: 'Enough resolution to grade damage',
      passed: minSide >= MIN_SIDE,
      detail: `${image.width}×${image.height}px — needs at least ${MIN_SIDE}px on the short side.`,
    },
    {
      id: 'not_blank',
      label: 'Frame is not blank or empty',
      passed: features.flatScore === 0,
      detail: `Brightness spread ${features.lumStd.toFixed(3)}, edge density ${pct(features.edgeDensity)}.`,
    },
    {
      id: 'no_people',
      label: 'No person or selfie detected',
      passed: features.skinBlobFraction < 0.30 && features.personScore < 0.85,
      detail: `Largest skin-tone region ${pct(features.skinBlobFraction)} of the frame (${pct(
        features.skinFraction
      )} overall).`,
    },
    {
      id: 'not_document',
      label: 'Not a document, receipt or screenshot',
      passed: features.documentScore < 0.55,
      detail: `Near-white field ${pct(features.whiteFraction)}, colour ${pct(
        features.meanSat
      )}, mid-tones ${pct(features.midtoneFraction)}.`,
    },
    {
      id: 'not_landscape',
      label: 'Not a landscape or scenery shot',
      passed: features.landscapeScore < 0.25,
      detail: `Sky/ground separation score ${features.landscapeScore.toFixed(2)}.`,
    },
    {
      id: 'vehicle_structure',
      label: 'Vehicle surface, trim or glass detected',
      passed: features.vehicleEvidence >= 0.30,
      detail: `Panel ${pct(features.panelFraction)}, specular ${pct(features.glossFraction)}, edges ${pct(
        features.edgeDensity
      )}, dark trim ${pct(features.darkFraction)}, colour ${pct(features.meanSat)}.`,
    },
    {
      id: 'vehicle_score',
      label: 'Overall vehicle evidence',
      passed: features.score >= threshold,
      detail: `Vehicle evidence score ${features.score.toFixed(2)} (threshold ${threshold.toFixed(2)}).`,
    },
  ];

  const failed = checks.filter((c) => !c.passed);
  const accepted = failed.length === 0;

  const reasons = failed.map((c) => ({
    code: c.id,
    label: c.label,
    detail: c.detail,
  }));

  return {
    accepted,
    score: round3(features.score),
    threshold,
    gateVersion: GATE_VERSION,
    checks,
    reasons,
    features: {
      skinFraction: round3(features.skinFraction),
      skinBlobFraction: round3(features.skinBlobFraction),
      whiteFraction: round3(features.whiteFraction),
      panelFraction: round3(features.panelFraction),
      glossFraction: round3(features.glossFraction),
      edgeDensity: round3(features.edgeDensity),
      darkFraction: round3(features.darkFraction),
      skyFraction: round3(features.skyFraction),
      meanSaturation: round3(features.meanSat),
      midtoneFraction: round3(features.midtoneFraction),
      brightnessSpread: round3(features.lumStd),
      documentScore: round3(features.documentScore),
      landscapeScore: round3(features.landscapeScore),
      hueCount: features.hueCount,
      vehicleEvidence: round3(features.vehicleEvidence),
    },
    summary: accepted
      ? `Vehicle photo accepted — evidence score ${features.score.toFixed(2)}, ${pct(
          features.panelFraction
        )} painted surface, ${pct(features.edgeDensity)} structural edges.`
      : `Rejected: ${failed.map((c) => c.label.toLowerCase()).join(', ')}.`,
  };
}

/** Thrown-shape helper for API layers that want a 422 with reasons. */
export class NotVehiclePhotoError extends Error {
  constructor(result) {
    super(result.summary);
    this.name = 'NotVehiclePhotoError';
    this.result = result;
  }
}
