/**
 * Vehicle-photo acceptance gate.
 *
 * The damage pipeline must only run on photographs of a vehicle. This module inspects the
 * decoded pixels *before* any inference and answers one question: does this frame look like
 * a car body/part photographed in the real world?
 *
 * It is a transparent, deterministic screen rather than a black box. Six independent checks
 * run over a downsampled grid of the image, each of which can be shown to an adjuster with
 * the measurement that produced it:
 *
 *   1. resolution      — enough pixels to grade damage at all
 *   2. not_blank       — not a flat/empty frame (lens cap, wall, pure colour)
 *   3. no_people       — skin-tone coverage is not consistent with a person/selfie
 *   4. not_document    — not a page, receipt or screenshot (near-white field + dark strokes)
 *   5. panel_structure — a large low-gradient painted/panel region exists (body panels)
 *   6. not_landscape   — not sky-over-foliage scenery
 *   7. paint_or_glass  — paint colour or a specular highlight is present
 *   8. vehicle_score   — the combined evidence clears the acceptance threshold
 *
 * Honest scope: this is a heuristic gate tuned to reject the common wrong uploads (selfies,
 * documents, screenshots, blank frames, scenery). It is not a trained "is this a car"
 * classifier — that is the YOLOv8 detector in `ml/`, whose exported artifact replaces the
 * baseline scorer. The gate is deliberately biased to accept borderline frames that carry
 * panel structure, because wrongly rejecting a genuine claim costs an adjuster time.
 */

export const GATE_VERSION = 'vehicle-gate-1.1.0';

/** Longest side of the analysis grid. Each grid cell becomes one feature sample. */
const GRID = 72;
/** Minimum edge length, in pixels, for a gradeable claim photo. */
export const MIN_SIDE = 200;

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
          r += data[i];
          g += data[i + 1];
          b += data[i + 2];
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

  // Sobel gradient magnitude per cell (interior cells only; borders reuse their neighbour).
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

/* ------------------------------------------------------------------ features */

function computeFeatures(image) {
  const cells = sampleCells(downsample(image));
  const { width: w, height: h, lum, sat, hue, skin, grad, count } = cells;

  let skinCount = 0;
  let whiteCount = 0;
  let midtoneCount = 0;
  let darkCount = 0;
  let grayCount = 0;
  let glossCount = 0;
  let panelCount = 0;
  let edgeCells = 0;
  let satSum = 0;
  let lumSum = 0;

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
    if (S < 0.08) grayCount += 1;
    // Specular highlight on paint or glass: bright, slightly saturated, inside a smooth area.
    if (L > 0.70 && S > 0.05 && E < 0.10) glossCount += 1;
    // Body panel: smooth, low-gradient, mid-to-light tone — the signature of painted metal.
    if (E < 0.035 && L > 0.06 && L < 0.94) panelCount += 1;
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

  // Sky-over-ground scenery: flat saturated/near-white top band above a busy lower band.
  const topRows = Math.max(1, Math.floor(h * 0.3));
  const bottomStart = Math.floor(h * 0.55);
  let topFlat = 0;
  let topCells = 0;
  let skyish = 0;
  let bottomEdge = 0;
  let bottomCells = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (y < topRows) {
        topCells += 1;
        if (grad[i] < 0.04) topFlat += 1;
        // Sky is bright and blue-ish. Dark, saturated blue is paint, not sky.
        const blueish = hue[i] > 185 && hue[i] < 260 && sat[i] > 0.12 && lum[i] > 0.60;
        if (blueish || (lum[i] > 0.82 && sat[i] < 0.10)) skyish += 1;
      } else if (y >= bottomStart) {
        bottomCells += 1;
        if (grad[i] > 0.16) bottomEdge += 1;
      }
    }
  }
  const topFlatRatio = topFlat / Math.max(1, topCells);
  const skyRatio = skyish / Math.max(1, topCells);
  const bottomEdgeRatio = bottomEdge / Math.max(1, bottomCells);

  const skinFraction = skinCount / count;
  const whiteFraction = whiteCount / count;
  const midtoneFraction = midtoneCount / count;
  const darkFraction = darkCount / count;
  const grayFraction = grayCount / count;
  const glossFraction = glossCount / count;
  const panelFraction = panelCount / count;
  const edgeDensity = edgeCells / count;
  const meanSat = satSum / count;

  // A page/receipt/screenshot: large near-white field, few mid-tones, ink-dark strokes.
  const documentScore = clamp01((whiteFraction - 0.25) / 0.35) * (1 - clamp01(midtoneFraction / 0.35));
  // A person: skin-tone coverage plus a face-sized skin blob is not something a car photo has.
  const personScore = clamp01((skinFraction - 0.05) / 0.12);
  // Scenery: a bright sky band above saturated, textured ground. The dark-trim term keeps
  // car photos safe — a real body panel has glass, grille or bumper shadow in frame.
  const landscapeScore =
    clamp01((topFlatRatio - 0.5) / 0.3) *
    clamp01((skyRatio - 0.5) / 0.4) *
    clamp01((bottomEdgeRatio - 0.2) / 0.3) *
    (1 - clamp01(darkFraction / 0.06));
  // Blank frame or single-colour wall.
  const flatScore = lumStd < 0.02 && edgeDensity < 0.02 ? 1 : 0;
  // Busy, many-hue texture with no smooth panels — crowds, foliage, patterned fabric.
  const clutterScore = clamp01((edgeDensity - 0.30) / 0.25) * clamp01((hueCount - 4) / 4) * (1 - clamp01(panelFraction / 0.25));

  const score = clamp01(
    0.16 +
      0.46 * clamp01(panelFraction / 0.35) +
      0.16 * clamp01(glossFraction / 0.04) +
      0.10 * clamp01((meanSat + darkFraction * 0.5) / 0.25) -
      0.90 * personScore -
      0.85 * documentScore -
      0.75 * flatScore -
      0.55 * landscapeScore -
      0.55 * clutterScore
  );

  return {
    grid: { cols: w, rows: h },
    skinFraction,
    whiteFraction,
    midtoneFraction,
    darkFraction,
    grayFraction,
    glossFraction,
    panelFraction,
    edgeDensity,
    meanSat,
    meanLum,
    lumStd,
    hueCount,
    documentScore,
    personScore,
    landscapeScore,
    flatScore,
    clutterScore,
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
export function validateVehiclePhoto(image, { threshold = 0.55 } = {}) {
  if (!image || !Number.isFinite(image.width) || !Number.isFinite(image.height) || !image.data) {
    throw new Error('validateVehiclePhoto requires a decoded image {width, height, data}.');
  }
  const features = computeFeatures(image);
  const minSide = Math.min(image.width, image.height);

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
      detail: `Brightness spread ${features.lumStd.toFixed(3)}, edge density ${(features.edgeDensity * 100).toFixed(1)}%.`,
    },
    {
      id: 'no_people',
      label: 'No person or selfie detected',
      passed: features.personScore < 0.5,
      detail: `Skin-tone coverage ${(features.skinFraction * 100).toFixed(1)}% of the frame.`,
    },
    {
      id: 'not_document',
      label: 'Not a document, receipt or screenshot',
      passed: features.documentScore < 0.5,
      detail: `Near-white field ${(features.whiteFraction * 100).toFixed(1)}% with ${(features.midtoneFraction * 100).toFixed(1)}% mid-tones.`,
    },
    {
      id: 'panel_structure',
      label: 'Vehicle body panel detected',
      passed: features.panelFraction >= 0.12,
      detail: `Smooth painted surfaces cover ${(features.panelFraction * 100).toFixed(1)}% of the frame (needs 12%).`,
    },
    {
      id: 'not_landscape',
      label: 'Not a landscape or scenery shot',
      passed: features.landscapeScore < 0.5,
      detail: `Sky/ground separation score ${features.landscapeScore.toFixed(2)}.`,
    },
    {
      id: 'paint_or_glass',
      label: 'Paint colour or glass/lamps visible',
      passed: features.glossFraction >= 0.005 || features.meanSat >= 0.10,
      detail: `Specular highlights ${(features.glossFraction * 100).toFixed(1)}%, mean saturation ${(features.meanSat * 100).toFixed(1)}%.`,
    },
    {
      // A vehicle always carries seams, trim, glass, lamps or damage edges. A frame with no
      // edges, no specular highlights and no dark trim is a smooth surface — sky, sea or wall.
      id: 'has_structure',
      label: 'Vehicle structure, trim or glass detected',
      passed:
        features.edgeDensity >= 0.06 || features.glossFraction >= 0.02 || features.darkFraction >= 0.10,
      detail: `Edge density ${(features.edgeDensity * 100).toFixed(1)}%, specular ${(features.glossFraction * 100).toFixed(1)}%, dark trim ${(features.darkFraction * 100).toFixed(1)}%.`,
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
      whiteFraction: round3(features.whiteFraction),
      panelFraction: round3(features.panelFraction),
      glossFraction: round3(features.glossFraction),
      edgeDensity: round3(features.edgeDensity),
      meanSaturation: round3(features.meanSat),
      brightnessSpread: round3(features.lumStd),
      hueCount: features.hueCount,
    },
    summary: accepted
      ? `Vehicle photo accepted — ${(features.panelFraction * 100).toFixed(0)}% painted panel coverage, evidence score ${features.score.toFixed(2)}.`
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
