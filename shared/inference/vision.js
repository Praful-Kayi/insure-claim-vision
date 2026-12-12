/**
 * Stage 1 of the InsureClaim Vision pipeline — damage localisation & severity grading.
 *
 * The function below is the runtime twin of the trained detector: it consumes raw
 * RGBA pixels (decoded in the browser from the claim photo, or in tests from a
 * synthetic buffer) and returns region proposals with part assignments, severity
 * grades, confidences, a segmentation-mask cell list and an attention heatmap.
 *
 * Pipeline
 *   pixels → luminance/chroma planes → 8x8 cell feature grid
 *          → robust z-normalisation → weighted anomaly score
 *          → smoothing → threshold → connected components (8-connectivity)
 *          → bounding-box merge → part prior → severity grade
 *
 * `ml/train/train_detector.py` (YOLOv8) and `ml/train/train_severity.py` (PyTorch
 * CNN + Grad-CAM) produce the same output contract, so the API, dashboard and
 * audit trail do not change when a trained checkpoint is swapped in.
 */

import { ARTIFACT } from '../artifact.js';

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** Median of a numeric array (non-destructive). */
export function median(values) {
  if (!values.length) return 0;
  const sorted = Float64Array.from(values).sort();
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Median absolute deviation — a outlier-robust spread estimator. */
export function mad(values, med = median(values)) {
  if (!values.length) return 0;
  const dev = values.map((v) => Math.abs(v - med));
  return median(dev);
}

/**
 * Build the per-cell feature grid: edge energy, texture roughness, tone deviation,
 * chroma (paint scuff) and red-excess (rust / primer showing through).
 */
export function extractCells(image, cellSize = ARTIFACT.detector.cellSize) {
  const { width, height, data } = image;
  const cols = Math.max(1, Math.floor(width / cellSize));
  const rows = Math.max(1, Math.floor(height / cellSize));
  const n = width * height;

  const lum = new Float32Array(n);
  const chroma = new Float32Array(n);
  const rust = new Float32Array(n);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    chroma[i] = max - min;
    rust[i] = clamp(r - (g + b) / 2, 0, 255);
  }

  const cellCount = cols * rows;
  const edge = new Float32Array(cellCount);
  const texture = new Float32Array(cellCount);
  const tone = new Float32Array(cellCount);
  const chromaMean = new Float32Array(cellCount);
  const rustMean = new Float32Array(cellCount);
  const lumMean = new Float32Array(cellCount);

  for (let cy = 0; cy < rows; cy++) {
    for (let cx = 0; cx < cols; cx++) {
      let sumL = 0;
      let sumL2 = 0;
      let sumEdge = 0;
      let sumChroma = 0;
      let sumRust = 0;
      let count = 0;
      const x0 = cx * cellSize;
      const y0 = cy * cellSize;
      for (let y = y0; y < y0 + cellSize && y < height; y++) {
        for (let x = x0; x < x0 + cellSize && x < width; x++) {
          const i = y * width + x;
          const l = lum[i];
          sumL += l;
          sumL2 += l * l;
          sumChroma += chroma[i];
          sumRust += rust[i];
          const xl = x > 0 ? lum[i - 1] : l;
          const xr = x < width - 1 ? lum[i + 1] : l;
          const yu = y > 0 ? lum[i - width] : l;
          const yd = y < height - 1 ? lum[i + width] : l;
          sumEdge += Math.abs(xr - xl) + Math.abs(yd - yu);
          count++;
        }
      }
      const idx = cy * cols + cx;
      const meanL = sumL / Math.max(1, count);
      lumMean[idx] = meanL;
      edge[idx] = sumEdge / Math.max(1, count);
      texture[idx] = Math.sqrt(Math.max(0, sumL2 / Math.max(1, count) - meanL * meanL));
      chromaMean[idx] = sumChroma / Math.max(1, count);
      rustMean[idx] = sumRust / Math.max(1, count);
      tone[idx] = meanL;
    }
  }

  return { cols, rows, cellSize, width, height, edge, texture, tone, chroma: chromaMean, rust: rustMean, lumMean };
}

/** Robust z-score transform: (v - median) / (1.4826 * MAD). */
export function robustZ(values) {
  const med = median(values);
  const spread = 1.4826 * mad(values, med);
  const scale = spread > 1e-6 ? spread : Math.max(1e-6, standardDeviation(values));
  return { z: Array.from(values, (v) => (v - med) / scale), med, scale };
}

export function standardDeviation(values) {
  if (!values.length) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length;
  return Math.sqrt(variance);
}

const posNorm = (z) => clamp(z, 0, 3) / 3;
const absNorm = (z) => clamp(Math.abs(z), 0, 3) / 3;

/** Weighted anomaly score per cell (0..1) plus the raw normalised feature maps. */
export function scoreCells(cells, artifact = ARTIFACT) {
  const w = artifact.detector.featureWeights;
  const edgeZ = robustZ(cells.edge);
  const textureZ = robustZ(cells.texture);
  const toneZ = robustZ(cells.tone);
  const chromaZ = robustZ(cells.chroma);
  const rustZ = robustZ(cells.rust);

  const total = w.edge + w.texture + w.tone + w.chroma + w.rust;
  const scores = new Float32Array(cells.cols * cells.rows);
  for (let i = 0; i < scores.length; i++) {
    scores[i] =
      (w.edge * posNorm(edgeZ.z[i]) +
        w.texture * posNorm(textureZ.z[i]) +
        w.tone * absNorm(toneZ.z[i]) +
        w.chroma * absNorm(chromaZ.z[i]) +
        w.rust * posNorm(rustZ.z[i])) /
      total;
  }
  return {
    scores,
    maps: {
      edge: Array.from(edgeZ.z, posNorm),
      texture: Array.from(textureZ.z, posNorm),
      tone: Array.from(toneZ.z, absNorm),
      chroma: Array.from(chromaZ.z, absNorm),
      rust: Array.from(rustZ.z, posNorm),
    },
  };
}

/** 3x3 box blur over the cell grid — removes single-cell sensor noise. */
export function smoothGrid(grid, cols, rows, passes = 1) {
  let src = Float32Array.from(grid);
  let dst = new Float32Array(src.length);
  for (let pass = 0; pass < passes; pass++) {
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        let sum = 0;
        let count = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            const ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
            sum += src[ny * cols + nx];
            count++;
          }
        }
        dst[y * cols + x] = sum / count;
      }
    }
    const tmp = src;
    src = dst;
    dst = tmp;
  }
  return src;
}

/** 8-connectivity connected-component labelling over the thresholded cell mask. */
export function labelComponents(mask, cols, rows) {
  const seen = new Uint8Array(mask.length);
  const comps = [];
  const stack = [];
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || seen[start]) continue;
    const cells = [];
    stack.length = 0;
    stack.push(start);
    seen[start] = 1;
    while (stack.length) {
      const idx = stack.pop();
      cells.push(idx);
      const x = idx % cols;
      const y = (idx / cols) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue;
          const nIdx = ny * cols + nx;
          if (mask[nIdx] && !seen[nIdx]) {
            seen[nIdx] = 1;
            stack.push(nIdx);
          }
        }
      }
    }
    comps.push(boundsOf(cells, cols));
  }
  return comps;
}

function boundsOf(cells, cols) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const idx of cells) {
    const x = idx % cols;
    const y = (idx / cols) | 0;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return { cells, minX, minY, maxX, maxY };
}

/** Merge components whose bounding boxes are within `gap` cells of each other. */
export function mergeComponents(comps, gap = 1) {
  const out = comps.map((c) => ({ ...c, cells: [...c.cells] }));
  let merged = true;
  while (merged) {
    merged = false;
    outer: for (let i = 0; i < out.length; i++) {
      for (let j = i + 1; j < out.length; j++) {
        const a = out[i];
        const b = out[j];
        if (
          a.minX - gap <= b.maxX &&
          b.minX - gap <= a.maxX &&
          a.minY - gap <= b.maxY &&
          b.minY - gap <= a.maxY
        ) {
          out[i] = boundsOf([...a.cells, ...b.cells], Math.max(a.maxX, b.maxX) + 1);
          out.splice(j, 1);
          merged = true;
          break outer;
        }
      }
    }
  }
  return out;
}

/** Gaussian-proximity assignment of a region centroid to a vehicle part. */
export function assignPart(cx, cy, view = 'front', artifact = ARTIFACT) {
  const table = artifact.parts.views[view] || artifact.parts.views.front;
  const sigma = artifact.parts.proximitySigma;
  let best = { part: 'front_door', score: 0 };
  for (const entry of table) {
    for (const [ax, ay] of entry.anchors) {
      const d2 = (cx - ax) ** 2 + (cy - ay) ** 2;
      const s = Math.exp(-d2 / (2 * sigma * sigma));
      if (s > best.score) best = { part: entry.part, score: s };
    }
  }
  return best;
}

/** Grade a region as minor / moderate / severe from its saliency statistics. */
export function gradeSeverity({ peak, areaFraction, roughness }, artifact = ARTIFACT) {
  const d = artifact.detector;
  const w = d.severityWeights;
  const peakN = clamp((peak - d.thresholdFloor) / Math.max(1e-6, 1 - d.thresholdFloor), 0, 1);
  const areaN = clamp(areaFraction / d.referenceAreaFraction, 0, 1);
  const roughN = clamp(roughness / 3, 0, 1);
  const score = w.peak * peakN + w.area * areaN + w.roughness * roughN;
  const severity = score >= d.severityThresholds.severe ? 'severe' : score >= d.severityThresholds.moderate ? 'moderate' : 'minor';
  return { score: Number(score.toFixed(4)), severity, components: { peak: peakN, area: areaN, roughness: roughN } };
}

/**
 * Full localisation + grading pass.
 *
 * @param {{width:number,height:number,data:Uint8Array|number[]}} image RGBA pixels
 * @param {{view?:'front'|'rear'|'side', artifact?:object}} options
 */
export function analyzeDamage(image, options = {}) {
  const artifact = options.artifact || ARTIFACT;
  const view = options.view || 'front';
  const d = artifact.detector;

  if (!image || !image.width || !image.height || !image.data) {
    throw new Error('analyzeDamage requires { width, height, data } RGBA pixel data');
  }
  const expected = image.width * image.height * 4;
  if (image.data.length < expected) {
    throw new Error(`pixel buffer too small: expected ${expected} bytes, received ${image.data.length}`);
  }

  const cells = extractCells(image, d.cellSize);
  const { scores, maps } = scoreCells(cells, artifact);
  const smoothed = smoothGrid(scores, cells.cols, cells.rows, 2);

  const values = Array.from(smoothed);
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const sd = standardDeviation(values);
  const threshold = Math.max(mean + d.thresholdSigma * sd, d.thresholdFloor);

  const mask = new Uint8Array(smoothed.length);
  for (let i = 0; i < smoothed.length; i++) mask[i] = smoothed[i] >= threshold ? 1 : 0;

  let comps = labelComponents(mask, cells.cols, cells.rows).filter((c) => c.cells.length >= d.minRegionCells);
  comps = mergeComponents(comps, d.mergeGapCells);

  const totalCells = cells.cols * cells.rows;
  const regions = comps
    .map((comp, regionIndex) => {
      let sum = 0;
      let peak = 0;
      let roughSum = 0;
      for (const idx of comp.cells) {
        sum += smoothed[idx];
        peak = Math.max(peak, smoothed[idx]);
        roughSum += maps.texture[idx];
      }
      const areaFraction = comp.cells.length / totalCells;
      const roughness = (roughSum / comp.cells.length) * 3;
      const cx = ((comp.minX + comp.maxX) / 2 + 0.5) / cells.cols;
      const cy = ((comp.minY + comp.maxY) / 2 + 0.5) / cells.rows;
      const assigned = assignPart(cx, cy, view, artifact);
      const graded = gradeSeverity({ peak, areaFraction, roughness }, artifact);
      const peakN = clamp((peak - d.thresholdFloor) / Math.max(1e-6, 1 - d.thresholdFloor), 0, 1);
      const confidence = clamp(0.42 + 0.45 * peakN + 0.13 * Math.min(1, comp.cells.length / 12) * assigned.score + 0.05 * assigned.score, 0.25, 0.97);
      const maskCols = comp.maxX - comp.minX + 1;
      const maskRows = comp.maxY - comp.minY + 1;
      const maskCells = comp.cells.map((idx) => {
        const x = idx % cells.cols;
        const y = (idx / cells.cols) | 0;
        return (y - comp.minY) * maskCols + (x - comp.minX);
      });
      return {
        id: `dmg-${regionIndex + 1}`,
        part: assigned.part,
        partLabel: artifact.parts.labels[assigned.part] || assigned.part,
        partConfidence: Number(assigned.score.toFixed(3)),
        severity: graded.severity,
        severityScore: graded.score,
        severityComponents: graded.components,
        confidence: Number(confidence.toFixed(3)),
        score: Number((sum / comp.cells.length).toFixed(4)),
        peak: Number(peak.toFixed(4)),
        areaFraction: Number(areaFraction.toFixed(4)),
        roughness: Number(roughness.toFixed(3)),
        bbox: {
          x: Number((comp.minX / cells.cols).toFixed(4)),
          y: Number((comp.minY / cells.rows).toFixed(4)),
          w: Number(maskCols / cells.cols),
          h: Number(maskRows / cells.rows),
        },
        mask: { cols: maskCols, rows: maskRows, cells: maskCells },
      };
    })
    .sort((a, b) => b.peak * b.areaFraction - a.peak * a.areaFraction)
    .slice(0, d.maxRegions)
    .map((r, i) => ({ ...r, id: `dmg-${i + 1}` }));

  // Heatmap normalised to 0..1 for rendering (Grad-CAM-style attention overlay).
  const peakAll = Math.max(1e-6, ...values);
  const heatmap = { cols: cells.cols, rows: cells.rows, values: values.map((v) => Number((v / peakAll).toFixed(4))) };

  const severityRank = { minor: 0, moderate: 1, severe: 2 };
  const worst = regions.reduce((acc, r) => (severityRank[r.severity] > severityRank[acc] ? r.severity : acc), 'none');
  const severityIndex = regions.length
    ? Number((regions.reduce((a, r) => a + (severityRank[r.severity] + 1) / 3 * r.confidence * (1 + r.areaFraction), 0) / regions.length).toFixed(3))
    : 0;

  const quality = assessQuality(cells, maps);

  return {
    engine: {
      detector: d.kind,
      artifactVersion: artifact.artifactVersion,
      modelVersion: artifact.modelVersion,
      view,
      threshold: Number(threshold.toFixed(4)),
      cells: { cols: cells.cols, rows: cells.rows, size: cells.cellSize },
    },
    image: { width: cells.width, height: cells.height },
    regions,
    heatmap,
    // Severity band cut-offs travel with the assessment so an adjuster can see exactly
    // which score produced which grade, even after the artifact is later retuned.
    thresholds: {
      moderate: d.severityThresholds.moderate,
      severe: d.severityThresholds.severe,
    },
    severityIndex: clamp(severityIndex, 0, 1),
    overallSeverity: worst,
    quality,
    summary: summarize(regions, worst),
  };
}

/** Photo-quality guard rails — a blurry or dark photo should not be priced silently. */
export function assessQuality(cells, maps) {
  const sharpness = median(Array.from(cells.edge));
  const brightness = median(Array.from(cells.lumMean));
  const notes = [];
  let score = 1;
  if (sharpness < 6) {
    notes.push('Low sharpness — the damage edges are soft, ask the policyholder for a closer photo.');
    score -= 0.3;
  }
  if (brightness < 55) {
    notes.push('Underexposed photo — low-light images reduce grading confidence.');
    score -= 0.25;
  } else if (brightness > 210) {
    notes.push('Overexposed photo — highlights may hide scuffs.');
    score -= 0.2;
  }
  const contrast = standardDeviation(Array.from(maps.tone));
  if (contrast < 0.08) {
    notes.push('Low contrast — damage may be washed out.');
    score -= 0.1;
  }
  return {
    score: Number(clamp(score, 0.1, 1).toFixed(2)),
    sharpness: Number(sharpness.toFixed(2)),
    brightness: Number(brightness.toFixed(1)),
    notes,
  };
}

function summarize(regions, worst) {
  if (!regions.length) return 'No damage regions detected above threshold.';
  const parts = [...new Set(regions.map((r) => r.partLabel))];
  return `${regions.length} damage region${regions.length === 1 ? '' : 's'} across ${parts.join(', ')} — worst grade ${worst}.`;
}
