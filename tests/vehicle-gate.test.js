/**
 * Vehicle-photo acceptance gate tests.
 *
 * Two directions are pinned: photographs of cars and car parts (with sky, asphalt, noise,
 * reflections and clutter, the way a phone camera actually records them) are accepted, and
 * the common wrong uploads — a person, a page, scenery, a blank frame, a tiny image — are
 * rejected with a reason an adjuster can read.
 *
 * The "photo" fixtures deliberately add per-pixel noise, gradients and a full scene instead of
 * flat synthetic panels: the earlier gate passed flat panels and rejected real photographs.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { validateVehiclePhoto, MIN_SIDE, GATE_VERSION } from '../shared/inference/vehicle.js';

function canvas(w, h) {
  return { width: w, height: h, data: new Uint8Array(w * h * 4) };
}

function setPx(img, x, y, r, g, b) {
  const i = (y * img.width + x) * 4;
  img.data[i] = Math.max(0, Math.min(255, Math.round(r)));
  img.data[i + 1] = Math.max(0, Math.min(255, Math.round(g)));
  img.data[i + 2] = Math.max(0, Math.min(255, Math.round(b)));
  img.data[i + 3] = 255;
}

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Sensor/JPEG grain, the way a camera file is never flat. */
function addNoise(img, amount, rand) {
  for (let y = 0; y < img.height; y += 1) {
    for (let x = 0; x < img.width; x += 1) {
      const i = (y * img.width + x) * 4;
      const n = (rand() * 2 - 1) * amount;
      img.data[i] = Math.max(0, Math.min(255, img.data[i] + n));
      img.data[i + 1] = Math.max(0, Math.min(255, img.data[i + 1] + n));
      img.data[i + 2] = Math.max(0, Math.min(255, img.data[i + 2] + n));
    }
  }
  return img;
}

function gradient(img, y0, y1, top, bottom) {
  for (let y = y0; y < y1; y += 1) {
    const t = (y - y0) / Math.max(1, y1 - y0 - 1);
    const r = top[0] + (bottom[0] - top[0]) * t;
    const g = top[1] + (bottom[1] - top[1]) * t;
    const b = top[2] + (bottom[2] - top[2]) * t;
    for (let x = 0; x < img.width; x += 1) setPx(img, x, y, r, g, b);
  }
}

function rect(img, x0, y0, x1, y1, r, g, b) {
  for (let y = y0; y < y1; y += 1) for (let x = x0; x < x1; x += 1) setPx(img, x, y, r, g, b);
}

function disc(img, cx, cy, radius, r, g, b) {
  for (let y = Math.floor(cy - radius); y < cy + radius; y += 1) {
    for (let x = Math.floor(cx - radius); x < cx + radius; x += 1) {
      if (x < 0 || y < 0 || x >= img.width || y >= img.height) continue;
      if ((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2) setPx(img, x, y, r, g, b);
    }
  }
}

/**
 * A car parked outdoors: sky above, asphalt below, body panel with a graded gloss sweep,
 * windows, tyres, a number plate and camera grain.
 */
function photoCarStreet(w = 640, h = 480) {
  const img = canvas(w, h);
  const rand = rng(2024);
  gradient(img, 0, Math.round(h * 0.34), [150, 184, 222], [214, 231, 245]);
  gradient(img, Math.round(h * 0.34), h, [104, 104, 108], [64, 64, 68]);
  // Body: painted panel, darkening towards the sill.
  gradient(img, Math.round(h * 0.42), Math.round(h * 0.82), [58, 92, 148], [20, 32, 54]);
  rect(img, Math.round(w * 0.08), Math.round(h * 0.42), Math.round(w * 0.92), Math.round(h * 0.82), 46, 74, 120);
  gradient(img, Math.round(h * 0.44), Math.round(h * 0.78), [74, 108, 162], [22, 36, 60]);
  // Gloss sweep along the shoulder line.
  for (let y = Math.round(h * 0.46); y < Math.round(h * 0.53); y += 1) {
    for (let x = Math.round(w * 0.14); x < Math.round(w * 0.86); x += 1) setPx(img, x, y, 196, 212, 234);
  }
  // Glasshouse and door shut lines.
  rect(img, Math.round(w * 0.18), Math.round(h * 0.3), Math.round(w * 0.62), Math.round(h * 0.45), 26, 32, 42);
  rect(img, Math.round(w * 0.66), Math.round(h * 0.31), Math.round(w * 0.86), Math.round(h * 0.45), 30, 36, 46);
  for (const x of [0.42, 0.66]) {
    for (let y = Math.round(h * 0.44); y < Math.round(h * 0.82); y += 1) setPx(img, Math.round(w * x), y, 14, 18, 26);
  }
  // Tyres, plate and a shadow under the sill.
  disc(img, Math.round(w * 0.26), Math.round(h * 0.82), Math.round(h * 0.085), 16, 16, 18);
  disc(img, Math.round(w * 0.76), Math.round(h * 0.82), Math.round(h * 0.085), 16, 16, 18);
  rect(img, Math.round(w * 0.45), Math.round(h * 0.68), Math.round(w * 0.58), Math.round(h * 0.73), 236, 236, 230);
  rect(img, 0, Math.round(h * 0.84), w, h, 34, 34, 36);
  return addNoise(img, 9, rand);
}

/** A white/silver car against a bright overcast sky — the case a "white field" test misses. */
function photoWhiteCar(w = 640, h = 480) {
  const img = canvas(w, h);
  const rand = rng(771);
  gradient(img, 0, Math.round(h * 0.4), [236, 240, 245], [250, 251, 253]);
  gradient(img, Math.round(h * 0.4), h, [96, 98, 102], [70, 71, 75]);
  gradient(img, Math.round(h * 0.46), Math.round(h * 0.84), [238, 240, 244], [176, 182, 192]);
  rect(img, Math.round(w * 0.1), Math.round(h * 0.46), Math.round(w * 0.9), Math.round(h * 0.84), 226, 230, 236);
  gradient(img, Math.round(h * 0.48), Math.round(h * 0.8), [240, 242, 246], [170, 178, 190]);
  rect(img, Math.round(w * 0.2), Math.round(h * 0.33), Math.round(w * 0.58), Math.round(h * 0.47), 28, 33, 42);
  rect(img, Math.round(w * 0.62), Math.round(h * 0.34), Math.round(w * 0.84), Math.round(h * 0.47), 32, 37, 46);
  disc(img, Math.round(w * 0.27), Math.round(h * 0.83), Math.round(h * 0.08), 18, 18, 20);
  disc(img, Math.round(w * 0.75), Math.round(h * 0.83), Math.round(h * 0.08), 18, 18, 20);
  rect(img, 0, Math.round(h * 0.86), w, h, 40, 40, 42);
  return addNoise(img, 8, rand);
}

/** A close-up of one dented, scratched door panel with a strip of workshop floor. */
function photoDentCloseUp(w = 560, h = 420) {
  const img = canvas(w, h);
  const rand = rng(31337);
  gradient(img, 0, h, [206, 212, 220], [138, 146, 158]);
  // Dent: darker crater with a rim highlight.
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const d = Math.hypot((x - w * 0.52) / (w * 0.16), (y - h * 0.5) / (h * 0.2));
      if (d < 1) {
        const shade = 1 - (1 - d) * 0.55;
        const i = (y * w + x) * 4;
        img.data[i] *= shade;
        img.data[i + 1] *= shade;
        img.data[i + 2] *= shade;
      }
    }
  }
  // Scratches and exposed primer.
  for (let i = 0; i < 900; i += 1) {
    const x = Math.round(w * (0.28 + rand() * 0.5));
    const y = Math.round(h * (0.3 + rand() * 0.42));
    const bright = rand() > 0.45;
    setPx(img, x, y, bright ? 244 : 30, bright ? 246 : 32, bright ? 248 : 38);
    if (rand() > 0.6) setPx(img, x + 1, y, bright ? 236 : 40, bright ? 238 : 42, bright ? 240 : 46);
  }
  rect(img, 0, Math.round(h * 0.88), w, h, 78, 76, 72);
  return addNoise(img, 10, rand);
}

/** A night-time photo lit by a phone flash. */
function photoNightFlash(w = 560, h = 420) {
  const img = canvas(w, h);
  const rand = rng(90210);
  gradient(img, 0, h, [14, 16, 22], [6, 6, 9]);
  gradient(img, Math.round(h * 0.36), Math.round(h * 0.84), [92, 96, 108], [26, 28, 34]);
  rect(img, Math.round(w * 0.12), Math.round(h * 0.36), Math.round(w * 0.88), Math.round(h * 0.84), 62, 66, 78);
  for (let y = Math.round(h * 0.4); y < Math.round(h * 0.5); y += 1) {
    for (let x = Math.round(w * 0.2); x < Math.round(w * 0.6); x += 1) setPx(img, x, y, 226, 232, 244);
  }
  rect(img, Math.round(w * 0.24), Math.round(h * 0.24), Math.round(w * 0.56), Math.round(h * 0.36), 20, 22, 28);
  disc(img, Math.round(w * 0.28), Math.round(h * 0.84), Math.round(h * 0.07), 10, 10, 12);
  disc(img, Math.round(w * 0.72), Math.round(h * 0.84), Math.round(h * 0.07), 10, 10, 12);
  return addNoise(img, 12, rand);
}

/** A painted body panel photographed close up, the original synthetic fixture. */
function carPanel(w = 320, h = 240) {
  const img = canvas(w, h);
  for (let y = 0; y < h; y += 1) {
    const t = y / h;
    for (let x = 0; x < w; x += 1) {
      setPx(img, x, y, Math.round(38 + t * 28), Math.round(66 + t * 34), Math.round(116 + t * 44));
    }
  }
  for (let y = Math.round(h * 0.18); y < Math.round(h * 0.3); y += 1) {
    for (let x = Math.round(w * 0.2); x < Math.round(w * 0.72); x += 1) setPx(img, x, y, 206, 219, 238);
  }
  const x0 = Math.round(w * 0.12);
  const x1 = Math.round(w * 0.34);
  const y0 = Math.round(h * 0.45);
  const y1 = Math.round(h * 0.72);
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const speckle = ((x * 7 + y * 13) % 2) * 120;
      setPx(img, x, y, 150 + speckle, 145 + speckle, 140 + speckle);
    }
  }
  return img;
}

/* ------------------------------------------------------------------ wrong uploads */

/** A photographed page of text: off-white paper, ink lines, slight grain. */
function pagePhoto(w = 480, h = 640) {
  const img = canvas(w, h);
  const rand = rng(4242);
  gradient(img, 0, h, [246, 246, 244], [232, 232, 228]);
  for (let line = 0; line < 26; line += 1) {
    const y0 = Math.round(h * 0.08) + line * Math.round(h * 0.032);
    const len = 0.55 + rand() * 0.35;
    for (let y = y0; y < y0 + 3; y += 1) {
      for (let x = Math.round(w * 0.12); x < Math.round(w * (0.12 + len)); x += 1) setPx(img, x, y, 42, 42, 46);
    }
  }
  return addNoise(img, 4, rand);
}

/** A portrait frame dominated by one contiguous skin region: a selfie. */
function selfie(w = 480, h = 640) {
  const img = canvas(w, h);
  const rand = rng(99);
  rect(img, 0, 0, w, h, 66, 74, 88);
  // Face + neck: one large blob of skin tone.
  for (let y = Math.round(h * 0.14); y < Math.round(h * 0.86); y += 1) {
    const t = (y - h * 0.14) / (h * 0.72);
    const halfWidth = w * (0.34 - 0.06 * Math.abs(t - 0.5));
    for (let x = Math.round(w * 0.5 - halfWidth); x < Math.round(w * 0.5 + halfWidth); x += 1) {
      setPx(img, x, y, 206 - t * 18, 162 - t * 14, 132 - t * 12);
    }
  }
  rect(img, 0, 0, w, Math.round(h * 0.14), 40, 32, 26);
  return addNoise(img, 6, rand);
}

/** Flat blue sky above busy green foliage: a landscape, not a vehicle. */
function scenery(w = 640, h = 480) {
  const img = canvas(w, h);
  const rand = rng(12345);
  gradient(img, 0, Math.round(h * 0.42), [126, 178, 226], [176, 208, 238]);
  for (let y = Math.round(h * 0.42); y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const clump = ((Math.floor(x / 7) * 73856093) ^ (Math.floor(y / 7) * 19349663)) >>> 0;
      const v = (clump % 1000) / 1000;
      setPx(img, x, y, 24 + v * 80, 88 + v * 110, 26 + v * 56);
    }
  }
  return addNoise(img, 10, rand);
}

/** A single flat colour: blank frame or a bare wall. */
function flatWall(w = 320, h = 240) {
  const img = canvas(w, h);
  rect(img, 0, 0, w, h, 128, 128, 128);
  return img;
}

const codes = (result) => result.reasons.map((r) => r.code);
const describe = (result) => `${result.summary} | ${JSON.stringify(result.reasons)}`;

test('gate accepts a car photographed outdoors with sky, asphalt and grain', () => {
  const result = validateVehiclePhoto(photoCarStreet());
  assert.equal(result.accepted, true, `expected acceptance, got ${describe(result)}`);
  assert.equal(result.reasons.length, 0);
  assert.equal(result.gateVersion, GATE_VERSION);
  assert.match(result.summary, /accepted/i);
});

test('gate accepts a white car against a bright overcast sky', () => {
  const result = validateVehiclePhoto(photoWhiteCar());
  assert.equal(result.accepted, true, `expected acceptance, got ${describe(result)}`);
});

test('gate accepts a close-up of one dented panel with a workshop floor', () => {
  const result = validateVehiclePhoto(photoDentCloseUp());
  assert.equal(result.accepted, true, `expected acceptance, got ${describe(result)}`);
});

test('gate accepts a night-time flash photo of a car', () => {
  const result = validateVehiclePhoto(photoNightFlash());
  assert.equal(result.accepted, true, `expected acceptance, got ${describe(result)}`);
});

test('gate accepts a painted body panel with visible damage', () => {
  const result = validateVehiclePhoto(carPanel());
  assert.equal(result.accepted, true, `expected acceptance, got ${describe(result)}`);
  assert.ok(result.score >= result.threshold);
});

test('gate rejects a photographed page of text', () => {
  const result = validateVehiclePhoto(pagePhoto());
  assert.equal(result.accepted, false, 'a page of text is not a vehicle photo');
  assert.ok(codes(result).includes('not_document'), `reasons: ${codes(result)}`);
});

test('gate rejects a selfie', () => {
  const result = validateVehiclePhoto(selfie());
  assert.equal(result.accepted, false, 'a person is not a vehicle photo');
  assert.ok(codes(result).includes('no_people'), `reasons: ${codes(result)}`);
});

test('gate rejects a landscape shot', () => {
  const result = validateVehiclePhoto(scenery());
  assert.equal(result.accepted, false, 'sky over foliage is not a vehicle photo');
  assert.ok(codes(result).includes('not_landscape'), `reasons: ${codes(result)}`);
});

test('gate rejects a blank frame', () => {
  const result = validateVehiclePhoto(flatWall());
  assert.equal(result.accepted, false);
  assert.ok(codes(result).includes('not_blank'), `reasons: ${codes(result)}`);
});

test('gate rejects an image that is too small to grade', () => {
  const result = validateVehiclePhoto(photoDentCloseUp(MIN_SIDE - 60, MIN_SIDE - 100));
  assert.equal(result.accepted, false);
  assert.ok(codes(result).includes('resolution'), `reasons: ${codes(result)}`);
});

test('every rejection carries a human-readable reason', () => {
  for (const image of [pagePhoto(), selfie(), scenery(), flatWall()]) {
    const result = validateVehiclePhoto(image);
    assert.equal(result.accepted, false);
    assert.ok(result.reasons.length > 0);
    for (const reason of result.reasons) {
      assert.ok(reason.code && reason.label && reason.detail, 'reason needs code, label and detail');
    }
  }
});

test('gate is deterministic and validates its input', () => {
  const a = validateVehiclePhoto(photoCarStreet());
  const b = validateVehiclePhoto(photoCarStreet());
  assert.equal(a.score, b.score);
  assert.equal(a.accepted, b.accepted);
  assert.throws(() => validateVehiclePhoto(null), /decoded image/);
});
