/**
 * Vehicle-photo acceptance gate tests.
 *
 * The platform must only run damage inference on photographs of a vehicle part. These tests
 * pin the behaviour in both directions: car-like frames are accepted, and the common wrong
 * uploads (documents, selfies, scenery, blank frames, tiny images) are rejected with a
 * reason an adjuster can read.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { validateVehiclePhoto, MIN_SIDE, GATE_VERSION } from '../shared/inference/vehicle.js';

function canvas(w, h) {
  return { width: w, height: h, data: new Uint8Array(w * h * 4) };
}

function setPx(img, x, y, r, g, b) {
  const i = (y * img.width + x) * 4;
  img.data[i] = r;
  img.data[i + 1] = g;
  img.data[i + 2] = b;
  img.data[i + 3] = 255;
}

/** Painted metallic-blue body panel with a specular highlight and a scuffed damage patch. */
function carPanel(w = 320, h = 240) {
  const img = canvas(w, h);
  for (let y = 0; y < h; y += 1) {
    const t = y / h;
    for (let x = 0; x < w; x += 1) {
      setPx(img, x, y, Math.round(38 + t * 28), Math.round(66 + t * 34), Math.round(116 + t * 44));
    }
  }
  // Specular gloss band on the upper panel.
  for (let y = Math.round(h * 0.18); y < Math.round(h * 0.3); y += 1) {
    for (let x = Math.round(w * 0.2); x < Math.round(w * 0.72); x += 1) setPx(img, x, y, 206, 219, 238);
  }
  // Damage: high-contrast speckle plus a bright scratch.
  const x0 = Math.round(w * 0.12);
  const x1 = Math.round(w * 0.34);
  const y0 = Math.round(h * 0.45);
  const y1 = Math.round(h * 0.72);
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const speckle = ((x * 7 + y * 13) % 2) * 120;
      setPx(img, x, y, Math.min(255, 150 + speckle), Math.min(255, 145 + speckle), Math.min(255, 140 + speckle));
    }
  }
  return img;
}

/** A white page with dark ink lines: a document, receipt or screenshot. */
function documentPage(w = 320, h = 240) {
  const img = canvas(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) setPx(img, x, y, 252, 252, 250);
  }
  for (let line = 0; line < 14; line += 1) {
    const y0 = Math.round(h * 0.07) + line * Math.round(h * 0.06);
    for (let y = y0; y < y0 + 4; y += 1) {
      for (let x = Math.round(w * 0.1); x < Math.round(w * 0.8); x += 1) setPx(img, x, y, 30, 30, 34);
    }
  }
  return img;
}

/** A portrait frame dominated by skin tones: a selfie. */
function selfie(w = 320, h = 240) {
  const img = canvas(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) setPx(img, x, y, 205, 160, 130);
  }
  for (let y = 0; y < Math.round(h * 0.22); y += 1) {
    for (let x = 0; x < w; x += 1) setPx(img, x, y, 34, 28, 24);
  }
  return img;
}

/** Flat blue sky above busy green foliage: a landscape, not a vehicle. */
function scenery(w = 320, h = 240) {
  const img = canvas(w, h);
  let seed = 12345;
  const rand = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      if (y < Math.round(h * 0.3)) setPx(img, x, y, 135, 206, 235);
      else {
        // Foliage as clumps, so the texture survives downsampling the way real leaves do.
        const clump = ((Math.floor(x / 8) * 73856093) ^ (Math.floor(y / 8) * 19349663)) >>> 0;
        const v = (clump % 1000) / 1000;
        setPx(img, x, y, Math.round(20 + v * 90), Math.round(90 + v * 120), Math.round(25 + v * 60));
      }
    }
  }
  return img;
}

/** A single flat colour: blank frame or a bare wall. */
function flatWall(w = 320, h = 240) {
  const img = canvas(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) setPx(img, x, y, 128, 128, 128);
  }
  return img;
}

const codes = (result) => result.reasons.map((r) => r.code);

test('gate accepts a painted body panel with visible damage', () => {
  const result = validateVehiclePhoto(carPanel());
  assert.equal(result.accepted, true, `expected acceptance, reasons: ${JSON.stringify(result.reasons)}`);
  assert.ok(result.score >= result.threshold);
  assert.equal(result.reasons.length, 0);
  assert.equal(result.gateVersion, GATE_VERSION);
  assert.ok(result.checks.length >= 8);
  assert.ok(result.features.panelFraction > 0.12, 'painted panel coverage must be measured');
  assert.match(result.summary, /accepted/i);
});

test('gate rejects a document or screenshot', () => {
  const result = validateVehiclePhoto(documentPage());
  assert.equal(result.accepted, false, 'a page of text is not a vehicle photo');
  assert.ok(codes(result).includes('panel_structure'), `reasons: ${codes(result)}`);
  assert.match(result.summary, /rejected/i);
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
  const result = validateVehiclePhoto(carPanel(MIN_SIDE - 120, MIN_SIDE - 160));
  assert.equal(result.accepted, false);
  assert.ok(codes(result).includes('resolution'), `reasons: ${codes(result)}`);
});

test('every rejection carries a human-readable reason', () => {
  for (const image of [documentPage(), selfie(), scenery(), flatWall()]) {
    const result = validateVehiclePhoto(image);
    assert.equal(result.accepted, false);
    assert.ok(result.reasons.length > 0);
    for (const reason of result.reasons) {
      assert.ok(reason.code && reason.label && reason.detail, 'reason needs code, label and detail');
    }
  }
});

test('gate is deterministic and validates its input', () => {
  const a = validateVehiclePhoto(carPanel());
  const b = validateVehiclePhoto(carPanel());
  assert.equal(a.score, b.score);
  assert.equal(a.accepted, b.accepted);
  assert.throws(() => validateVehiclePhoto(null), /decoded image/);
});
