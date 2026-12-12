/**
 * End-to-end API tests: the workflow an adjuster actually performs.
 *
 *   login → create claim → machine assessment → authority check → decision → audit chain
 *
 * They run against the real Express app and the real inference pipeline (no mocks), with
 * the JSON document store so no database is required.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from '../server/index.js';

let server;
let base;
let cookie;

/** Builds a synthetic "car panel with a damaged area" RGBA image. */
function damagedImage(width = 240, height = 160) {
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = (y * width + x) * 4;
      // Smooth painted panel: vertical gradient of a metallic blue.
      data[i] = 40 + Math.round((y / height) * 25);
      data[i + 1] = 70 + Math.round((y / height) * 30);
      data[i + 2] = 120 + Math.round((y / height) * 40);
      data[i + 3] = 255;
    }
  }
  // Damage patch: high-contrast speckle plus a bright scratch line (front-left area).
  const px0 = Math.round(width * 0.12);
  const py0 = Math.round(height * 0.45);
  const px1 = Math.round(width * 0.34);
  const py1 = Math.round(height * 0.72);
  for (let y = py0; y < py1; y += 1) {
    for (let x = px0; x < px1; x += 1) {
      const i = (y * width + x) * 4;
      const speckle = ((x * 7 + y * 13) % 2) * 120;
      data[i] = Math.min(255, 150 + speckle);
      data[i + 1] = Math.min(255, 145 + speckle);
      data[i + 2] = Math.min(255, 140 + speckle);
    }
  }
  return { width, height, data: Buffer.from(data).toString('base64') };
}

const api = async (path, { method = 'GET', body, auth = true } = {}) => {
  const res = await fetch(`${base}${path}`, {
    method,
    headers: {
      'content-type': 'application/json',
      ...(auth && cookie ? { cookie } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : null;
  } catch {
    json = { raw: text };
  }
  return { status: res.status, json, headers: res.headers };
};

test.before(async () => {
  const { app } = await createServer({ seed: true });
  server = app.listen(0, '0.0.0.0');
  await new Promise((resolve) => server.once('listening', resolve));
  base = `http://127.0.0.1:${server.address().port}`;
});

test.after(() => {
  server?.close();
});

test('health endpoint is public and reports the model version', async () => {
  const { status, json } = await api('/api/health', { auth: false });
  assert.equal(status, 200);
  assert.equal(json.status, 'ok');
  assert.ok(json.modelVersion);
});

test('protected routes reject anonymous callers', async () => {
  const { status } = await api('/api/claims', { auth: false });
  assert.equal(status, 401);
});

test('login rejects a bad PIN and accepts a good one', async () => {
  const bad = await api('/api/auth/login', {
    method: 'POST',
    auth: false,
    body: { email: 'adjuster@insureclaim.io', pin: '0000' },
  });
  assert.equal(bad.status, 401);

  const good = await api('/api/auth/login', {
    method: 'POST',
    auth: false,
    body: { email: 'adjuster@insureclaim.io', pin: '4242' },
  });
  assert.equal(good.status, 200);
  assert.equal(good.json.user.role, 'adjuster');
  const setCookie = good.headers.get('set-cookie');
  assert.match(setCookie, /icv_session=/);
  cookie = setCookie.split(';')[0];
});

test('model card exposes thresholds used for explanations', async () => {
  const { status, json } = await api('/api/model', { auth: false });
  assert.equal(status, 200);
  assert.ok(json.fraud.features.length >= 10);
  assert.ok(json.detector.severityThresholds.severe > json.detector.severityThresholds.moderate);
  assert.ok(Object.keys(json.parts.catalogue).length >= 12);
});

test('full workflow: create → assess → authority check → decision → audit chain', async () => {
  const created = await api('/api/claims', {
    method: 'POST',
    body: {
      policyholder: 'Test Policyholder',
      policyNumber: 'POL-TEST-1',
      vehicle: { make: 'Toyota', model: 'Corolla', year: 2021, registration: 'TEST123', colour: 'Blue' },
      incidentAt: new Date(Date.now() - 6 * 3600_000).toISOString(),
      claimedAmount: 1800,
      location: 'Test Street 1',
      channel: 'mobile_app',
      view: 'front',
    },
  });
  assert.equal(created.status, 201);
  const claimId = created.json.claim.id;
  assert.match(created.json.claim.reference, /^MCV-\d{4}-\d{4}$/);

  const assessed = await api(`/api/claims/${claimId}/assess`, {
    method: 'POST',
    body: { image: damagedImage(), view: 'front' },
  });
  assert.equal(assessed.status, 201);
  const a = assessed.json.assessment;

  // Vision: the injected damage must be found, graded and mapped to a real panel.
  assert.ok(a.damage.regions.length >= 1, 'expected at least one detected region');
  const region = a.damage.regions[0];
  assert.ok(region.bbox.w > 0 && region.bbox.h > 0);
  assert.ok(['minor', 'moderate', 'severe'].includes(region.severity));
  assert.ok(region.part, 'region must be assigned to a part');
  assert.ok(region.mask.cells.length > 0, 'region must carry a segmentation mask');

  // Costing: priced lines that reconcile to the total.
  assert.ok(a.cost.items.length >= 1, 'expected at least one priced repair item');
  assert.ok(a.cost.totals.total > 0);
  assert.ok(a.cost.totals.net > 0 && a.cost.totals.total > a.cost.totals.net, 'tax must be applied on top of net');
  assert.ok(a.cost.confidence.low <= a.cost.totals.total && a.cost.confidence.high >= a.cost.totals.total);

  // Fraud: probability plus explanations that reconcile exactly to the log-odds.
  assert.ok(a.fraud.score >= 0 && a.fraud.score <= 1);
  assert.ok(a.fraud.contributions.length >= 5);
  const contributionSum = a.fraud.contributions.reduce((s, c) => s + c.contribution, 0);
  assert.ok(
    Math.abs(contributionSum + a.fraud.baseValue.logOdds - a.fraud.logOdds) < 1e-3,
    'base value + all contributions must equal the model log-odds'
  );
  assert.ok(a.fraud.contributions.some((c) => c.key === 'reportLagDays'));

  // Decision: a route, a recommended amount and an authority requirement.
  assert.ok(a.decision.route);
  assert.ok(a.decision.recommendedAmount > 0);
  assert.ok(a.decision.authorityRequired, 'decision must state the authority it needs');

  // A low-authority adjuster cannot sign off a senior/SIU route.
  const detail = await api(`/api/claims/${claimId}`);
  assert.equal(detail.status, 200);
  assert.ok(detail.json.latest);

  const decisionBody = { action: 'override', amount: 900, reason: 'Independent repairer quote came in lower.' };
  const decision = await api(`/api/claims/${claimId}/decisions`, { method: 'POST', body: decisionBody });
  if (a.decision.route === 'adjuster_review' || a.decision.route === 'auto_approve') {
    assert.equal(decision.status, 201, JSON.stringify(decision.json));
    assert.equal(decision.json.decision.delta, Math.round((900 - a.decision.recommendedAmount) * 100) / 100);
    assert.equal(decision.json.claim.status, 'overridden');
  } else {
    assert.equal(decision.status, 403, 'higher-authority route must be blocked for an adjuster');
    assert.equal(decision.json.error, 'insufficient_authority');
  }

  // Audit: the claim has a trace and the hash chain verifies.
  const audit = await api(`/api/audit?claimId=${claimId}`);
  assert.equal(audit.status, 200);
  const actions = audit.json.events.map((e) => e.action);
  assert.ok(actions.includes('claim.created'));
  assert.ok(actions.includes('assessment.created'));

  const chain = await api('/api/audit/verify');
  assert.equal(chain.status, 200);
  assert.equal(chain.json.ok, true);
});

test('assessment validates the image payload', async () => {
  const created = await api('/api/claims', {
    method: 'POST',
    body: {
      policyholder: 'Bad Payload',
      policyNumber: 'POL-TEST-2',
      vehicle: { make: 'Ford', model: 'Fiesta', year: 2019 },
      incidentAt: new Date().toISOString(),
      view: 'rear',
    },
  });
  const claimId = created.json.claim.id;
  const res = await api(`/api/claims/${claimId}/assess`, {
    method: 'POST',
    body: { image: { width: 32, height: 32, data: 'AAAA' } },
  });
  assert.equal(res.status, 400);
  assert.equal(res.json.error, 'invalid_image');
});

test('metrics summarise the book', async () => {
  const { status, json } = await api('/api/metrics');
  assert.equal(status, 200);
  assert.ok(json.claims >= 1);
  assert.ok(json.assessments >= 1);
  assert.ok(json.store);
});

/* ---------------------------------------------------------------------------------------
 * Vehicle-photo gate + editable adjuster profile
 * ------------------------------------------------------------------------------------- */

function pxCanvas(w, h) {
  return { width: w, height: h, data: new Uint8Array(w * h * 4) };
}

function pxSet(img, x, y, r, g, b) {
  const i = (y * img.width + x) * 4;
  img.data[i] = r;
  img.data[i + 1] = g;
  img.data[i + 2] = b;
  img.data[i + 3] = 255;
}

/** Painted metallic-blue body panel with gloss and a scuffed damage patch (gate-accepted). */
function carPanelImage(w = 320, h = 240) {
  const img = pxCanvas(w, h);
  for (let y = 0; y < h; y += 1) {
    const t = y / h;
    for (let x = 0; x < w; x += 1) {
      pxSet(img, x, y, Math.round(38 + t * 28), Math.round(66 + t * 34), Math.round(116 + t * 44));
    }
  }
  for (let y = Math.round(h * 0.18); y < Math.round(h * 0.3); y += 1) {
    for (let x = Math.round(w * 0.2); x < Math.round(w * 0.72); x += 1) pxSet(img, x, y, 206, 219, 238);
  }
  for (let y = Math.round(h * 0.45); y < Math.round(h * 0.72); y += 1) {
    for (let x = Math.round(w * 0.12); x < Math.round(w * 0.34); x += 1) {
      const speckle = ((x * 7 + y * 13) % 2) * 120;
      pxSet(img, x, y, Math.min(255, 150 + speckle), Math.min(255, 145 + speckle), Math.min(255, 140 + speckle));
    }
  }
  return { width: w, height: h, data: Buffer.from(img.data).toString('base64') };
}

/** White page with ink lines — an invoice or screenshot, never a vehicle. */
function documentImage(w = 320, h = 240) {
  const img = pxCanvas(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) pxSet(img, x, y, 252, 252, 250);
  }
  for (let line = 0; line < 14; line += 1) {
    const y0 = Math.round(h * 0.07) + line * Math.round(h * 0.06);
    for (let y = y0; y < y0 + 4; y += 1) {
      for (let x = Math.round(w * 0.1); x < Math.round(w * 0.8); x += 1) pxSet(img, x, y, 30, 30, 34);
    }
  }
  return { width: w, height: h, data: Buffer.from(img.data).toString('base64') };
}

test('photo gate accepts a vehicle part and rejects a document', async () => {
  const car = await api('/api/photo/validate', { method: 'POST', body: { image: carPanelImage() } });
  assert.equal(car.status, 200, JSON.stringify(car.json));
  assert.equal(car.json.validation.accepted, true, JSON.stringify(car.json.validation.reasons));

  const doc = await api('/api/photo/validate', { method: 'POST', body: { image: documentImage() } });
  assert.equal(doc.status, 200);
  assert.equal(doc.json.validation.accepted, false);
  assert.ok(doc.json.validation.reasons.length > 0);
  assert.ok(doc.json.validation.reasons.every((r) => r.code && r.detail));
});

test('assessment refuses a non-vehicle image with 422 and stores nothing', async () => {
  const created = await api('/api/claims', {
    method: 'POST',
    body: {
      policyholder: 'Gate Test',
      policyNumber: 'POL-GATE-1',
      vehicle: { make: 'Ford', model: 'Focus', year: 2020, registration: 'GATE123', colour: 'Silver' },
      incidentAt: new Date(Date.now() - 3600_000).toISOString(),
      claimedAmount: 900,
      location: 'Gate Street 2',
      channel: 'mobile_app',
      view: 'front',
    },
  });
  assert.equal(created.status, 201);
  const claimId = created.json.claim.id;

  const rejected = await api(`/api/claims/${claimId}/assess`, {
    method: 'POST',
    body: { image: documentImage(), view: 'front' },
  });
  assert.equal(rejected.status, 422);
  assert.equal(rejected.json.error, 'not_vehicle_photo');
  assert.ok(rejected.json.details.reasons.length > 0);

  const detail = await api(`/api/claims/${claimId}`);
  assert.equal(detail.status, 200);
  assert.equal(detail.json.latest, null, 'no assessment may be stored for a rejected photo');

  const accepted = await api(`/api/claims/${claimId}/assess`, {
    method: 'POST',
    body: { image: carPanelImage(), view: 'front' },
  });
  assert.equal(accepted.status, 201, JSON.stringify(accepted.json));
  assert.ok(accepted.json.assessment.damage.regions.length >= 1);
});

test('adjuster profile is readable and editable', async () => {
  const before = await api('/api/me');
  assert.equal(before.status, 200);
  assert.equal(before.json.user.email, 'adjuster@insureclaim.io');

  const updated = await api('/api/me', {
    method: 'PATCH',
    body: {
      name: 'Maya O. Okafor',
      title: 'Lead Motor Adjuster',
      team: 'Motor Fast Track',
      phone: '+44 20 7946 0999',
    },
  });
  assert.equal(updated.status, 200, JSON.stringify(updated.json));
  assert.equal(updated.json.user.name, 'Maya O. Okafor');
  assert.equal(updated.json.user.title, 'Lead Motor Adjuster');
  assert.equal(updated.json.user.phone, '+44 20 7946 0999');

  const persisted = await api('/api/me');
  assert.equal(persisted.json.user.title, 'Lead Motor Adjuster');

  const bad = await api('/api/me', { method: 'PATCH', body: { phone: 'not-a-phone' } });
  assert.equal(bad.status, 400);
  assert.equal(bad.json.error, 'validation_error');
});

test('adjuster PIN can be rotated and requires the current PIN', async () => {
  const wrong = await api('/api/me/pin', { method: 'POST', body: { currentPin: '0000', newPin: '9876' } });
  assert.equal(wrong.status, 403);

  const changed = await api('/api/me/pin', { method: 'POST', body: { currentPin: '4242', newPin: '9876' } });
  assert.equal(changed.status, 200, JSON.stringify(changed.json));

  const login = await api('/api/auth/login', {
    method: 'POST',
    auth: false,
    body: { email: 'adjuster@insureclaim.io', pin: '9876' },
  });
  assert.equal(login.status, 200);

  // Restore the seeded PIN so the suite stays re-runnable.
  await api('/api/me/pin', { method: 'POST', body: { currentPin: '9876', newPin: '4242' } });
});
