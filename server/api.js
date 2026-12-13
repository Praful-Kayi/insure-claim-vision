/**
 * HTTP API.
 *
 * Routes are grouped: auth, claims, assessment (machine inference), decisions
 * (human-in-the-loop), audit, metrics and model introspection. Everything that changes
 * claim state writes an append-only, hash-chained audit event, and every assessment
 * persists the exact model version, thresholds, cost lines and fraud contributions that
 * produced the recommendation.
 */

import express from 'express';
import { runAssessment, summarizeAssessment } from '../shared/inference/index.js';
import { ARTIFACT } from '../shared/artifact.js';
import { isDuplicate } from '../shared/inference/phash.js';
import {
  ROUTE_AUTHORITY,
  ROLE_LABELS,
  canHandleRoute,
  clearCookie,
  createSessionToken,
  hashPin,
  requireUser,
  sessionCookie,
  sessionSecret,
  verifyPin,
} from './auth.js';
import { validateVehiclePhoto } from '../shared/inference/vehicle.js';
import { historyFor, newId } from './store.js';

const MAX_IMAGE_SIDE = 1600;
const MAX_BODY = '14mb';

const VIEWS = new Set(['front', 'rear', 'side']);
const ACTIONS = new Set(['approve', 'override', 'refer', 'reject']);

class HttpError extends Error {
  constructor(status, code, message, details) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

const fail = (status, code, message, details) => {
  throw new HttpError(status, code, message, details);
};

const str = (value, { field, max = 160, required = true, min = 1 }) => {
  const s = typeof value === 'string' ? value.trim() : '';
  if (!s) {
    if (required) fail(400, 'validation_error', `${field} is required.`);
    return '';
  }
  if (s.length < min) fail(400, 'validation_error', `${field} must be at least ${min} characters.`);
  if (s.length > max) fail(400, 'validation_error', `${field} must be at most ${max} characters.`);
  return s;
};

const num = (value, { field, min = 0, max = 1e9, required = true }) => {
  if (value === undefined || value === null || value === '') {
    if (required) fail(400, 'validation_error', `${field} is required.`);
    return undefined;
  }
  const n = Number(value);
  if (!Number.isFinite(n)) fail(400, 'validation_error', `${field} must be a number.`);
  if (n < min || n > max) fail(400, 'validation_error', `${field} must be between ${min} and ${max}.`);
  return n;
};

/** Decode the RGBA buffer posted by the browser canvas (base64 or plain array). */
function decodeImage(image) {
  if (!image || typeof image !== 'object') fail(400, 'validation_error', 'image is required.');
  const width = Math.round(num(image.width, { field: 'image.width', min: 16, max: MAX_IMAGE_SIDE }));
  const height = Math.round(num(image.height, { field: 'image.height', min: 16, max: MAX_IMAGE_SIDE }));
  const expected = width * height * 4;
  let bytes;
  if (typeof image.data === 'string') {
    bytes = Buffer.from(image.data, 'base64');
  } else if (Array.isArray(image.data)) {
    bytes = Buffer.from(image.data);
  } else {
    fail(400, 'validation_error', 'image.data must be base64 or an array of RGBA bytes.');
  }
  if (bytes.length !== expected) {
    fail(400, 'invalid_image', `image.data must contain ${expected} RGBA bytes, received ${bytes.length}.`);
  }
  return { width, height, data: new Uint8Array(bytes) };
}

/** The adjuster fields the client may see. Never includes the salt or PIN hash. */
const publicUser = (u) => ({
  id: u.id,
  name: u.name,
  email: u.email,
  role: u.role,
  roleLabel: ROLE_LABELS[u.role] || u.role,
  team: u.team || '',
  title: u.title || ROLE_LABELS[u.role] || '',
  phone: u.phone || '',
  updatedAt: u.updatedAt || null,
});

export function createApi({ store, logger }) {
  const app = express();
  const secret = sessionSecret();

  app.disable('x-powered-by');
  app.use(express.json({ limit: MAX_BODY }));

  // Correlation id + structured request log + latency metric.
  app.use((req, res, next) => {
    const started = process.hrtime.bigint();
    req.id = req.headers['x-request-id'] || newId('req');
    res.setHeader('x-request-id', req.id);
    res.on('finish', () => {
      const latencyMs = Number(process.hrtime.bigint() - started) / 1e6;
      logger.info('http_request', {
        requestId: req.id,
        method: req.method,
        route: req.route?.path ? `${req.baseUrl}${req.route.path}` : req.path,
        status: res.statusCode,
        latencyMs: Math.round(latencyMs * 100) / 100,
        userId: req.user?.sub,
      });
      metrics.observe(req.method, req.path, res.statusCode, latencyMs);
    });
    next();
  });

  const metrics = createMetrics();

  /* ---------------------------------------------------------------- auth */

  const loginAttempts = new Map();
  const attemptKey = (req) => req.ip || req.socket?.remoteAddress || 'unknown';

  app.post('/api/auth/login', async (req, res) => {
    const key = attemptKey(req);
    const attempt = loginAttempts.get(key) || { count: 0, resetAt: Date.now() + 60000 };
    if (Date.now() > attempt.resetAt) {
      attempt.count = 0;
      attempt.resetAt = Date.now() + 60000;
    }
    if (attempt.count >= 8) {
      return res.status(429).json({ error: 'rate_limited', message: 'Too many attempts. Try again in a minute.' });
    }

    const email = str(req.body?.email, { field: 'email', max: 120 });
    const pin = str(req.body?.pin, { field: 'PIN', max: 32 });
    const user = await store.findAdjusterByEmail(email);
    // Stored records keep the derived PIN as `pinHash`; verifyPin expects { salt, hash }.
    if (!user || !user.active || !verifyPin(pin, { salt: user.salt, hash: user.pinHash })) {
      attempt.count += 1;
      loginAttempts.set(key, attempt);
      await store.appendAudit({ id: newId('aud'), action: 'auth.login_failed', actorId: null, actorName: email, detail: { email } });
      return res.status(401).json({ error: 'invalid_credentials', message: 'Email or PIN is incorrect.' });
    }

    loginAttempts.delete(key);
    const token = createSessionToken({ id: user.id, name: user.name, role: user.role }, secret);
    res.setHeader('set-cookie', sessionCookie(token, { secure: req.secure || req.headers['x-forwarded-proto'] === 'https' }));
    await store.appendAudit({ id: newId('aud'), action: 'auth.login', actorId: user.id, actorName: user.name, detail: { role: user.role } });
    res.json({ user: publicUser(user) });
  });

  app.post('/api/auth/logout', (req, res) => {
    res.setHeader('set-cookie', clearCookie());
    res.json({ ok: true });
  });

  app.get('/api/me', requireUser(secret), async (req, res) => {
    const record = await store.getAdjuster(req.user.sub);
    if (!record) return res.status(401).json({ error: 'unauthenticated', message: 'Sign in to continue.' });
    // Activity is derived from the audit trail, so the profile never diverges from the record.
    const events = await store.listAudit({ limit: 200 });
    const mine = events.filter((e) => e.actorId === record.id);
    const decisions = mine.filter((e) => String(e.action).startsWith('decision.'));
    res.json({
      user: publicUser(record),
      authority: ROUTE_AUTHORITY[record.role] || [],
      authorityLevels: ROUTE_AUTHORITY,
      stats: {
        assessments: mine.filter((e) => e.action === 'assessment.created').length,
        decisions: decisions.length,
        approvals: decisions.filter((e) => e.action === 'decision.approve').length,
        overrides: decisions.filter((e) => e.action === 'decision.override').length,
        referrals: decisions.filter((e) => e.action === 'decision.refer' || e.action === 'decision.reject').length,
      },
      recentActivity: mine.slice(0, 12).map((e) => ({
        id: e.id,
        action: e.action,
        claimId: e.claimId || null,
        at: e.at,
        detail: e.detail || null,
      })),
    });
  });

  app.patch('/api/me', requireUser(secret), async (req, res) => {
    const record = await store.getAdjuster(req.user.sub);
    if (!record) return res.status(401).json({ error: 'unauthenticated', message: 'Sign in to continue.' });

    const body = req.body || {};
    const patch = {};
    if (body.name !== undefined) patch.name = str(body.name, { field: 'name', max: 80, min: 2 });
    if (body.title !== undefined) patch.title = str(body.title, { field: 'title', max: 80, required: false, min: 2 });
    if (body.team !== undefined) patch.team = str(body.team, { field: 'team', max: 80, required: false, min: 2 });
    if (body.phone !== undefined) {
      const phone = str(body.phone, { field: 'phone', max: 30, required: false });
      if (phone && !/^[+()\d\s-]{6,30}$/.test(phone)) {
        fail(400, 'validation_error', 'phone must be a dialable number (digits, spaces, +, -, brackets).');
      }
      patch.phone = phone;
    }
    if (!Object.keys(patch).length) fail(400, 'validation_error', 'Nothing to update.');

    const updated = await store.updateAdjuster(record.id, patch);
    if (!updated) fail(404, 'not_found', 'Adjuster not found.');

    // Re-issue the session so the header and any audit entry use the new name immediately.
    const token = createSessionToken({ id: updated.id, name: updated.name, role: updated.role }, secret);
    res.setHeader('set-cookie', sessionCookie(token, { secure: req.secure || req.headers['x-forwarded-proto'] === 'https' }));
    await store.appendAudit({
      id: newId('aud'),
      action: 'profile.updated',
      actorId: updated.id,
      actorName: updated.name,
      detail: { fields: Object.keys(patch) },
    });
    logger.info('profile_updated', { userId: updated.id, fields: Object.keys(patch) });
    res.json({ user: publicUser(updated) });
  });

  app.post('/api/me/pin', requireUser(secret), async (req, res) => {
    const record = await store.getAdjuster(req.user.sub);
    if (!record) return res.status(401).json({ error: 'unauthenticated', message: 'Sign in to continue.' });

    const currentPin = str(req.body?.currentPin, { field: 'current PIN', max: 32 });
    const newPin = str(req.body?.newPin, { field: 'new PIN', max: 32 });
    if (!/^\d{4,8}$/.test(newPin)) fail(400, 'validation_error', 'New PIN must be 4 to 8 digits.');
    if (newPin === currentPin) fail(400, 'validation_error', 'New PIN must differ from the current PIN.');

    const full = await store.findAdjusterByEmail(record.email);
    if (!full || !verifyPin(currentPin, { salt: full.salt, hash: full.pinHash })) {
      await store.appendAudit({
        id: newId('aud'),
        action: 'auth.pin_change_failed',
        actorId: record.id,
        actorName: record.name,
        detail: { reason: 'current_pin_mismatch' },
      });
      return res.status(403).json({ error: 'invalid_credentials', message: 'Current PIN is incorrect.' });
    }

    const { salt, hash } = hashPin(newPin);
    await store.setAdjusterPin(record.id, { salt, pinHash: hash });
    await store.appendAudit({
      id: newId('aud'),
      action: 'profile.pin_changed',
      actorId: record.id,
      actorName: record.name,
      detail: { digits: newPin.length },
    });
    logger.info('pin_changed', { userId: record.id });
    res.json({ ok: true, message: 'PIN updated. Use the new PIN the next time you sign in.' });
  });

  /* ---------------------------------------------------------------- photo gate */

  // Pre-flight check used by the upload form: the same gate the assessment route enforces,
  // so the adjuster learns why a photo is unusable before a claim is submitted.
  app.post('/api/photo/validate', requireUser(secret), (req, res) => {
    const image = decodeImage(req.body?.image);
    const validation = validateVehiclePhoto(image);
    logger.info('photo_gate', {
      requestId: req.id,
      userId: req.user.sub,
      accepted: validation.accepted,
      score: validation.score,
      reasons: validation.reasons.map((r) => r.code),
    });
    res.json({ validation });
  });

  app.get('/api/adjusters', async (_req, res) => {
    const users = await store.listAdjusters();
    res.json({ adjusters: users.map((u) => ({ name: u.name, email: u.email, role: u.role, team: u.team })) });
  });

  /* ---------------------------------------------------------------- model */

  app.get('/api/model', (_req, res) => {
    res.json({
      modelVersion: ARTIFACT.modelVersion,
      artifactVersion: ARTIFACT.artifactVersion,
      generatedAt: ARTIFACT.generatedAt,
      detector: {
        kind: ARTIFACT.detector.kind,
        cellSize: ARTIFACT.detector.cellSize,
        thresholdSigma: ARTIFACT.detector.thresholdSigma,
        thresholdFloor: ARTIFACT.detector.thresholdFloor,
        minRegionCells: ARTIFACT.detector.minRegionCells,
        featureWeights: ARTIFACT.detector.featureWeights,
        severityWeights: ARTIFACT.detector.severityWeights,
        severityThresholds: ARTIFACT.detector.severityThresholds,
      },
      parts: { labels: ARTIFACT.parts.labels, catalogue: ARTIFACT.parts.catalogue },
      cost: ARTIFACT.cost,
      fraud: {
        features: ARTIFACT.fraud.features,
        intercept: ARTIFACT.fraud.intercept,
        thresholds: ARTIFACT.fraud.thresholds,
        training: ARTIFACT.fraud.training,
      },
      policy: ARTIFACT.policy,
      metric: ARTIFACT.metric,
    });
  });

  /* ---------------------------------------------------------------- claims */

  app.get('/api/claims', requireUser(secret), async (req, res) => {
    const claims = await store.listClaims({ status: req.query.status, q: req.query.q });
    const rows = await Promise.all(
      claims.map(async (claim) => {
        const latest = await store.latestAssessment(claim.id);
        return { ...claim, summary: summarizeAssessment(latest), assessedAt: latest?.createdAt || null };
      })
    );
    res.json({ claims: rows });
  });

  app.post('/api/claims', requireUser(secret), async (req, res) => {
    const body = req.body || {};
    const vehicle = body.vehicle || {};
    const view = VIEWS.has(body.view) ? body.view : 'front';
    const seq = await store.bumpCounter('claim_reference');
    const now = new Date().toISOString();
    const claim = {
      id: newId('clm'),
      reference: `MCV-${new Date().getFullYear()}-${String(seq).padStart(4, '0')}`,
      policyholder: str(body.policyholder, { field: 'policyholder', max: 120 }),
      policyNumber: str(body.policyNumber, { field: 'policyNumber', max: 60 }),
      vehicle: {
        make: str(vehicle.make, { field: 'vehicle.make', max: 60 }),
        model: str(vehicle.model, { field: 'vehicle.model', max: 60 }),
        year: Math.round(num(vehicle.year, { field: 'vehicle.year', min: 1950, max: 2100, required: false }) || new Date().getFullYear()),
        registration: str(vehicle.registration, { field: 'vehicle.registration', max: 20, required: false }),
        colour: str(vehicle.colour, { field: 'vehicle.colour', max: 40, required: false }),
      },
      incidentAt: str(body.incidentAt, { field: 'incidentAt', max: 40 }),
      reportedAt: str(body.reportedAt, { field: 'reportedAt', max: 40, required: false }) || now,
      claimedAmount: num(body.claimedAmount, { field: 'claimedAmount', min: 0, max: 500000, required: false }),
      repairer: str(body.repairer, { field: 'repairer', max: 120, required: false }),
      location: str(body.location, { field: 'location', max: 120, required: false }),
      channel: str(body.channel, { field: 'channel', max: 40, required: false }) || 'mobile_app',
      view,
      status: 'awaiting_assessment',
      notes: str(body.notes, { field: 'notes', max: 2000, required: false }),
      createdBy: req.user.sub,
      createdAt: now,
      updatedAt: now,
    };
    await store.createClaim(claim);
    await store.appendAudit({
      id: newId('aud'),
      action: 'claim.created',
      claimId: claim.id,
      actorId: req.user.sub,
      actorName: req.user.name,
      detail: { reference: claim.reference, claimedAmount: claim.claimedAmount ?? null },
    });
    logger.info('claim_created', { claimId: claim.id, reference: claim.reference, userId: req.user.sub });
    res.status(201).json({ claim });
  });

  app.get('/api/claims/:id', requireUser(secret), async (req, res) => {
    const claim = await store.getClaim(req.params.id);
    if (!claim) fail(404, 'not_found', 'Claim not found.');
    const assessments = await store.listAssessments(claim.id);
    const decisions = await store.listDecisions(claim.id);
    const audit = await store.listAudit({ claimId: claim.id, limit: 100 });
    res.json({
      claim,
      latest: assessments[0] || null,
      assessments,
      decisions,
      audit,
      authority: { route: assessments[0]?.decision?.route || null, allowedRoles: ROUTE_AUTHORITY[assessments[0]?.decision?.route] || [] },
    });
  });

  /* ---------------------------------------------------------------- assessment */

  app.post('/api/claims/:id/assess', requireUser(secret), async (req, res) => {
    const claim = await store.getClaim(req.params.id);
    if (!claim) fail(404, 'not_found', 'Claim not found.');

    const image = decodeImage(req.body?.image);
    const view = VIEWS.has(req.body?.view) ? req.body.view : claim.view;

    // Gate: only a photograph of a vehicle part may enter the damage pipeline. A rejected
    // image is recorded in the audit trail but never produces an assessment.
    const gate = validateVehiclePhoto(image);
    if (!gate.accepted) {
      await store.appendAudit({
        id: newId('aud'),
        action: 'assessment.rejected_photo',
        claimId: claim.id,
        actorId: req.user.sub,
        actorName: req.user.name,
        detail: {
          gateVersion: gate.gateVersion,
          score: gate.score,
          reasons: gate.reasons.map((r) => r.code),
        },
      });
      logger.info('assessment_rejected_photo', {
        claimId: claim.id,
        reasons: gate.reasons.map((r) => r.code),
        score: gate.score,
      });
      return res.status(422).json({
        error: 'not_vehicle_photo',
        message: `This image was not accepted as a vehicle photo. ${gate.summary}`,
        details: {
          reasons: gate.reasons,
          checks: gate.checks,
          score: gate.score,
          threshold: gate.threshold,
          gateVersion: gate.gateVersion,
        },
      });
    }
    // A downscaled JPEG preview travels with the assessment so the adjuster always sees the
    // exact photo the model scored, even after a page reload. Validated and size-capped.
    const preview = req.body?.preview;
    const photoPreview =
      typeof preview === 'string' && /^data:image\/(jpeg|png|webp);base64,/.test(preview) && preview.length <= 900000
        ? preview
        : null;

    const history = await historyFor(store, claim);
    const preHash = (await import('../shared/inference/phash.js')).averageHash(image);
    const duplicate = await store.findClaimByPhotoHash(preHash.hash, claim.id);
    if (duplicate) {
      history.duplicatePhoto = true;
      claim.duplicatePhotoOf = duplicate.reference;
      claim.priorFraudFlags = (claim.priorFraudFlags || 0) + 0;
    }

    const result = runAssessment({ claim, image, history, view });
    const assessment = {
      ...result,
      id: newId('asm'),
      claimId: claim.id,
      createdAt: new Date().toISOString(),
      createdBy: { id: req.user.sub, name: req.user.name },
      photoHash: preHash.hash,
      photoPreview,
      photoGate: { accepted: true, score: gate.score, gateVersion: gate.gateVersion },
      duplicatePhotoOf: duplicate?.reference || null,
      history,
    };
    await store.createAssessment(assessment);
    await store.updateClaim(claim.id, {
      status: 'assessed',
      photoHash: preHash.hash,
      duplicatePhotoOf: duplicate?.reference || null,
      view,
      lastAssessmentId: assessment.id,
    });
    await store.appendAudit({
      id: newId('aud'),
      action: 'assessment.created',
      claimId: claim.id,
      actorId: req.user.sub,
      actorName: req.user.name,
      detail: {
        assessmentId: assessment.id,
        modelVersion: assessment.modelVersion,
        route: assessment.decision.route,
        total: assessment.cost.totals.total,
        fraudScore: assessment.fraud.score,
        photoHash: preHash.hash,
      },
    });
    logger.info('assessment_created', {
      claimId: claim.id,
      assessmentId: assessment.id,
      regions: assessment.damage.regions.length,
      total: assessment.cost.totals.total,
      fraudScore: assessment.fraud.score,
      latencyMs: assessment.latencyMs,
    });
    res.status(201).json({ assessment, claim: await store.getClaim(claim.id) });
  });

  app.get('/api/assessments/:id', requireUser(secret), async (req, res) => {
    const assessment = await store.getAssessment(req.params.id);
    if (!assessment) fail(404, 'not_found', 'Assessment not found.');
    res.json({ assessment });
  });

  /* ---------------------------------------------------------------- decisions */

  app.post('/api/claims/:id/decisions', requireUser(secret), async (req, res) => {
    const claim = await store.getClaim(req.params.id);
    if (!claim) fail(404, 'not_found', 'Claim not found.');
    const assessment = req.body?.assessmentId
      ? await store.getAssessment(req.body.assessmentId)
      : await store.latestAssessment(claim.id);
    if (!assessment) fail(409, 'no_assessment', 'Run an assessment before recording a decision.');

    const action = str(req.body?.action, { field: 'action', max: 20 });
    if (!ACTIONS.has(action)) fail(400, 'validation_error', `action must be one of ${[...ACTIONS].join(', ')}.`);

    const route = assessment.decision.route;
    // Every signed-in adjuster can act on any claim, whatever the photo routes to. When a
    // decision is taken below the authority level the model recommends, it is still recorded —
    // but it is flagged as an authority override and needs a written reason, so the escalation
    // is explainable from the audit trail alone.
    const withinAuthority = canHandleRoute(route, req.user.role);
    const authorityRequired = (ROUTE_AUTHORITY[route] || []).join(' or ') || null;

    const reason = str(req.body?.reason, { field: 'reason', max: 1000, required: action !== 'approve', min: 5 });
    if (!withinAuthority && !reason) {
      fail(
        400,
        'validation_error',
        `Signing this claim below ${authorityRequired} authority needs a written reason for the audit trail.`
      );
    }
    const amount = num(req.body?.amount, { field: 'amount', min: 0, max: 500000, required: action === 'approve' || action === 'override' });

    const recommended = assessment.decision.recommendedAmount ?? assessment.cost.totals.total;
    if (action === 'override' && amount !== undefined && Math.abs(amount - recommended) < 0.01 && !reason) {
      fail(400, 'validation_error', 'An override that keeps the same amount still needs a reason.');
    }

    const decision = {
      id: newId('dec'),
      claimId: claim.id,
      assessmentId: assessment.id,
      action,
      amount: amount ?? null,
      recommendedAmount: recommended,
      delta: amount === undefined ? 0 : Math.round((amount - recommended) * 100) / 100,
      reason: reason || 'Machine recommendation accepted.',
      actorId: req.user.sub,
      actorName: req.user.name,
      actorRole: req.user.role,
      route,
      routeLabel: assessment.decision.routeLabel,
      withinAuthority,
      authorityOverride: !withinAuthority,
      authorityRequired,
      modelVersion: assessment.modelVersion,
      createdAt: new Date().toISOString(),
    };
    await store.createDecision(decision);
    const status = { approve: 'approved', override: 'overridden', refer: 'referred', reject: 'rejected' }[action];
    await store.updateClaim(claim.id, { status });
    await store.appendAudit({
      id: newId('aud'),
      action: `decision.${action}`,
      claimId: claim.id,
      actorId: req.user.sub,
      actorName: req.user.name,
      detail: {
        decisionId: decision.id,
        assessmentId: assessment.id,
        amount: decision.amount,
        recommendedAmount: recommended,
        delta: decision.delta,
        reason: decision.reason,
        route,
        authorityOverride: decision.authorityOverride,
        authorityRequired,
      },
    });
    logger.info('decision_recorded', {
      claimId: claim.id,
      decisionId: decision.id,
      action,
      amount: decision.amount,
      delta: decision.delta,
      role: req.user.role,
      authorityOverride: decision.authorityOverride,
    });
    res.status(201).json({ decision, claim: await store.getClaim(claim.id) });
  });

  /* ---------------------------------------------------------------- audit & metrics */

  app.get('/api/audit', requireUser(secret), async (req, res) => {
    const limit = Math.min(200, Math.max(1, Number(req.query.limit) || 50));
    const events = await store.listAudit({ limit, claimId: req.query.claimId });
    res.json({ events });
  });

  app.get('/api/audit/verify', requireUser(secret), async (_req, res) => {
    const result = await store.verifyAuditChain();
    // `ok` is the contract the dashboard reads; `valid` is the store's own wording.
    res.json({ ok: Boolean(result.valid), ...result });
  });

  app.get('/api/metrics', requireUser(secret), async (_req, res) => {
    const stats = await store.stats();
    res.json({
      ...stats,
      modelVersion: ARTIFACT.modelVersion,
      runtime: metrics.snapshot(),
      store: store.driverName,
    });
  });

  /* ---------------------------------------------------------------- health */

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      modelVersion: ARTIFACT.modelVersion,
      store: store.driverName,
      uptimeSeconds: Math.round(process.uptime()),
    });
  });

  /* ---------------------------------------------------------------- errors */

  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'not_found', message: 'Unknown API route.' });
  });

  // eslint-disable-next-line no-unused-vars
  app.use((err, req, res, _next) => {
    if (err instanceof HttpError) {
      return res.status(err.status).json({ error: err.code, message: err.message, details: err.details });
    }
    if (err?.type === 'entity.too.large') {
      return res.status(413).json({ error: 'payload_too_large', message: 'Photo is too large. Use an image under 10 MB.' });
    }
    if (err instanceof SyntaxError && 'body' in err) {
      return res.status(400).json({ error: 'invalid_json', message: 'Request body is not valid JSON.' });
    }
    logger.error('unhandled_error', { requestId: req.id, message: err?.message, stack: err?.stack });
    res.status(500).json({ error: 'internal_error', message: 'Something went wrong processing this request.' });
  });

  return app;
}

function createMetrics() {
  const counters = new Map();
  const latencies = [];
  const bump = (key) => counters.set(key, (counters.get(key) || 0) + 1);
  return {
    observe(method, path, status, latencyMs) {
      bump(`${method} ${status >= 500 ? '5xx' : status >= 400 ? '4xx' : '2xx'}`);
      latencies.push(latencyMs);
      if (latencies.length > 500) latencies.shift();
    },
    snapshot() {
      const sorted = [...latencies].sort((a, b) => a - b);
      const p = (q) => (sorted.length ? Math.round(sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] * 100) / 100 : 0);
      return {
        requests: Object.fromEntries(counters),
        latencyMs: { p50: p(0.5), p95: p(0.95), p99: p(0.99), samples: sorted.length },
        memoryMb: Math.round(process.memoryUsage().rss / 1048576),
      };
    },
  };
}

export { isDuplicate };
