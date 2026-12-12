/**
 * Persistence layer.
 *
 * Two interchangeable drivers behind one async interface:
 *   - `json`     : single-file document store (default; zero infrastructure, used for the
 *                  hosted demo and local development)
 *   - `postgres` : PostgreSQL via `pg`, selected automatically when DATABASE_URL is set
 *
 * Both drivers keep identical record shapes, so the API, dashboard and audit trail are
 * driver-agnostic. See `db/schema.sql` for the PostgreSQL schema and analytics views.
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { seedAdjusters } from './auth.js';
import { isDuplicate } from '../shared/inference/phash.js';

export const sha256 = (value) => crypto.createHash('sha256').update(value).digest('hex');
export const newId = (prefix) => `${prefix}_${crypto.randomBytes(8).toString('hex')}`;

/**
 * Deterministic JSON serialisation (object keys sorted recursively).
 * Audit hashes must not depend on key insertion order, otherwise a PostgreSQL JSONB
 * round-trip (which re-orders keys) would look like tampering.
 */
export function canonicalJson(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  const keys = Object.keys(value).filter((k) => value[k] !== undefined).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(value[k])}`).join(',')}}`;
}

/** Compute the audit-chain hash for an event record. */
export function auditHash(prevHash, seq, record) {
  const { hash, ...rest } = record;
  return sha256(`${prevHash}|${seq}|${canonicalJson(rest)}`);
}

const EMPTY = () => ({ claims: [], assessments: [], decisions: [], audit: [], adjusters: [], counters: {} });

/* ------------------------------------------------------------------ JSON driver */

class JsonStore {
  constructor({ file }) {
    this.file = file;
    this.driverName = 'json';
    this.data = EMPTY();
    this.writeQueue = Promise.resolve();
  }

  async init() {
    await fs.mkdir(path.dirname(this.file), { recursive: true });
    try {
      const raw = await fs.readFile(this.file, 'utf8');
      this.data = { ...EMPTY(), ...JSON.parse(raw) };
    } catch {
      this.data = EMPTY();
    }
    if (!this.data.adjusters.length) this.data.adjusters = seedAdjusters();
    await this.persist();
    return this;
  }

  persist() {
    const snapshot = JSON.stringify(this.data, null, 2);
    this.writeQueue = this.writeQueue.then(() => fs.writeFile(this.file, snapshot));
    return this.writeQueue;
  }

  async listAdjusters() {
    return this.data.adjusters.map(({ salt, pinHash, ...u }) => u);
  }

  async findAdjusterByEmail(email) {
    return this.data.adjusters.find((u) => u.email.toLowerCase() === String(email).toLowerCase()) || null;
  }

  async getAdjuster(id) {
    const { salt, pinHash, ...rest } = this.data.adjusters.find((u) => u.id === id) || {};
    return rest.id ? rest : null;
  }

  /** Update the editable profile fields of an adjuster; returns the public record. */
  async updateAdjuster(id, patch) {
    const user = this.data.adjusters.find((u) => u.id === id);
    if (!user) return null;
    Object.assign(user, patch, { updatedAt: new Date().toISOString() });
    await this.persist();
    const { salt, pinHash, ...rest } = user;
    return rest;
  }

  /** Replace the derived PIN (salt + scrypt hash). The plaintext PIN is never stored. */
  async setAdjusterPin(id, { salt, pinHash }) {
    const user = this.data.adjusters.find((u) => u.id === id);
    if (!user) return null;
    user.salt = salt;
    user.pinHash = pinHash;
    user.updatedAt = new Date().toISOString();
    await this.persist();
    return true;
  }

  async listClaims({ status, q } = {}) {
    let rows = [...this.data.claims];
    if (status && status !== 'all') rows = rows.filter((c) => c.status === status);
    if (q) {
      const needle = String(q).toLowerCase();
      rows = rows.filter((c) =>
        [c.reference, c.policyholder, c.policyNumber, c.vehicle?.registration, c.vehicle?.make, c.vehicle?.model]
          .filter(Boolean)
          .some((v) => String(v).toLowerCase().includes(needle))
      );
    }
    return rows.sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
  }

  async getClaim(id) {
    return this.data.claims.find((c) => c.id === id) || null;
  }

  async createClaim(claim) {
    this.data.claims.push(claim);
    await this.persist();
    return claim;
  }

  async updateClaim(id, patch) {
    const claim = await this.getClaim(id);
    if (!claim) return null;
    Object.assign(claim, patch, { updatedAt: new Date().toISOString() });
    await this.persist();
    return claim;
  }

  async listAssessments(claimId) {
    return this.data.assessments
      .filter((a) => a.claimId === claimId)
      .sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
  }

  async getAssessment(id) {
    return this.data.assessments.find((a) => a.id === id) || null;
  }

  async latestAssessment(claimId) {
    const rows = await this.listAssessments(claimId);
    return rows[0] || null;
  }

  async createAssessment(assessment) {
    this.data.assessments.push(assessment);
    await this.persist();
    return assessment;
  }

  async listDecisions(claimId) {
    return this.data.decisions
      .filter((d) => d.claimId === claimId)
      .sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
  }

  async createDecision(decision) {
    this.data.decisions.push(decision);
    await this.persist();
    return decision;
  }

  async appendAudit(event) {
    const prev = this.data.audit[this.data.audit.length - 1];
    const record = {
      seq: (prev?.seq || 0) + 1,
      prevHash: prev?.hash || 'genesis',
      ...event,
      at: event.at || new Date().toISOString(),
    };
    record.hash = auditHash(record.prevHash, record.seq, record);
    this.data.audit.push(record);
    await this.persist();
    return record;
  }

  async listAudit({ limit = 50, claimId } = {}) {
    let rows = [...this.data.audit];
    if (claimId) rows = rows.filter((e) => e.claimId === claimId);
    return rows.sort((a, b) => b.seq - a.seq).slice(0, limit);
  }

  async verifyAuditChain() {
    return verifyChain(this.data.audit);
  }

  async findClaimByPhotoHash(hash, excludeClaimId) {
    return (
      this.data.claims.find(
        (c) => c.id !== excludeClaimId && c.photoHash && isDuplicate(c.photoHash, hash)
      ) || null
    );
  }

  async stats() {
    const claims = this.data.claims;
    const assessments = this.data.assessments;
    const decisions = this.data.decisions;
    return {
      claims: claims.length,
      assessments: assessments.length,
      decisions: decisions.length,
      auditEvents: this.data.audit.length,
      byStatus: countBy(claims, (c) => c.status),
      byRoute: countBy(assessments, (a) => a.decision?.route),
      byFraudBand: countBy(assessments, (a) => a.fraud?.band),
      bySeverity: countBy(assessments, (a) => a.damage?.overallSeverity),
      totalAssessed: round2(assessments.reduce((a, s) => a + (s.cost?.totals?.total || 0), 0)),
      totalApproved: round2(
        decisions.filter((d) => d.action === 'approve').reduce((a, d) => a + (d.amount || 0), 0)
      ),
      avgLatencyMs: assessments.length
        ? round2(assessments.reduce((a, s) => a + (s.latencyMs || 0), 0) / assessments.length)
        : 0,
      avgFraudScore: assessments.length
        ? round2((assessments.reduce((a, s) => a + (s.fraud?.score || 0), 0) / assessments.length) * 100)
        : 0,
      overrideRate: assessments.length ? round2((decisions.filter((d) => d.action === 'override').length / assessments.length) * 100) : 0,
    };
  }

  async counters() {
    return this.data.counters;
  }

  async bumpCounter(key, by = 1) {
    this.data.counters[key] = (this.data.counters[key] || 0) + by;
    await this.persist();
    return this.data.counters[key];
  }
}

/* ------------------------------------------------------------------ helpers */

export function verifyChain(events) {
  let prevHash = 'genesis';
  let seq = 0;
  for (const event of events) {
    seq += 1;
    const expected = auditHash(prevHash, seq, event);
    if (event.seq !== seq || event.prevHash !== prevHash || event.hash !== expected) {
      return { valid: false, brokenAtSeq: event.seq, length: events.length };
    }
    prevHash = event.hash;
  }
  return { valid: true, length: events.length, head: prevHash };
}

const countBy = (rows, fn) =>
  rows.reduce((acc, row) => {
    const key = fn(row) || 'unknown';
    acc[key] = (acc[key] || 0) + 1;
    return acc;
  }, {});

const round2 = (v) => Math.round(v * 100) / 100;

/** History features consumed by the fraud model (frequency, flags, repairer concentration). */
export async function historyFor(store, claim) {
  const all = await store.listClaims({});
  const samePolicy = all.filter((c) => c.policyNumber === claim.policyNumber && c.id !== claim.id);
  const twelveMonthsAgo = Date.now() - 365 * 86400000;
  const recent = samePolicy.filter((c) => new Date(c.incidentAt || c.createdAt).getTime() >= twelveMonthsAgo);
  const sameRepairer = samePolicy.filter((c) => c.repairer && c.repairer === claim.repairer);
  const priorFraudFlags = samePolicy.reduce((a, c) => a + (c.priorFraudFlags || 0), 0);
  return {
    claimsLast12m: recent.length,
    priorFraudFlags,
    repairerShare: samePolicy.length ? sameRepairer.length / samePolicy.length : 0,
    duplicatePhoto: Boolean(claim.duplicatePhotoOf),
  };
}

/** Factory: picks the driver from the environment. */
export async function createStore({ logger } = {}) {
  if (process.env.DATABASE_URL) {
    const { PostgresStore } = await import('./store-postgres.js');
    const store = new PostgresStore({ connectionString: process.env.DATABASE_URL });
    await store.init();
    logger?.info('store_ready', { driver: 'postgres' });
    return store;
  }
  const file = process.env.DATA_FILE || path.join(process.cwd(), 'data', 'store.json');
  const store = await new JsonStore({ file }).init();
  logger?.info('store_ready', { driver: 'json', file });
  return store;
}

export { JsonStore };
