/**
 * PostgreSQL driver (selected automatically when DATABASE_URL is set).
 *
 * Mirrors the JSON driver's async interface one-for-one, so no route or React component
 * knows which store is active. Claims, assessments and decisions are immutable evidence
 * bundles stored as JSONB alongside the relational columns used for querying; the audit
 * trail is append-only with a hash chain identical to the JSON driver.
 */

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import pg from 'pg';
import { seedAdjusters } from './auth.js';
import { newId, auditHash, canonicalJson } from './store.js';
import { isDuplicate } from '../shared/inference/phash.js';

const here = path.dirname(fileURLToPath(import.meta.url));

export class PostgresStore {
  constructor({ connectionString, ssl } = {}) {
    this.driverName = 'postgres';
    this.pool = new pg.Pool({
      connectionString,
      ssl: ssl ?? (/sslmode=require/.test(connectionString || '') ? { rejectUnauthorized: false } : undefined),
      max: 5,
    });
  }

  async init() {
    const schema = await fs.readFile(path.join(here, '..', 'db', 'schema.sql'), 'utf8');
    await this.pool.query(schema);
    const { rows } = await this.pool.query('SELECT count(*)::int AS n FROM adjusters');
    if (rows[0].n === 0) {
      for (const user of seedAdjusters()) {
        await this.pool.query(
          `INSERT INTO adjusters (id, name, email, role, team, title, phone, salt, pin_hash, active, created_at)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) ON CONFLICT (email) DO NOTHING`,
          [user.id, user.name, user.email, user.role, user.team, user.title ?? null, user.phone ?? null, user.salt, user.pinHash, user.active, user.createdAt]
        );
      }
    }
    return this;
  }

  async listAdjusters() {
    const { rows } = await this.pool.query(
      'SELECT id, name, email, role, team, title, phone, active, created_at FROM adjusters ORDER BY created_at'
    );
    return rows.map((r) => ({ id: r.id, name: r.name, email: r.email, role: r.role, team: r.team, title: r.title, phone: r.phone, active: r.active, createdAt: r.created_at }));
  }

  async findAdjusterByEmail(email) {
    const { rows } = await this.pool.query('SELECT * FROM adjusters WHERE lower(email) = lower($1)', [email]);
    if (!rows.length) return null;
    const r = rows[0];
    return { id: r.id, name: r.name, email: r.email, role: r.role, team: r.team, title: r.title, phone: r.phone, salt: r.salt, pinHash: r.pin_hash, active: r.active };
  }

  async getAdjuster(id) {
    const { rows } = await this.pool.query(
      'SELECT id, name, email, role, team, title, phone, active, updated_at FROM adjusters WHERE id = $1',
      [id]
    );
    if (!rows.length) return null;
    const r = rows[0];
    return {
      id: r.id,
      name: r.name,
      email: r.email,
      role: r.role,
      team: r.team,
      title: r.title,
      phone: r.phone,
      active: r.active,
      updatedAt: r.updated_at,
    };
  }

  async updateAdjuster(id, patch) {
    const allowed = ['name', 'title', 'team', 'phone'];
    const sets = [];
    const params = [id];
    for (const key of allowed) {
      if (patch[key] === undefined) continue;
      params.push(patch[key]);
      sets.push(`${key} = $${params.length}`);
    }
    if (!sets.length) return this.getAdjuster(id);
    await this.pool.query(
      `UPDATE adjusters SET ${sets.join(', ')}, updated_at = now() WHERE id = $1`,
      params
    );
    return this.getAdjuster(id);
  }

  async setAdjusterPin(id, { salt, pinHash }) {
    const { rowCount } = await this.pool.query(
      'UPDATE adjusters SET salt = $2, pin_hash = $3, updated_at = now() WHERE id = $1',
      [id, salt, pinHash]
    );
    return rowCount > 0;
  }

  async listClaims({ status, q } = {}) {
    const clauses = [];
    const params = [];
    if (status && status !== 'all') {
      params.push(status);
      clauses.push(`status = $${params.length}`);
    }
    if (q) {
      params.push(`%${q}%`);
      clauses.push(`(reference ILIKE $${params.length} OR policyholder ILIKE $${params.length} OR policy_number ILIKE $${params.length})`);
    }
    const where = clauses.length ? `WHERE ${clauses.join(' AND ')}` : '';
    const { rows } = await this.pool.query(`SELECT doc FROM claims ${where} ORDER BY created_at DESC`, params);
    return rows.map((r) => r.doc);
  }

  async getClaim(id) {
    const { rows } = await this.pool.query('SELECT doc FROM claims WHERE id = $1', [id]);
    return rows[0]?.doc || null;
  }

  async createClaim(claim) {
    await this.pool.query(
      `INSERT INTO claims (id, reference, policy_number, policyholder, status, view, incident_at, claimed_amount, photo_hash, created_at, updated_at, doc)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)`,
      [claim.id, claim.reference, claim.policyNumber, claim.policyholder, claim.status, claim.view,
        claim.incidentAt, claim.claimedAmount ?? null, claim.photoHash ?? null, claim.createdAt, claim.updatedAt, claim]
    );
    return claim;
  }

  async updateClaim(id, patch) {
    const current = await this.getClaim(id);
    if (!current) return null;
    const next = { ...current, ...patch, updatedAt: new Date().toISOString() };
    await this.pool.query(
      `UPDATE claims SET status = $2, photo_hash = $3, claimed_amount = $4, updated_at = $5, doc = $6 WHERE id = $1`,
      [id, next.status, next.photoHash ?? null, next.claimedAmount ?? null, next.updatedAt, next]
    );
    return next;
  }

  async listAssessments(claimId) {
    const { rows } = await this.pool.query(
      'SELECT doc FROM assessments WHERE claim_id = $1 ORDER BY created_at DESC',
      [claimId]
    );
    return rows.map((r) => r.doc);
  }

  async getAssessment(id) {
    const { rows } = await this.pool.query('SELECT doc FROM assessments WHERE id = $1', [id]);
    return rows[0]?.doc || null;
  }

  async latestAssessment(claimId) {
    const { rows } = await this.pool.query(
      'SELECT doc FROM assessments WHERE claim_id = $1 ORDER BY created_at DESC LIMIT 1',
      [claimId]
    );
    return rows[0]?.doc || null;
  }

  async createAssessment(a) {
    await this.pool.query(
      `INSERT INTO assessments (id, claim_id, model_version, route, total_amount, fraud_score, severity, latency_ms, created_at, doc)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)`,
      [a.id, a.claimId, a.modelVersion, a.decision?.route ?? null, a.cost?.totals?.total ?? null,
        a.fraud?.score ?? null, a.damage?.overallSeverity ?? null, a.latencyMs ?? null, a.createdAt, a]
    );
    return a;
  }

  async listDecisions(claimId) {
    const { rows } = await this.pool.query(
      'SELECT doc FROM decisions WHERE claim_id = $1 ORDER BY created_at DESC',
      [claimId]
    );
    return rows.map((r) => r.doc);
  }

  async createDecision(d) {
    await this.pool.query(
      `INSERT INTO decisions (id, claim_id, assessment_id, actor_id, actor_name, actor_role, action, amount, created_at, doc)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)`,
      [d.id, d.claimId, d.assessmentId ?? null, d.actorId, d.actorName, d.actorRole, d.action, d.amount ?? null, d.createdAt, d]
    );
    return d;
  }

  async appendAudit(event) {
    const client = await this.pool.connect();
    try {
      await client.query('BEGIN');
      const { rows } = await client.query('SELECT seq, hash FROM audit_events ORDER BY seq DESC LIMIT 1');
      const prev = rows[0];
      const record = {
        seq: prev ? Number(prev.seq) + 1 : 1,
        prevHash: prev?.hash || 'genesis',
        ...event,
        at: event.at || new Date().toISOString(),
      };
      record.hash = auditHash(record.prevHash, record.seq, record);
      await client.query(
        `INSERT INTO audit_events (seq, id, claim_id, action, actor_id, actor_name, at, prev_hash, hash, doc)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)`,
        [record.seq, record.id, record.claimId ?? null, record.action, record.actorId ?? null,
          record.actorName ?? null, record.at, record.prevHash, record.hash, record]
      );
      await client.query('COMMIT');
      return record;
    } catch (error) {
      await client.query('ROLLBACK');
      throw error;
    } finally {
      client.release();
    }
  }

  async listAudit({ limit = 50, claimId } = {}) {
    const params = [];
    let where = '';
    if (claimId) {
      params.push(claimId);
      where = 'WHERE claim_id = $1';
    }
    params.push(limit);
    const { rows } = await this.pool.query(
      `SELECT doc FROM audit_events ${where} ORDER BY seq DESC LIMIT $${params.length}`,
      params
    );
    return rows.map((r) => r.doc);
  }

  async verifyAuditChain() {
    const { rows } = await this.pool.query(
      'SELECT seq, prev_hash, hash, doc FROM audit_events ORDER BY seq ASC'
    );
    let prevHash = 'genesis';
    for (const row of rows) {
      const expected = auditHash(prevHash, Number(row.seq), row.doc);
      if (row.prev_hash !== prevHash || row.hash !== expected) {
        return { valid: false, brokenAtSeq: Number(row.seq), length: rows.length };
      }
      prevHash = row.hash;
    }
    return { valid: true, length: rows.length, head: prevHash };
  }

  async findClaimByPhotoHash(hash, excludeClaimId) {
    const { rows } = await this.pool.query(
      'SELECT doc FROM claims WHERE photo_hash IS NOT NULL AND id <> $1',
      [excludeClaimId || '']
    );
    const match = rows.find((r) => isDuplicate(r.doc.photoHash, hash));
    return match?.doc || null;
  }

  async stats() {
    const one = async (sql) => (await this.pool.query(sql)).rows[0];
    const counts = await one(`SELECT
        (SELECT count(*) FROM claims)::int AS claims,
        (SELECT count(*) FROM assessments)::int AS assessments,
        (SELECT count(*) FROM decisions)::int AS decisions,
        (SELECT count(*) FROM audit_events)::int AS audit_events`);
    const money = await one(`SELECT
        COALESCE(sum(total_amount), 0)::float AS total_assessed,
        COALESCE(avg(latency_ms), 0)::float AS avg_latency,
        COALESCE(avg(fraud_score) * 100, 0)::float AS avg_fraud`);
    const approved = await one(
      `SELECT COALESCE(sum(amount), 0)::float AS total FROM decisions WHERE action = 'approve'`
    );
    const byRoute = await this.pool.query('SELECT route, count(*)::int AS n FROM assessments GROUP BY route');
    const byBand = await this.pool.query(
      `SELECT doc->'fraud'->>'band' AS band, count(*)::int AS n FROM assessments GROUP BY 1`
    );
    const bySeverity = await this.pool.query('SELECT severity, count(*)::int AS n FROM assessments GROUP BY severity');
    const byStatus = await this.pool.query('SELECT status, count(*)::int AS n FROM claims GROUP BY status');
    const overrides = await one(`SELECT count(*)::int AS n FROM decisions WHERE action = 'override'`);
    const toMap = (rows, key) => rows.reduce((acc, r) => ({ ...acc, [r[key] || 'unknown']: r.n }), {});
    return {
      claims: counts.claims,
      assessments: counts.assessments,
      decisions: counts.decisions,
      auditEvents: counts.audit_events,
      byStatus: toMap(byStatus.rows, 'status'),
      byRoute: toMap(byRoute.rows, 'route'),
      byFraudBand: toMap(byBand.rows, 'band'),
      bySeverity: toMap(bySeverity.rows, 'severity'),
      totalAssessed: Math.round(money.total_assessed * 100) / 100,
      totalApproved: Math.round(approved.total * 100) / 100,
      avgLatencyMs: Math.round(money.avg_latency * 100) / 100,
      avgFraudScore: Math.round(money.avg_fraud * 100) / 100,
      overrideRate: counts.assessments
        ? Math.round((overrides.n / counts.assessments) * 10000) / 100
        : 0,
    };
  }

  async counters() {
    const { rows } = await this.pool.query('SELECT key, value FROM counters');
    return rows.reduce((acc, r) => ({ ...acc, [r.key]: Number(r.value) }), {});
  }

  async bumpCounter(key, by = 1) {
    const { rows } = await this.pool.query(
      `INSERT INTO counters (key, value) VALUES ($1, $2)
       ON CONFLICT (key) DO UPDATE SET value = counters.value + $2 RETURNING value`,
      [key, by]
    );
    return Number(rows[0].value);
  }
}

export { newId, canonicalJson };
