-- InsureClaim Vision — PostgreSQL schema
--
-- The application runs against this schema when DATABASE_URL is set; without it the
-- platform uses the bundled JSON document store so the demo has zero infrastructure.
-- Records are stored as typed rows with a JSONB `doc` for the model payload: the claim
-- and assessment objects are immutable evidence bundles, so keeping the model output as a
-- single JSONB document guarantees an audit can replay exactly what the adjuster saw.
-- Relational columns carry the fields the platform queries, filters and joins on, and the
-- views at the bottom expose the model output relationally for BI / SQL analytics.

CREATE TABLE IF NOT EXISTS adjusters (
  id          TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  email       TEXT NOT NULL UNIQUE,
  role        TEXT NOT NULL CHECK (role IN ('adjuster', 'senior', 'siu')),
  team        TEXT,
  title       TEXT,
  phone       TEXT,
  salt        TEXT NOT NULL,
  pin_hash    TEXT NOT NULL,
  active      BOOLEAN NOT NULL DEFAULT TRUE,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Self-service profile editing (PATCH /api/me) and PIN rotation (POST /api/me/pin).
ALTER TABLE adjusters ADD COLUMN IF NOT EXISTS title TEXT;
ALTER TABLE adjusters ADD COLUMN IF NOT EXISTS phone TEXT;
ALTER TABLE adjusters ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();

CREATE TABLE IF NOT EXISTS claims (
  id             TEXT PRIMARY KEY,
  reference      TEXT NOT NULL UNIQUE,
  policy_number  TEXT NOT NULL,
  policyholder   TEXT NOT NULL,
  status         TEXT NOT NULL DEFAULT 'new',
  view           TEXT NOT NULL DEFAULT 'front',
  incident_at    TIMESTAMPTZ,
  claimed_amount NUMERIC(12, 2),
  photo_hash     TEXT,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  doc            JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS claims_policy_number_idx ON claims (policy_number);
CREATE INDEX IF NOT EXISTS claims_status_idx ON claims (status);
CREATE INDEX IF NOT EXISTS claims_photo_hash_idx ON claims (photo_hash);

CREATE TABLE IF NOT EXISTS assessments (
  id            TEXT PRIMARY KEY,
  claim_id      TEXT NOT NULL REFERENCES claims (id) ON DELETE CASCADE,
  model_version TEXT NOT NULL,
  route         TEXT,
  total_amount  NUMERIC(12, 2),
  fraud_score   NUMERIC(5, 4),
  severity      TEXT,
  latency_ms    INTEGER,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  doc           JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS assessments_claim_idx ON assessments (claim_id, created_at DESC);
CREATE INDEX IF NOT EXISTS assessments_route_idx ON assessments (route);

CREATE TABLE IF NOT EXISTS decisions (
  id            TEXT PRIMARY KEY,
  claim_id      TEXT NOT NULL REFERENCES claims (id) ON DELETE CASCADE,
  assessment_id TEXT,
  actor_id      TEXT NOT NULL,
  actor_name    TEXT NOT NULL,
  actor_role    TEXT NOT NULL,
  action        TEXT NOT NULL CHECK (action IN ('approve', 'override', 'refer', 'reject')),
  amount        NUMERIC(12, 2),
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  doc           JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS decisions_claim_idx ON decisions (claim_id, created_at DESC);

-- Append-only, hash-chained audit trail. `prev_hash` + `hash` make tampering detectable:
-- changing any historical row breaks every subsequent hash (GET /api/audit/verify).
CREATE TABLE IF NOT EXISTS audit_events (
  seq        BIGSERIAL PRIMARY KEY,
  id         TEXT NOT NULL,
  claim_id   TEXT,
  action     TEXT NOT NULL,
  actor_id   TEXT,
  actor_name TEXT,
  at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  prev_hash  TEXT NOT NULL,
  hash       TEXT NOT NULL,
  doc        JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS audit_claim_idx ON audit_events (claim_id, seq DESC);
CREATE INDEX IF NOT EXISTS audit_action_idx ON audit_events (action);

CREATE TABLE IF NOT EXISTS counters (
  key   TEXT PRIMARY KEY,
  value BIGINT NOT NULL DEFAULT 0
);

-- Analytics views ------------------------------------------------------------------

CREATE OR REPLACE VIEW damage_items AS
SELECT
  a.claim_id,
  a.id                        AS assessment_id,
  a.created_at,
  item->>'part'               AS part,
  item->>'severity'           AS severity,
  (item->>'subtotal')::NUMERIC AS subtotal,
  (item->>'confidence')::NUMERIC AS confidence
FROM assessments a
CROSS JOIN LATERAL jsonb_array_elements(a.doc->'cost'->'items') AS item;

CREATE OR REPLACE VIEW fraud_contributions AS
SELECT
  a.claim_id,
  a.id                                        AS assessment_id,
  a.created_at,
  c->>'key'                                   AS feature,
  (c->>'value')::NUMERIC                      AS value,
  (c->>'contribution')::NUMERIC               AS log_odds_contribution
FROM assessments a
CROSS JOIN LATERAL jsonb_array_elements(a.doc->'fraud'->'contributions') AS c;

CREATE OR REPLACE VIEW adjuster_performance AS
SELECT
  actor_id,
  actor_name,
  count(*)                                            AS decisions,
  count(*) FILTER (WHERE action = 'override')         AS overrides,
  count(*) FILTER (WHERE action = 'approve')          AS approvals,
  round(avg(amount), 2)                               AS avg_amount
FROM decisions
GROUP BY actor_id, actor_name;
