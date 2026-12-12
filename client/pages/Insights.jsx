import React, { useEffect, useState } from 'react';
import { api } from '../lib/api.js';
import { currency, pct, titleCase, BAND_TONE, SEVERITY_TONE } from '../lib/format.js';
import { Alert, Badge, Card, Spinner, Stat } from '../components/ui.jsx';

function Bars({ data, tone = 'accent', labels = {} }) {
  const entries = Object.entries(data || {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...entries.map(([, v]) => v));
  if (!entries.length) return <div className="faint small">No data yet — run an assessment.</div>;
  return (
    <div className="stack" style={{ gap: 10 }}>
      {entries.map(([key, value]) => (
        <div key={key}>
          <div className="row between small" style={{ marginBottom: 4 }}>
            <span>{labels[key] || titleCase(key || 'unknown')}</span>
            <span className="faint">{value}</span>
          </div>
          <div className="bar-track">
            <div className={`bar-fill ${tone}`} style={{ width: `${(value / max) * 100}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}

export default function Insights() {
  const [metrics, setMetrics] = useState(null);
  const [chain, setChain] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        const [m, c] = await Promise.all([api.metrics(), api.verifyAudit()]);
        setMetrics(m);
        setChain(c);
      } catch (err) {
        setError(err.message);
      }
    })();
  }, []);

  if (error) return <Alert tone="error">{error}</Alert>;
  if (!metrics) return <Spinner label="Crunching portfolio metrics…" />;

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Portfolio insights</h1>
          <p>Live operational metrics computed from the claim store — the same numbers the model governance pack reports.</p>
        </div>
        <Badge tone="neutral">store: {metrics.store}</Badge>
      </header>

      <div className="grid cols-4" style={{ marginBottom: 18 }}>
        <Stat label="Claims" value={metrics.claims} sub={`${metrics.assessments} machine assessments`} />
        <Stat label="Human decisions" value={metrics.decisions} sub={`${currency(metrics.totalApproved)} approved value`} />
        <Stat
          label="Override rate"
          value={`${metrics.overrideRate}%`}
          sub="share of assessments changed by an adjuster"
          tone={metrics.overrideRate > 25 ? 'warn' : 'ok'}
        />
        <Stat
          label="Mean inference"
          value={`${Math.round(metrics.avgLatencyMs)} ms`}
          sub={`mean fraud score ${metrics.avgFraudScore}%`}
        />
      </div>

      <div className="grid cols-3">
        <Card title="Routing mix" hint="machine recommendation">
          <Bars
            data={metrics.byRoute}
            labels={{
              auto_approve: 'Straight-through eligible',
              adjuster_review: 'Adjuster review',
              senior_review: 'Senior review',
              siu_referral: 'SIU referral',
            }}
          />
        </Card>
        <Card title="Fraud bands">
          <Bars data={metrics.byFraudBand} tone="warn" />
        </Card>
        <Card title="Damage severity">
          <Bars data={metrics.bySeverity} tone="bad" />
        </Card>
        <Card title="Claim status">
          <Bars data={metrics.byStatus} />
        </Card>
        <Card title="Audit chain integrity" hint="tamper evidence">
          {chain ? (
            <div className="stack">
              <div className="row between">
                <span className="muted small">Status</span>
                <Badge tone={chain.ok ? 'ok' : 'bad'}>{chain.ok ? 'Chain verified' : 'Broken chain'}</Badge>
              </div>
              <div className="row between">
                <span className="muted small">Events checked</span>
                <span>{chain.events ?? metrics.auditEvents}</span>
              </div>
              <div className="row between">
                <span className="muted small">Head hash</span>
                <span className="mono small">{String(chain.head || chain.lastHash || '—').slice(0, 18)}…</span>
              </div>
              <Alert tone="info">
                Each event stores the hash of its predecessor, so editing or deleting history breaks the chain and is
                detected on verify.
              </Alert>
            </div>
          ) : (
            <Spinner label="Verifying…" />
          )}
        </Card>
        <Card title="Runtime counters" hint="since boot">
          <dl className="kv">
            <dt>Assessments served</dt>
            <dd>{metrics.runtime?.assessments ?? 0}</dd>
            <dt>Decisions recorded</dt>
            <dd>{metrics.runtime?.decisions ?? 0}</dd>
            <dt>Mean latency</dt>
            <dd>{Math.round(metrics.runtime?.meanLatencyMs || 0)} ms</dd>
            <dt>Model version</dt>
            <dd className="mono small">{metrics.modelVersion}</dd>
          </dl>
        </Card>
      </div>
    </>
  );
}
