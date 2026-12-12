import React, { useEffect, useMemo, useState } from 'react';
import { api } from '../lib/api.js';
import { currency, timeAgo, titleCase, SEVERITY_TONE, BAND_TONE, STATUS_TONE } from '../lib/format.js';
import { Alert, Badge, Card, Spinner, Stat } from '../components/ui.jsx';

const STATUS_FILTERS = [
  { value: '', label: 'All claims' },
  { value: 'awaiting_assessment', label: 'Awaiting assessment' },
  { value: 'assessed', label: 'Assessed' },
  { value: 'referred', label: 'Referred' },
  { value: 'approved', label: 'Approved' },
  { value: 'overridden', label: 'Overridden' },
  { value: 'rejected', label: 'Rejected' },
];

export default function Queue({ navigate }) {
  const [claims, setClaims] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [status, setStatus] = useState('');
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      setLoading(true);
      try {
        const [claimsRes, metricsRes] = await Promise.all([api.claims(), api.metrics()]);
        if (!alive) return;
        setClaims(claimsRes.claims);
        setMetrics(metricsRes);
      } catch (err) {
        if (alive) setError(err.message);
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => { alive = false; };
  }, []);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return claims.filter((claim) => {
      if (status && claim.status !== status) return false;
      if (!q) return true;
      return [claim.reference, claim.policyholder, claim.policyNumber, claim.vehicle?.registration, claim.vehicle?.make, claim.vehicle?.model, claim.location]
        .filter(Boolean)
        .some((v) => String(v).toLowerCase().includes(q));
    });
  }, [claims, status, query]);

  const totals = useMemo(() => {
    const assessed = claims.filter((c) => c.summary);
    const exposure = assessed.reduce((sum, c) => sum + (c.summary.total || 0), 0);
    return {
      open: claims.filter((c) => ['awaiting_assessment', 'assessed', 'referred'].includes(c.status)).length,
      awaiting: claims.filter((c) => c.status === 'awaiting_assessment').length,
      exposure,
      highRisk: assessed.filter((c) => ['high', 'critical'].includes(c.summary.fraudBand)).length,
      avg: assessed.length ? exposure / assessed.length : 0,
    };
  }, [claims]);

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Claims queue</h1>
          <p>
            Every claim that has been photographed by the claimant or a network repairer. The model assesses
            damage, prices the repair and screens for fraud; you approve, override or refer.
          </p>
        </div>
        <div className="btn-row">
          <button className="btn" type="button" onClick={() => navigate('/insights')}>Portfolio insights</button>
          <button className="btn primary" type="button" onClick={() => navigate('/claims/new')}>＋ New claim</button>
        </div>
      </header>

      <div className="grid cols-4" style={{ marginBottom: 18 }}>
        <Stat label="Open claims" value={totals.open} sub={`${totals.awaiting} awaiting assessment`} />
        <Stat label="Estimated exposure" value={currency(totals.exposure)} sub="Sum of model estimates" />
        <Stat label="Average estimate" value={currency(totals.avg)} sub="Assessed claims only" />
        <Stat
          label="High fraud risk"
          value={totals.highRisk}
          sub="Band high or critical"
          tone={totals.highRisk ? 'bad' : undefined}
        />
      </div>

      <Card
        title="Claim queue"
        hint={metrics ? `${metrics.claims ?? claims.length} claims · ${metrics.store || 'json'} store` : undefined}
        bodyClass=""
        actions={
          <div className="row" style={{ gap: 8 }}>
            <select
              aria-label="Filter by status"
              value={status}
              onChange={(e) => setStatus(e.target.value)}
              style={{ background: '#0e1620', border: '1px solid var(--line)', borderRadius: 8, padding: '6px 10px', fontSize: 12.5 }}
            >
              {STATUS_FILTERS.map((f) => <option key={f.value} value={f.value}>{f.label}</option>)}
            </select>
            <input
              aria-label="Search claims"
              placeholder="Search reference, insured, registration…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ background: '#0e1620', border: '1px solid var(--line)', borderRadius: 8, padding: '6px 10px', fontSize: 12.5, width: 240 }}
            />
          </div>
        }
      >
        {error && <div style={{ padding: 16 }}><Alert tone="error">{error}</Alert></div>}
        {loading ? (
          <div style={{ padding: 22 }}><Spinner label="Loading claims…" /></div>
        ) : rows.length === 0 ? (
          <div style={{ padding: 26, color: 'var(--muted)', fontSize: 13.5 }}>
            No claims match this filter. Create one to run the model end to end.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="data">
              <thead>
                <tr>
                  <th>Reference</th>
                  <th>Policyholder</th>
                  <th>Vehicle</th>
                  <th>Incident</th>
                  <th>Status</th>
                  <th>Damage</th>
                  <th className="num">Estimate</th>
                  <th>Fraud</th>
                  <th>Route</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((claim) => {
                  const s = claim.summary;
                  return (
                    <tr key={claim.id} className="clickable" onClick={() => navigate(`/claims/${claim.id}`)}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{claim.reference}</div>
                        <div className="faint small">{timeAgo(claim.createdAt)}</div>
                      </td>
                      <td>
                        <div>{claim.policyholder}</div>
                        <div className="faint small mono">{claim.policyNumber}</div>
                      </td>
                      <td>
                        <div>{claim.vehicle?.make} {claim.vehicle?.model}</div>
                        <div className="faint small mono">{claim.vehicle?.registration || '—'}</div>
                      </td>
                      <td>
                        <div className="small">{new Date(claim.incidentAt).toLocaleDateString('en-GB')}</div>
                        <div className="faint small">{claim.location || '—'}</div>
                      </td>
                      <td><Badge tone={STATUS_TONE[claim.status] || 'neutral'}>{titleCase(claim.status)}</Badge></td>
                      <td>
                        {s ? (
                          <div className="row" style={{ gap: 6 }}>
                            <Badge tone={SEVERITY_TONE[s.overallSeverity] || 'neutral'}>{titleCase(s.overallSeverity)}</Badge>
                            <span className="faint small">{s.regionCount} region{s.regionCount === 1 ? '' : 's'}</span>
                          </div>
                        ) : <span className="faint small">Not assessed</span>}
                      </td>
                      <td className="num">{s ? currency(s.total, s.currency) : '—'}</td>
                      <td>
                        {s ? (
                          <Badge tone={BAND_TONE[s.fraudBand] || 'neutral'}>
                            {(s.fraudScore * 100).toFixed(0)}% {s.fraudBand}
                          </Badge>
                        ) : <span className="faint small">—</span>}
                      </td>
                      <td className="small muted">{s?.routeLabel || '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
