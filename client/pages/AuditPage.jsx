import React, { useEffect, useState } from 'react';
import { api } from '../lib/api.js';
import { dateTime, titleCase } from '../lib/format.js';
import { Alert, Badge, Card, Spinner } from '../components/ui.jsx';

export default function AuditPage() {
  const [events, setEvents] = useState(null);
  const [chain, setChain] = useState(null);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState('');

  useEffect(() => {
    (async () => {
      try {
        const [a, c] = await Promise.all([api.audit({ limit: 200 }), api.verifyAudit()]);
        setEvents(a.events);
        setChain(c);
      } catch (err) {
        setError(err.message);
      }
    })();
  }, []);

  if (error) return <Alert tone="error">{error}</Alert>;
  if (!events) return <Spinner label="Loading audit trail…" />;

  const visible = filter ? events.filter((e) => e.action.includes(filter) || e.claimId?.includes(filter)) : events;

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Audit trail</h1>
          <p>
            Every model run and human decision is appended with an actor, a timestamp and a hash of the previous
            event. Nothing is ever updated or deleted, so the record is tamper-evident.
          </p>
        </div>
        <Badge tone={chain?.ok ? 'ok' : 'bad'}>{chain?.ok ? 'Chain verified' : 'Chain broken'}</Badge>
      </header>

      <Card
        title={`${visible.length} events`}
        hint="newest first"
        actions={
          <input
            className="input sm"
            placeholder="Filter by action or claim…"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            style={{ width: 220 }}
          />
        }
        bodyClass=""
      >
        <table className="data">
          <thead>
            <tr>
              <th className="num">Seq</th>
              <th>Action</th>
              <th>Actor</th>
              <th>Claim</th>
              <th>When</th>
              <th>Hash</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((e) => (
              <tr key={e.id}>
                <td className="num faint">{e.seq}</td>
                <td>{e.action}</td>
                <td className="small">{e.actorName}<div className="faint small">{titleCase(e.actorRole || '')}</div></td>
                <td className="mono small">{e.claimId || '—'}</td>
                <td className="small faint">{dateTime(e.createdAt)}</td>
                <td className="mono small faint" title={e.hash}>{String(e.hash || '').slice(0, 14)}…</td>
              </tr>
            ))}
            {visible.length === 0 && <tr><td colSpan={6} className="faint">No matching events.</td></tr>}
          </tbody>
        </table>
      </Card>
    </>
  );
}
