import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../lib/api.js';
import { demoPhoto, fileToPixels, toBase64 } from '../lib/image.js';
import { currency, money, pct, titleCase, dateTime, SEVERITY_TONE, BAND_TONE, STATUS_TONE } from '../lib/format.js';
import PhotoOverlay, { SEVERITY_COLOUR } from '../components/PhotoOverlay.jsx';
import { Alert, Badge, Card, ContributionBars, RiskMeter, Spinner, Stat } from '../components/ui.jsx';

const TABS = [
  { id: 'evidence', label: 'Damage evidence' },
  { id: 'cost', label: 'Repair estimate' },
  { id: 'fraud', label: 'Fraud screening' },
  { id: 'decision', label: 'Decision' },
  { id: 'audit', label: 'Audit trail' },
];

const ACTIONS = [
  { value: 'approve', label: 'Approve machine recommendation' },
  { value: 'override', label: 'Override with my own figure' },
  { value: 'refer', label: 'Refer for investigation' },
  { value: 'reject', label: 'Reject claim' },
];

export default function ClaimDetail({ id, navigate, user }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState('evidence');
  const [showHeat, setShowHeat] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [highlight, setHighlight] = useState(true);
  const [activeId, setActiveId] = useState(null);
  const [assessing, setAssessing] = useState(false);
  const [notice, setNotice] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.claim(id);
      setData(res);
      setError(null);
      setActiveId(res.latest?.damage?.regions?.[0]?.id ?? null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => { load(); }, [load]);

  const latest = data?.latest || null;
  const claim = data?.claim;
  const regions = latest?.damage?.regions || [];
  const activeRegion = useMemo(() => regions.find((r) => r.id === activeId) || regions[0], [regions, activeId]);

  const runAssessment = async (photo) => {
    setAssessing(true);
    setNotice(null);
    setError(null);
    try {
      await api.assess(
        id,
        { width: photo.image.width, height: photo.image.height, data: toBase64(photo.image.data) },
        claim?.view || 'front',
        photo.preview
      );
      await load();
      setNotice({ tone: 'ok', text: 'Assessment complete — damage graded, repair priced and fraud screened.' });
    } catch (err) {
      if (err.code === 'not_vehicle_photo') {
        setNotice({
          tone: 'error',
          text: `Photo rejected — this does not show a vehicle part. ${(err.details?.reasons || []).join(' ') || err.message}`,
        });
      } else {
        setError(err.message);
      }
    } finally {
      setAssessing(false);
    }
  };

  const runDemo = async () => {
    const photo = demoPhoto(claim?.view || 'front', Math.floor(Math.random() * 9000) + 3);
    await runAssessment(photo);
  };

  const runUpload = async (file) => {
    try {
      const photo = await fileToPixels(file);
      await runAssessment(photo);
    } catch (err) {
      setError(err.message);
    }
  };

  if (loading) {
    return <div style={{ padding: 30 }}><Spinner label="Loading claim…" /></div>;
  }
  if (error && !data) {
    return (
      <div className="stack">
        <Alert tone="error">{error}</Alert>
        <button className="btn" type="button" onClick={() => navigate('/')}>← Back to queue</button>
      </div>
    );
  }

  return (
    <>
      <header className="page-head">
        <div>
          <div className="row" style={{ gap: 10, marginBottom: 6 }}>
            <button className="btn sm ghost" type="button" onClick={() => navigate('/')}>← Queue</button>
            <span className="mono faint">{claim.reference}</span>
            <Badge tone={STATUS_TONE[claim.status] || 'neutral'}>{titleCase(claim.status)}</Badge>
            {claim.duplicatePhotoOf && <Badge tone="bad">Duplicate photo of {claim.duplicatePhotoOf}</Badge>}
          </div>
          <h1>{claim.policyholder}</h1>
          <p>
            {claim.vehicle?.make} {claim.vehicle?.model} ({claim.vehicle?.year}) · {claim.vehicle?.registration || 'no reg'} ·
            incident {dateTime(claim.incidentAt)} · {claim.location || 'location not given'} · reported via{' '}
            {titleCase(claim.channel)}
          </p>
        </div>
        <div className="btn-row">
          <label className="btn" style={{ cursor: 'pointer' }}>
            {assessing ? 'Assessing…' : latest ? 'Re-assess with photo' : 'Assess with photo'}
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              style={{ display: 'none' }}
              disabled={assessing}
              onChange={(e) => e.target.files?.[0] && runUpload(e.target.files[0])}
            />
          </label>
          <button className="btn primary" type="button" onClick={runDemo} disabled={assessing}>
            {assessing ? <span className="spinner" /> : 'Run demo assessment'}
          </button>
        </div>
      </header>

      {error && <div style={{ marginBottom: 14 }}><Alert tone="error">{error}</Alert></div>}
      {notice && <div style={{ marginBottom: 14 }}><Alert tone={notice.tone}>{notice.text}</Alert></div>}

      {!latest ? (
        <Card title="No machine assessment yet">
          <div className="overlay-empty" style={{ border: 'none' }}>
            <div>
              <div style={{ color: 'var(--text)', fontWeight: 600, marginBottom: 6 }}>Run the pipeline on this claim</div>
              <div style={{ maxWidth: '58ch', margin: '0 auto 14px' }}>
                Damage localisation and severity grading run over the claim photo, the graded regions are priced
                against the parts and labour catalogue, the claim metadata is scored by the fraud model, and a
                routing recommendation is produced for you to sign off.
              </div>
              <div className="btn-row" style={{ justifyContent: 'center' }}>
                <button className="btn primary" type="button" onClick={runDemo} disabled={assessing}>
                  {assessing ? 'Assessing…' : 'Use a demo photo'}
                </button>
                <label className="btn" style={{ cursor: 'pointer' }}>
                  Upload the claim photo
                  <input
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    style={{ display: 'none' }}
                    onChange={(e) => e.target.files?.[0] && runUpload(e.target.files[0])}
                  />
                </label>
              </div>
            </div>
          </div>
        </Card>
      ) : (
        <>
          <div className="grid cols-4" style={{ marginBottom: 18 }}>
            <Stat
              label="Repair estimate"
              value={currency(latest.cost.totals.total, latest.cost.currency)}
              sub={`Range ${currency(latest.cost.confidence.low)}–${currency(latest.cost.confidence.high)}`}
            />
            <Stat
              label="Overall damage"
              value={titleCase(latest.damage.overallSeverity)}
              sub={`${regions.length} region${regions.length === 1 ? '' : 's'} · index ${latest.damage.severityIndex.toFixed(2)}`}
              tone={latest.damage.overallSeverity === 'severe' ? 'bad' : latest.damage.overallSeverity === 'moderate' ? 'warn' : 'ok'}
            />
            <Stat
              label="Fraud risk"
              value={`${latest.fraud.percent.toFixed(0)}%`}
              sub={`${titleCase(latest.fraud.band)} band · ${latest.fraud.redFlags.length} red flag(s)`}
              tone={['high', 'critical'].includes(latest.fraud.band) ? 'bad' : latest.fraud.band === 'medium' ? 'warn' : 'ok'}
            />
            <Stat
              label="Routing"
              value={latest.decision.routeLabel}
              sub={`Needs ${latest.decision.authorityRequired.replace(/_/g, ' ')} · ${pct(latest.decision.confidence)} model confidence`}
            />
          </div>

          <div className="grid split" style={{ marginBottom: 18 }}>
            <Card
              title="Claim photo"
              hint={latest.photoHash ? `digest ${latest.photoHash.slice(0, 12)}…` : undefined}
              actions={
                <div className="toggle-row">
                  <button
                    type="button"
                    className={`chip ${highlight ? 'on' : ''}`}
                    onClick={() => setHighlight((v) => !v)}
                  >
                    Highlight damage
                  </button>
                  <button type="button" className={`chip ${showBoxes ? 'on' : ''}`} onClick={() => setShowBoxes((v) => !v)}>
                    Boxes
                  </button>
                  <button type="button" className={`chip ${showHeat ? 'on' : ''}`} onClick={() => setShowHeat((v) => !v)}>
                    Grad-CAM heat
                  </button>
                </div>
              }
            >
              {latest.photoPreview ? (
                <>
                  <PhotoOverlay
                    src={latest.photoPreview}
                    regions={regions}
                    heatmap={latest.damage.heatmap}
                    showHeat={showHeat}
                    showBoxes={showBoxes}
                    highlight={highlight}
                    activeId={activeId}
                    onSelect={setActiveId}
                  />
                  <div className="legend">
                    <span><i style={{ background: SEVERITY_COLOUR.minor }} />minor</span>
                    <span><i style={{ background: SEVERITY_COLOUR.moderate }} />moderate</span>
                    <span><i style={{ background: SEVERITY_COLOUR.severe }} />severe</span>
                    <span className="faint">
                      Heat overlay = model attention ({latest.damage.heatmap.cols}×{latest.damage.heatmap.rows} grid)
                    </span>
                  </div>
                </>
              ) : (
                <div className="overlay-empty">
                  The photo was not retained with this assessment. Re-assess with a photo to see overlays.
                </div>
              )}
            </Card>

            <div className="stack">
              <Card title="Machine recommendation">
                <div className="stack">
                  <div className="row between">
                    <Badge tone={['siu_referral'].includes(latest.decision.route) ? 'bad' : latest.decision.route === 'adjuster_review' ? 'warn' : 'ok'}>
                      {latest.decision.routeLabel}
                    </Badge>
                    <span className="small faint">authority: {latest.decision.authorityRequired.replace(/_/g, ' ')}</span>
                  </div>
                  <div className="row between">
                    <span className="muted small">Recommended settlement</span>
                    <strong style={{ fontSize: 20 }}>{currency(latest.decision.recommendedAmount, latest.cost.currency)}</strong>
                  </div>
                  {claim.claimedAmount ? (
                    <div className="row between small">
                      <span className="muted">Claimant asked</span>
                      <span>{currency(claim.claimedAmount)} ({latest.decision.difference >= 0 ? '−' : '+'}{currency(Math.abs(latest.decision.difference))} vs model)</span>
                    </div>
                  ) : null}
                  <ul className="reasons">
                    {latest.decision.reasons.slice(0, 5).map((r, i) => (
                      <li key={i}>
                        <strong style={{ color: 'var(--text)' }}>{r.label}.</strong> {r.detail}
                      </li>
                    ))}
                  </ul>
                  <button className="btn sm primary" type="button" onClick={() => setTab('decision')}>
                    Record decision →
                  </button>
                </div>
              </Card>

              <Card title="Evidence summary" hint={`${latest.latencyMs} ms · ${latest.modelVersion}`}>
                <dl className="kv">
                  <dt>Photo quality</dt>
                  <dd>{pct(latest.damage.quality.score)} — {latest.damage.quality.notes}</dd>
                  <dt>Regions</dt>
                  <dd>{regions.map((r) => r.partLabel).join(', ') || 'none detected'}</dd>
                  <dt>Cost spread</dt>
                  <dd>±{pct(latest.cost.confidence.spreadPct)}</dd>
                  <dt>Total loss risk</dt>
                  <dd>{titleCase(latest.cost.writeOffRisk.band)} — {latest.cost.writeOffRisk.note}</dd>
                  <dt>Duplicate photo</dt>
                  <dd>{latest.duplicatePhotoOf ? `matches ${latest.duplicatePhotoOf}` : 'no match in claims history'}</dd>
                </dl>
              </Card>
            </div>
          </div>

          <div className="tabs">
            {TABS.map((t) => (
              <button key={t.id} type="button" className={`tab ${tab === t.id ? 'active' : ''}`} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </div>

          {tab === 'evidence' && <EvidenceTab latest={latest} regions={regions} activeRegion={activeRegion} setActiveId={setActiveId} />}
          {tab === 'cost' && <CostTab latest={latest} />}
          {tab === 'fraud' && <FraudTab latest={latest} />}
          {tab === 'decision' && (
            <DecisionTab
              claim={claim}
              latest={latest}
              decisions={data.decisions}
              authority={data.authority}
              user={user}
              onRecorded={async () => { await load(); setNotice({ tone: 'ok', text: 'Decision recorded and audit-chained.' }); }}
            />
          )}
          {tab === 'audit' && <AuditTab events={data.audit} />}
        </>
      )}
    </>
  );
}

/* ------------------------------------------------------------------ evidence */

function EvidenceTab({ latest, regions, activeRegion, setActiveId }) {
  return (
    <div className="grid cols-2">
      <Card title="Detected damage regions" hint="Click a row to highlight it on the photo" bodyClass="">
        <table className="data">
          <thead>
            <tr>
              <th>Panel</th>
              <th>Severity</th>
              <th className="num">Confidence</th>
              <th className="num">Area</th>
              <th className="num">Score</th>
            </tr>
          </thead>
          <tbody>
            {regions.map((r) => (
              <tr key={r.id} className="clickable" onClick={() => setActiveId(r.id)}>
                <td>{r.partLabel}</td>
                <td><Badge tone={SEVERITY_TONE[r.severity]}>{r.severity}</Badge></td>
                <td className="num">{pct(r.confidence)}</td>
                <td className="num">{pct(r.areaFraction, 1)}</td>
                <td className="num">{r.score.toFixed(2)}</td>
              </tr>
            ))}
            {regions.length === 0 && (
              <tr><td colSpan={5} className="faint">No damage regions passed the confidence threshold.</td></tr>
            )}
          </tbody>
        </table>
      </Card>

      <Card title="Why this region was graded that way">
        {activeRegion ? (
          <div className="stack">
            <div className="row between">
              <strong style={{ fontSize: 15 }}>{activeRegion.partLabel}</strong>
              <Badge tone={SEVERITY_TONE[activeRegion.severity]}>{activeRegion.severity}</Badge>
            </div>
            <dl className="kv">
              <dt>Severity score</dt>
              <dd>{activeRegion.severityScore.toFixed(3)} (thresholds {latest.damage.thresholds?.moderate ?? '—'} / {latest.damage.thresholds?.severe ?? '—'})</dd>
              <dt>Anomaly score</dt>
              <dd>{activeRegion.score.toFixed(3)} — texture + edge energy vs. image baseline</dd>
              <dt>Confidence</dt>
              <dd>{pct(activeRegion.confidence)}</dd>
              <dt>Extent</dt>
              <dd>{pct(activeRegion.areaFraction, 1)} of the frame</dd>
              <dt>Bounding box</dt>
              <dd className="mono">
                x {activeRegion.bbox.x.toFixed(3)} y {activeRegion.bbox.y.toFixed(3)} w {activeRegion.bbox.w.toFixed(3)} h {activeRegion.bbox.h.toFixed(3)}
              </dd>
              <dt>Mask cells</dt>
              <dd>{activeRegion.mask.cells.length} of {activeRegion.mask.cols * activeRegion.mask.rows}</dd>
            </dl>
            <Alert tone="info">
              Severity is a graded score, not a lookup: texture variance, edge density, colour deviation from the
              panel baseline and the region’s area are combined, then thresholded into minor / moderate / severe.
              The heat overlay shows the same evidence density the detector used.
            </Alert>
          </div>
        ) : (
          <div className="faint small">No region selected.</div>
        )}
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ cost */

function CostTab({ latest }) {
  const { cost } = latest;
  return (
    <div className="grid cols-2">
      <Card title="Itemised repair estimate" hint={`${cost.items.length} priced operations`} bodyClass="">
        <table className="data">
          <thead>
            <tr>
              <th>Panel</th>
              <th>Operation</th>
              <th className="num">Part</th>
              <th className="num">Labour h</th>
              <th className="num">Paint h</th>
              <th className="num">Line</th>
            </tr>
          </thead>
          <tbody>
            {cost.items.map((item, i) => (
              <tr key={i}>
                <td>
                  <div>{item.partLabel}</div>
                  <div className="faint small">{item.severity}</div>
                </td>
                <td className="small">{item.operation}</td>
                <td className="num">{currency(item.partPrice)}</td>
                <td className="num">{item.labourHours.toFixed(1)}</td>
                <td className="num">{item.paintHours.toFixed(1)}</td>
                <td className="num">{money(item.subtotal)}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr><td colSpan={5}>Parts</td><td className="num">{money(cost.totals.parts)}</td></tr>
            <tr><td colSpan={5}>Labour</td><td className="num">{money(cost.totals.labour)}</td></tr>
            <tr><td colSpan={5}>Paint &amp; materials</td><td className="num">{money(cost.totals.materials)}</td></tr>
            <tr><td colSpan={5}>Diagnostics &amp; sundries</td><td className="num">{money(cost.totals.diagnostics + cost.totals.sundries)}</td></tr>
            <tr><td colSpan={5}>Betterment deduction</td><td className="num">−{money(cost.totals.betterment)}</td></tr>
            <tr><td colSpan={5}>Net</td><td className="num">{money(cost.totals.net)}</td></tr>
            <tr><td colSpan={5}>{cost.totals.taxLabel}</td><td className="num">{money(cost.totals.tax)}</td></tr>
            <tr><td colSpan={5}><strong>Total</strong></td><td className="num"><strong>{money(cost.totals.total)}</strong></td></tr>
          </tfoot>
        </table>
      </Card>

      <div className="stack">
        <Card title="Estimate confidence">
          <div className="stack">
            <div className="row between">
              <span className="muted small">Point estimate</span>
              <strong>{currency(cost.totals.total)}</strong>
            </div>
            <div className="row between">
              <span className="muted small">Priced range</span>
              <span>{currency(cost.confidence.low)} – {currency(cost.confidence.high)}</span>
            </div>
            <div className="row between">
              <span className="muted small">Spread</span>
              <span>±{pct(cost.confidence.spreadPct)}</span>
            </div>
            <div className="row between">
              <span className="muted small">Lowest line confidence</span>
              <span>{pct(cost.confidence.minItemConfidence)}</span>
            </div>
            <Alert tone={cost.confidence.minItemConfidence < 0.55 ? 'warn' : 'info'}>{cost.confidence.note}</Alert>
          </div>
        </Card>

        <Card title="Settlement & write-off">
          <dl className="kv">
            <dt>Suggested settlement</dt>
            <dd>{currency(cost.settlement)}</dd>
            <dt>Basis</dt>
            <dd>
              {currency(cost.totals.total)} repair estimate less {currency(cost.excess)} policy excess.
            </dd>
            <dt>Write-off risk</dt>
            <dd>
              {cost.writeOffRisk
                ? 'Elevated — repair cost exceeds the policy repair-to-value limit.'
                : 'Low — repair cost stays within the vehicle value.'}
            </dd>
            <dt>Repair / value</dt>
            <dd>{cost.repairToValueRatio == null ? '—' : pct(cost.repairToValueRatio, 1)}</dd>
            {cost.claimedAmount ? (
              <>
                <dt>Claimant asked</dt>
                <dd>{currency(cost.claimedAmount)}</dd>
              </>
            ) : null}
            {cost.rates?.labourRate ? (
              <>
                <dt>Labour rate</dt>
                <dd>
                  {money(cost.rates.labourRate)}/h · paint {money(cost.rates.paintRate)}/h
                  {cost.rates.taxRate ? ` · tax ${pct(cost.rates.taxRate)}` : ''}
                </dd>
              </>
            ) : null}
          </dl>
        </Card>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ fraud */

function FraudTab({ latest }) {
  const { fraud } = latest;
  const contributions = fraud.contributions.map((c) => ({
    ...c,
    display: `${c.value}${c.unit === 'ratio' ? '×' : c.unit === 'gbp' ? '' : c.unit === 'hours' ? 'h' : c.unit === 'days' ? 'd' : ''}`,
  }));
  return (
    <div className="grid cols-2">
      <Card title="Fraud risk" hint={`${fraud.kind} · ${fraud.modelVersion}`}>
        <div className="stack">
          <div className="row between">
            <div>
              <div className="faint small">Probability of fraud indicator</div>
              <div style={{ fontSize: 30, fontWeight: 700, letterSpacing: '-1px' }}>{fraud.percent.toFixed(1)}%</div>
            </div>
            <Badge tone={BAND_TONE[fraud.band]}>{titleCase(fraud.band)} band</Badge>
          </div>
          <RiskMeter score={fraud.score} />
          <p className="small muted" style={{ margin: 0 }}>{fraud.explanation}</p>
          <dl className="kv">
            <dt>Base value</dt>
            <dd>{fraud.baseValue.probability.toFixed(3)} probability ({fraud.baseValue.logOdds.toFixed(3)} log-odds)</dd>
            <dt>Model log-odds</dt>
            <dd>{fraud.logOdds.toFixed(3)}</dd>
          </dl>
        </div>
      </Card>

      <Card title="Why the score is what it is" hint="SHAP-style additive contributions">
        <div className="stack">
          <ContributionBars items={contributions} />
          <div className="small faint">
            Bars to the right increase fraud risk, to the left reduce it. Each value is the feature’s exact
            Shapley contribution in log-odds: the base value plus every bar equals the model output.
          </div>
        </div>
      </Card>

      <Card title="Red flags" hint={`${fraud.redFlags.length} triggered`}>
        {fraud.redFlags.length ? (
          <div className="stack">
            {fraud.redFlags.map((flag) => (
              <div key={flag.code} className="row" style={{ alignItems: 'flex-start', gap: 10 }}>
                <Badge tone={flag.severity === 'high' ? 'bad' : flag.severity === 'medium' ? 'warn' : 'neutral'}>
                  {flag.severity}
                </Badge>
                <div>
                  <div style={{ fontSize: 13.5 }}>{flag.label}</div>
                  <div className="faint small">{flag.detail}</div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="faint small">No deterministic red flags triggered.</div>
        )}
      </Card>

      <Card title="Model inputs" bodyClass="">
        <table className="data">
          <thead>
            <tr><th>Feature</th><th className="num">Value</th><th className="num">Baseline</th><th className="num">z</th><th className="num">Contribution</th></tr>
          </thead>
          <tbody>
            {contributions.map((c) => (
              <tr key={c.key}>
                <td>{c.label}</td>
                <td className="num">{c.value}</td>
                <td className="num">{c.mean}</td>
                <td className="num">{c.z.toFixed(2)}</td>
                <td className="num" style={{ color: c.contribution >= 0 ? 'var(--bad)' : 'var(--ok)' }}>
                  {c.contribution > 0 ? '+' : ''}{c.contribution.toFixed(3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ decision */

function DecisionTab({ claim, latest, decisions, authority, user, onRecorded }) {
  const recommended = latest.decision.recommendedAmount ?? latest.cost.totals.total;
  const [action, setAction] = useState('approve');
  const [amount, setAmount] = useState(String(Math.round(recommended)));
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const needsEscalation = !(authority.allowedRoles || []).includes(user.role);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.decide(claim.id, {
        action,
        amount: action === 'approve' || action === 'override' ? Number(amount) : undefined,
        reason: reason || undefined,
        assessmentId: latest.id,
      });
      setReason('');
      await onRecorded();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid cols-2">
      <Card title="Record your decision" hint={`routed to ${latest.decision.routeLabel}`}>
        <form className="stack" onSubmit={submit}>
          {error && <Alert tone="error">{error}</Alert>}
          {needsEscalation && (
            <Alert tone="warn">
              This claim is routed to {latest.decision.routeLabel}, which normally needs{' '}
              {latest.decision.authorityRequired.replace(/_/g, ' ')} authority. You can still approve, override,
              refer or reject it — the decision is flagged as an authority override in the audit trail, and a
              written reason is required.
            </Alert>
          )}
          <div className="field">
            <label htmlFor="action">Decision</label>
            <select id="action" value={action} onChange={(e) => setAction(e.target.value)}>
              {ACTIONS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
            </select>
          </div>
          {(action === 'approve' || action === 'override') && (
            <div className="field">
              <label htmlFor="amount">Settlement amount (£)</label>
              <input id="amount" type="number" min="0" step="1" value={amount} onChange={(e) => setAmount(e.target.value)} />
              <span className="help">
                Model recommended {currency(recommended)}. Any difference is recorded as an override delta.
              </span>
            </div>
          )}
          <div className="field">
            <label htmlFor="reason">Reason {(action !== 'approve' || needsEscalation) && <span className="faint">(required)</span>}</label>
            <textarea
              id="reason"
              rows={3}
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="e.g. Photo shows additional scuffing on the rear quarter; added 1.5 paint hours."
            />
          </div>
          <button className="btn primary" type="submit" disabled={busy}>
            {busy ? 'Recording…' : 'Record decision'}
          </button>
          <span className="help">
            The decision is written to the immutable audit chain with your identity, the model version and the
            assessment it was based on.
          </span>
        </form>
      </Card>

      <Card title="Decision history" hint={`${decisions.length} recorded`} bodyClass="">
        {decisions.length ? (
          <table className="data">
            <thead>
              <tr><th>Action</th><th className="num">Amount</th><th className="num">Δ</th><th>By</th><th>When</th></tr>
            </thead>
            <tbody>
              {decisions.map((d) => (
                <tr key={d.id}>
                  <td>
                    <Badge tone={d.action === 'approve' ? 'ok' : d.action === 'reject' ? 'bad' : 'warn'}>{titleCase(d.action)}</Badge>
                    <div className="faint small" style={{ marginTop: 4, maxWidth: '34ch' }}>{d.reason}</div>
                  </td>
                  <td className="num">{d.amount === null ? '—' : currency(d.amount)}</td>
                  <td className="num" style={{ color: d.delta > 0 ? 'var(--bad)' : d.delta < 0 ? 'var(--ok)' : undefined }}>
                    {d.delta ? `${d.delta > 0 ? '+' : ''}${currency(d.delta)}` : '—'}
                  </td>
                  <td className="small">{d.actorName}<div className="faint small">{d.actorRole}</div></td>
                  <td className="small faint">{dateTime(d.createdAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="card-body faint small">No human decision recorded yet — the claim is still with the model.</div>
        )}
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ audit */

function AuditTab({ events }) {
  return (
    <Card title="Claim audit trail" hint="append-only · hash chained" bodyClass="">
      <div className="card-body audit-chain">
        {events.map((e) => (
          <div className="audit-item" key={e.id}>
            <span className="seq">#{e.seq}</span>
            <div>
              <div><strong>{e.action}</strong> <span className="faint">by {e.actorName}</span></div>
              <div className="faint small">{dateTime(e.createdAt)}</div>
            </div>
            <span className="hash" title={e.hash}>{String(e.hash).slice(0, 16)}…</span>
          </div>
        ))}
        {events.length === 0 && <div className="faint small">No events.</div>}
      </div>
    </Card>
  );
}
