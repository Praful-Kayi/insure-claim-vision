import React, { useState } from 'react';
import { api } from '../lib/api.js';
import { Alert } from '../components/ui.jsx';

const DEMO_ACCOUNTS = [
  { email: 'adjuster@insureclaim.io', pin: '4242', label: 'Adjuster — up to ₹7,50,000' },
  { email: 'senior@insureclaim.io', pin: '5151', label: 'Senior adjuster — up to ₹30,00,000' },
  { email: 'siu@insureclaim.io', pin: '7373', label: 'Special investigations — unlimited' },
];

export default function Login({ onDone }) {
  const [email, setEmail] = useState('adjuster@insureclaim.io');
  const [pin, setPin] = useState('4242');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const submit = async (e) => {
    e?.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await api.login(email.trim(), pin);
      onDone(res.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login-wrap">
      <section className="login-hero">
        <div className="row" style={{ gap: 12 }}>
          <span className="brand-mark" style={{ width: 44, height: 44, fontSize: 18 }}>IC</span>
          <div>
            <strong style={{ fontSize: 16 }}>InsureClaim Vision</strong>
            <div className="muted small">Motor claims damage assessment & fraud screening</div>
          </div>
        </div>

        <h1>Photograph in.<br />Priced, graded and screened claim out.</h1>
        <p>
          The platform localises vehicle damage, grades each region, prices the repair against a parts and
          labour catalogue, screens the claim for fraud and hands the adjuster an explainable recommendation
          to approve, override or refer.
        </p>

        <div className="feature-list">
          <div className="feature">
            <span className="ico">◉</span>
            <div>
              <strong>Damage detection &amp; severity grading</strong>
              <span>Panel-level regions with minor / moderate / severe grades and per-region confidence.</span>
            </div>
          </div>
          <div className="feature">
            <span className="ico">₹</span>
            <div>
              <strong>Itemised repair estimate</strong>
              <span>Parts, labour hours, refinish, materials, betterment and tax — every line challengeable.</span>
            </div>
          </div>
          <div className="feature">
            <span className="ico">⚑</span>
            <div>
              <strong>Fraud screening with explanations</strong>
              <span>Log-odds contributions per feature, plus deterministic red flags and duplicate-photo detection.</span>
            </div>
          </div>
          <div className="feature">
            <span className="ico">⛓</span>
            <div>
              <strong>Human-in-the-loop with an audit chain</strong>
              <span>Approve or override with a reason; every event is hash-chained and verifiable.</span>
            </div>
          </div>
        </div>
      </section>

      <section className="login-panel">
        <div className="card login-card">
          <div className="card-head">
            <h2>Adjuster sign in</h2>
            <span className="hint">Internal access only</span>
          </div>
          <form className="card-body stack" onSubmit={submit}>
            {error && <Alert tone="error">{error}</Alert>}
            <div className="field">
              <label htmlFor="email">Work email</label>
              <input
                id="email"
                type="email"
                autoComplete="username"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="pin">PIN</label>
              <input
                id="pin"
                type="password"
                inputMode="numeric"
                autoComplete="current-password"
                value={pin}
                onChange={(e) => setPin(e.target.value)}
                required
              />
              <span className="help">Six-digit PINs are rotated by claims operations.</span>
            </div>
            <button className="btn primary" type="submit" disabled={busy}>
              {busy ? 'Signing in…' : 'Sign in'}
            </button>

            <div style={{ borderTop: '1px solid var(--line)', paddingTop: 14 }}>
              <div className="small faint" style={{ marginBottom: 8 }}>Demo accounts (pre-provisioned)</div>
              <div className="stack" style={{ gap: 6 }}>
                {DEMO_ACCOUNTS.map((acct) => (
                  <button
                    key={acct.email}
                    type="button"
                    className="btn sm ghost"
                    style={{ justifyContent: 'space-between' }}
                    onClick={() => { setEmail(acct.email); setPin(acct.pin); }}
                  >
                    <span className="mono">{acct.email}</span>
                    <span className="faint" style={{ fontSize: 11 }}>{acct.label}</span>
                  </button>
                ))}
              </div>
            </div>
          </form>
        </div>
      </section>
    </div>
  );
}
