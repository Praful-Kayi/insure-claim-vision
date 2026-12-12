import React, { useEffect, useState } from 'react';
import { api } from '../lib/api.js';
import { Alert, Card } from '../components/ui.jsx';

const blank = { name: '', title: '', team: '', phone: '' };

/**
 * Adjuster profile.
 *
 * Name, job title, team and contact number are editable and persisted through
 * `PATCH /api/me`. Email and role are provisioned by claims operations (they drive
 * route authority, so they are not self-service). The PIN can be rotated here; the
 * server verifies the current PIN before replacing the scrypt hash.
 */
export default function Profile({ user, onUserChange }) {
  const [form, setForm] = useState(blank);
  const [meta, setMeta] = useState({ authority: [], authorityLevels: [], stats: null, recentActivity: [] });
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState(null);

  const [pin, setPin] = useState({ currentPin: '', newPin: '', confirmPin: '' });
  const [pinBusy, setPinBusy] = useState(false);
  const [pinMessage, setPinMessage] = useState(null);
  const [pinError, setPinError] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        const me = await api.me();
        setForm({
          name: me.user.name || '',
          title: me.user.title || '',
          team: me.user.team || '',
          phone: me.user.phone || '',
        });
        setMeta({
          authority: me.authority || [],
          authorityLevels: me.authorityLevels || [],
          stats: me.stats || null,
          recentActivity: me.recentActivity || [],
        });
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  const set = (key) => (e) => {
    setSaved(false);
    setForm((f) => ({ ...f, [key]: e.target.value }));
  };

  const dirty =
    form.name !== (user?.name || '') ||
    form.title !== (user?.title || '') ||
    form.team !== (user?.team || '') ||
    form.phone !== (user?.phone || '');

  const save = async (e) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setSaved(false);
    try {
      const res = await api.updateProfile({
        name: form.name.trim(),
        title: form.title.trim(),
        team: form.team.trim(),
        phone: form.phone.trim(),
      });
      onUserChange?.(res.user);
      setForm({
        name: res.user.name || '',
        title: res.user.title || '',
        team: res.user.team || '',
        phone: res.user.phone || '',
      });
      setSaved(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  const rotatePin = async (e) => {
    e.preventDefault();
    setPinError(null);
    setPinMessage(null);
    if (pin.newPin !== pin.confirmPin) {
      setPinError('The new PIN and its confirmation do not match.');
      return;
    }
    setPinBusy(true);
    try {
      await api.changePin(pin.currentPin, pin.newPin);
      setPin({ currentPin: '', newPin: '', confirmPin: '' });
      setPinMessage('PIN updated. Use it the next time you sign in.');
    } catch (err) {
      setPinError(err.message);
    } finally {
      setPinBusy(false);
    }
  };

  if (loading) {
    return (
      <div className="row" style={{ gap: 10, color: 'var(--muted)', padding: 40 }}>
        <span className="spinner" /> Loading profile…
      </div>
    );
  }

  const initials = (form.name || 'A').split(' ').map((p) => p[0]).slice(0, 2).join('');
  const stats = meta.stats || {};

  return (
    <>
      <header className="page-head">
        <div>
          <h1>My profile</h1>
          <p>
            Your details appear on every decision you sign, so keep them current. Changes are written to the
            audit trail and take effect immediately.
          </p>
        </div>
      </header>

      <div className="grid split">
        <div className="stack">
          <Card title="Adjuster details">
            <form onSubmit={save} className="stack">
              {error && <Alert tone="error">{error}</Alert>}
              {saved && <Alert tone="ok">Profile saved.</Alert>}

              <div className="profile-head">
                <span className="avatar lg">{initials}</span>
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontWeight: 650, fontSize: 15 }}>{form.name || 'Unnamed adjuster'}</div>
                  <div className="small muted">{form.title || user?.roleLabel || 'Adjuster'}</div>
                  <div className="small faint">{user?.email}</div>
                </div>
              </div>

              <div className="form-grid">
                <div className="field">
                  <label htmlFor="name">Full name</label>
                  <input id="name" value={form.name} onChange={set('name')} required minLength={2} maxLength={80} />
                </div>
                <div className="field">
                  <label htmlFor="title">Job title</label>
                  <input id="title" value={form.title} onChange={set('title')} maxLength={80} placeholder="Motor Claims Adjuster" />
                </div>
                <div className="field">
                  <label htmlFor="team">Team</label>
                  <input id="team" value={form.team} onChange={set('team')} maxLength={80} placeholder="Motor Fast Track" />
                </div>
                <div className="field">
                  <label htmlFor="phone">Contact number</label>
                  <input id="phone" value={form.phone} onChange={set('phone')} maxLength={40} placeholder="+44 20 7946 0812" />
                </div>
                <div className="field">
                  <label htmlFor="email">Email</label>
                  <input id="email" value={user?.email || ''} readOnly disabled />
                  <span className="help">Set by claims operations — it identifies you at sign-in.</span>
                </div>
                <div className="field">
                  <label htmlFor="role">Role &amp; authority</label>
                  <input id="role" value={user?.roleLabel || user?.role || ''} readOnly disabled />
                  <span className="help">Role controls which claims you may decide; contact operations to change it.</span>
                </div>
              </div>

              <div className="btn-row">
                <button className="btn primary" type="submit" disabled={saving || !dirty}>
                  {saving ? 'Saving…' : dirty ? 'Save changes' : 'Saved'}
                </button>
                {dirty && (
                  <button
                    className="btn ghost"
                    type="button"
                    onClick={() => setForm({
                      name: user?.name || '',
                      title: user?.title || '',
                      team: user?.team || '',
                      phone: user?.phone || '',
                    })}
                  >
                    Discard
                  </button>
                )}
              </div>
            </form>
          </Card>

          <Card title="Change sign-in PIN">
            <form onSubmit={rotatePin} className="stack">
              {pinError && <Alert tone="error">{pinError}</Alert>}
              {pinMessage && <Alert tone="ok">{pinMessage}</Alert>}
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="currentPin">Current PIN</label>
                  <input
                    id="currentPin"
                    type="password"
                    inputMode="numeric"
                    autoComplete="current-password"
                    value={pin.currentPin}
                    onChange={(e) => setPin((p) => ({ ...p, currentPin: e.target.value }))}
                    required
                  />
                </div>
                <div className="field">
                  <label htmlFor="newPin">New PIN</label>
                  <input
                    id="newPin"
                    type="password"
                    inputMode="numeric"
                    autoComplete="new-password"
                    value={pin.newPin}
                    onChange={(e) => setPin((p) => ({ ...p, newPin: e.target.value }))}
                    required
                  />
                  <span className="help">4–8 digits.</span>
                </div>
                <div className="field">
                  <label htmlFor="confirmPin">Confirm new PIN</label>
                  <input
                    id="confirmPin"
                    type="password"
                    inputMode="numeric"
                    autoComplete="new-password"
                    value={pin.confirmPin}
                    onChange={(e) => setPin((p) => ({ ...p, confirmPin: e.target.value }))}
                    required
                  />
                </div>
              </div>
              <div className="btn-row">
                <button className="btn" type="submit" disabled={pinBusy}>
                  {pinBusy ? 'Updating…' : 'Update PIN'}
                </button>
              </div>
            </form>
          </Card>
        </div>

        <div className="stack">
          <Card title="Your activity">
            <div className="stat-grid">
              <div className="stat">
                <span className="stat-label">Assessments</span>
                <strong>{stats.assessments ?? 0}</strong>
              </div>
              <div className="stat">
                <span className="stat-label">Decisions</span>
                <strong>{stats.decisions ?? 0}</strong>
              </div>
              <div className="stat">
                <span className="stat-label">Approvals</span>
                <strong>{stats.approvals ?? 0}</strong>
              </div>
              <div className="stat">
                <span className="stat-label">Overrides</span>
                <strong>{stats.overrides ?? 0}</strong>
              </div>
            </div>
            {meta.recentActivity.length ? (
              <ul className="profile-activity">
                {meta.recentActivity.slice(0, 6).map((event) => (
                  <li key={event.id}>
                    <span className="mono small faint">{new Date(event.at).toLocaleString()}</span>
                    <div className="small">{event.label || event.type}</div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="small faint" style={{ margin: 0 }}>No recorded activity yet.</p>
            )}
          </Card>

          <Card title="What your role can do">
            <ul className="profile-activity">
              {(meta.authority.length ? meta.authority : []).map((line) => (
                <li key={line}><div className="small">{line}</div></li>
              ))}
              {!meta.authority.length && <li><div className="small faint">No extra authority recorded.</div></li>}
            </ul>
            {meta.authorityLevels?.length ? (
              <p className="small faint" style={{ marginBottom: 0 }}>
                Sign-off limits: {meta.authorityLevels.join(' · ')}
              </p>
            ) : null}
          </Card>
        </div>
      </div>
    </>
  );
}
