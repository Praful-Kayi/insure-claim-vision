import React, { useMemo, useState } from 'react';
import { api } from '../lib/api.js';
import { demoPhoto, fileToPixels, toBase64 } from '../lib/image.js';
import { Alert, Card } from '../components/ui.jsx';
import PhotoOverlay from '../components/PhotoOverlay.jsx';
import { analyzeDamage } from '../../shared/inference/vision.js';

const VIEWS = [
  { value: 'front', label: 'Front three-quarter' },
  { value: 'rear', label: 'Rear three-quarter' },
  { value: 'side', label: 'Side profile' },
];

const CHANNELS = ['mobile_app', 'web_form', 'broker', 'phone', 'repairer_portal'];

const toLocalInput = (date) => {
  const d = new Date(date);
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
};

export default function NewClaim({ navigate }) {
  const now = new Date();
  const [form, setForm] = useState({
    policyholder: '',
    policyNumber: '',
    make: '',
    model: '',
    year: String(now.getFullYear() - 4),
    registration: '',
    colour: '',
    incidentAt: toLocalInput(new Date(now.getTime() - 2 * 3600 * 1000)),
    claimedAmount: '',
    repairer: '',
    location: '',
    channel: 'mobile_app',
    view: 'front',
    notes: '',
  });
  const [photo, setPhoto] = useState(null);
  const [gate, setGate] = useState(null);
  const [gateBusy, setGateBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState('');

  /**
   * The moment the gate accepts the frame, run the detector locally so the damaged part is
   * highlighted on the photo itself — the adjuster sees the evidence before submitting.
   */
  const preview = useMemo(() => {
    if (!photo || !gate?.accepted) return null;
    try {
      const analysis = analyzeDamage(photo.image, { view: form.view });
      return analysis.regions?.length ? analysis : null;
    } catch {
      return null;
    }
  }, [photo, gate, form.view]);

  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));

  /**
   * Ask the model whether this frame is a photograph of a vehicle part. Nothing else may
   * enter the damage pipeline, so the claim cannot be submitted until this passes.
   */
  const runGate = async (decoded) => {
    setGateBusy(true);
    setGate(null);
    try {
      const res = await api.validatePhoto({
        width: decoded.image.width,
        height: decoded.image.height,
        data: toBase64(decoded.image.data),
      });
      setGate(res.validation);
    } catch (err) {
      setGate({ accepted: false, reasons: [err.message], checks: [] });
    } finally {
      setGateBusy(false);
    }
  };

  const attachFile = async (file) => {
    setError(null);
    try {
      const decoded = await fileToPixels(file);
      setPhoto({ ...decoded, source: 'upload' });
      await runGate(decoded);
    } catch (err) {
      setError(err.message);
    }
  };

  const attachDemo = async () => {
    setError(null);
    const decoded = demoPhoto(form.view, Math.floor(Math.random() * 9000) + 11);
    setPhoto({ ...decoded, source: 'demo' });
    await runGate(decoded);
  };

  const clearPhoto = () => {
    setPhoto(null);
    setGate(null);
  };

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    let claimId = null;
    try {
      setProgress('Creating claim…');
      const created = await api.createClaim({
        policyholder: form.policyholder,
        policyNumber: form.policyNumber,
        vehicle: {
          make: form.make,
          model: form.model,
          year: Number(form.year),
          registration: form.registration,
          colour: form.colour,
        },
        incidentAt: new Date(form.incidentAt).toISOString(),
        claimedAmount: form.claimedAmount ? Number(form.claimedAmount) : undefined,
        repairer: form.repairer,
        location: form.location,
        channel: form.channel,
        view: form.view,
        notes: form.notes,
      });
      const claimIdCreated = created.claim.id;
      claimId = claimIdCreated;

      if (photo) {
        setProgress('Running damage detection, cost estimation and fraud screening…');
        // The downscaled preview travels with the assessment so the claim page can keep
        // showing the exact photo the model scored — with the damage highlight on it.
        await api.assess(
          claimIdCreated,
          { width: photo.image.width, height: photo.image.height, data: toBase64(photo.image.data) },
          form.view,
          photo.preview,
        );
      }
      navigate(`/claims/${claimIdCreated}`);
    } catch (err) {
      if (err.code === 'not_vehicle_photo') {
        setGate({ accepted: false, reasons: err.details?.reasons || [err.message], checks: err.details?.checks || [] });
        setError('The model rejected this photo because it does not show a vehicle part. Attach a photo of the car.');
        setBusy(false);
        setProgress('');
        return;
      }
      setError(err.message);
      setBusy(false);
      setProgress('');
    }
  };

  return (
    <>
      <header className="page-head">
        <div>
          <h1>New claim</h1>
          <p>
            Register a claim, attach the claimant’s photograph and run the machine assessment in one step. The
            assessment is stored with its model version, cost lines and fraud contributions.
          </p>
        </div>
        <button className="btn ghost" type="button" onClick={() => navigate('/')}>← Back to queue</button>
      </header>

      <form onSubmit={submit} className="grid split">
        <div className="stack">
          <Card title="Policyholder & policy" bodyClass="card-body">
            <div className="form-grid">
              <div className="field">
                <label htmlFor="policyholder">Policyholder name</label>
                <input id="policyholder" value={form.policyholder} onChange={set('policyholder')} required maxLength={120} placeholder="Amara Whitfield" />
              </div>
              <div className="field">
                <label htmlFor="policyNumber">Policy number</label>
                <input id="policyNumber" value={form.policyNumber} onChange={set('policyNumber')} required maxLength={60} placeholder="POL-88214" />
              </div>
            </div>
          </Card>

          <Card title="Vehicle">
            <div className="form-grid">
              <div className="field">
                <label htmlFor="make">Make</label>
                <input id="make" value={form.make} onChange={set('make')} required maxLength={60} placeholder="Volkswagen" />
              </div>
              <div className="field">
                <label htmlFor="model">Model</label>
                <input id="model" value={form.model} onChange={set('model')} required maxLength={60} placeholder="Golf" />
              </div>
              <div className="field">
                <label htmlFor="year">Year</label>
                <input id="year" type="number" min="1950" max="2100" value={form.year} onChange={set('year')} />
              </div>
              <div className="field">
                <label htmlFor="registration">Registration</label>
                <input id="registration" value={form.registration} onChange={set('registration')} maxLength={20} placeholder="LM19 KRT" />
              </div>
              <div className="field">
                <label htmlFor="colour">Colour</label>
                <input id="colour" value={form.colour} onChange={set('colour')} maxLength={40} placeholder="Deep blue" />
              </div>
              <div className="field">
                <label htmlFor="view">Photo angle</label>
                <select id="view" value={form.view} onChange={set('view')}>
                  {VIEWS.map((v) => <option key={v.value} value={v.value}>{v.label}</option>)}
                </select>
                <span className="help">Used to pick the correct panel layout before detection.</span>
              </div>
            </div>
          </Card>

          <Card title="Incident">
            <div className="form-grid">
              <div className="field">
                <label htmlFor="incidentAt">Date &amp; time of incident</label>
                <input id="incidentAt" type="datetime-local" value={form.incidentAt} onChange={set('incidentAt')} required />
              </div>
              <div className="field">
                <label htmlFor="location">Location</label>
                <input id="location" value={form.location} onChange={set('location')} maxLength={120} placeholder="M4 motorway, Reading" />
              </div>
              <div className="field">
                <label htmlFor="claimedAmount">Claimant’s estimate (₹)</label>
                <input id="claimedAmount" type="number" min="0" step="1" value={form.claimedAmount} onChange={set('claimedAmount')} placeholder="62000" />
              </div>
              <div className="field">
                <label htmlFor="repairer">Nominated repairer</label>
                <input id="repairer" value={form.repairer} onChange={set('repairer')} maxLength={120} placeholder="Northgate Bodyshop" />
              </div>
              <div className="field">
                <label htmlFor="channel">Intake channel</label>
                <select id="channel" value={form.channel} onChange={set('channel')}>
                  {CHANNELS.map((c) => <option key={c} value={c}>{c.replace(/_/g, ' ')}</option>)}
                </select>
              </div>
              <div className="field full">
                <label htmlFor="notes">Circumstances</label>
                <textarea id="notes" rows={3} value={form.notes} onChange={set('notes')} maxLength={2000} placeholder="Rear-ended at low speed in traffic…" />
              </div>
            </div>
          </Card>
        </div>

        <div className="stack">
          <Card title="Claim photo" hint={photo ? `${photo.image.width}×${photo.image.height}px` : 'Required for assessment'}>
            {error && <div style={{ marginBottom: 12 }}><Alert tone="error">{error}</Alert></div>}

            {photo ? (
              <div className="stack">
                {preview ? (
                  <PhotoOverlay
                    src={photo.preview}
                    regions={preview.regions}
                    heatmap={preview.heatmap}
                    highlight
                    showBoxes={false}
                  />
                ) : (
                  <div className="photo-stage">
                    <img src={photo.preview} alt="Attached claim photo" />
                  </div>
                )}
                {preview && (
                  <span className="small" style={{ color: 'var(--accent)' }}>
                    Damaged area highlighted — {preview.summary || `${preview.regions.length} region(s) detected`}
                  </span>
                )}
                <div className="row between">
                  <span className="small faint">
                    {photo.source === 'demo' ? 'Synthetic demo photo' : photo.name}
                  </span>
                  <button type="button" className="btn sm ghost" onClick={clearPhoto}>Remove</button>
                </div>

                <div data-testid="photo-gate">
                  {gateBusy && (
                    <div className="row small muted" style={{ gap: 8 }}>
                      <span className="spinner" /> Checking the photo shows a vehicle part…
                    </div>
                  )}
                  {!gateBusy && gate?.accepted && (
                    <Alert tone="ok">
                      Accepted — vehicle photo confirmed (confidence {(gate.score * 100).toFixed(0)}%).
                      {gate.summary ? ` ${gate.summary}` : ''}
                    </Alert>
                  )}
                  {!gateBusy && gate && !gate.accepted && (
                    <div className="stack" style={{ gap: 8 }}>
                      <Alert tone="error">
                        Rejected — this does not look like a photo of a car part, so it cannot be assessed.
                      </Alert>
                      <ul className="gate-reasons">
                        {(gate.reasons || []).map((reason) => (
                          <li key={reason}>{reason}</li>
                        ))}
                      </ul>
                      <span className="help">Only photographs of a vehicle body or part are accepted.</span>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <div className="overlay-empty">
                <div>
                  <div style={{ color: 'var(--text)', fontWeight: 600, marginBottom: 6 }}>Attach a damage photo</div>
                  <div style={{ marginBottom: 14 }}>JPEG, PNG or WebP up to 10 MB. Photos are downscaled in the browser before inference.</div>
                  <div className="btn-row" style={{ justifyContent: 'center' }}>
                    <label className="btn sm primary" style={{ cursor: 'pointer' }}>
                      Upload photo
                      <input
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        style={{ display: 'none' }}
                        onChange={(e) => e.target.files?.[0] && attachFile(e.target.files[0])}
                      />
                    </label>
                    <button type="button" className="btn sm" onClick={attachDemo}>Use demo photo</button>
                  </div>
                </div>
              </div>
            )}

            <div className="legend">
              <span><i style={{ background: '#34d399' }} />minor</span>
              <span><i style={{ background: '#fbbf24' }} />moderate</span>
              <span><i style={{ background: '#f87171' }} />severe</span>
            </div>
          </Card>

          <Card title="Submit">
            <div className="stack">
              <p className="small muted" style={{ margin: 0 }}>
                Submitting registers the claim and, if a photo is attached, runs the full pipeline: damage
                localisation → severity grading → repair pricing → fraud screening → routing recommendation.
              </p>
              <button className="btn primary" type="submit" disabled={busy || !photo || !gate?.accepted}>
                {busy
                  ? progress || 'Working…'
                  : !photo
                    ? 'Attach a photo to continue'
                    : gate && !gate.accepted
                      ? 'Photo rejected — attach a vehicle photo'
                      : gateBusy
                        ? 'Checking photo…'
                        : 'Create claim & assess'}
              </button>
              {photo && !gate && !gateBusy && (
                <span className="help">Attach the photo to run the vehicle check.</span>
              )}
            </div>
          </Card>
        </div>
      </form>
    </>
  );
}
