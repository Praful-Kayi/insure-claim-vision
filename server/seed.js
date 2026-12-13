/**
 * Demo data.
 *
 * Seeds a small claims queue so the dashboard is usable immediately. Claims are seeded
 * *without* an assessment — the adjuster (or the demo walkthrough) runs the model on a
 * photo, which keeps the machine output honest rather than pre-baking numbers.
 *
 * The metadata is deliberately varied so the fraud model has something to say: a clean
 * low-risk claim, a late-night single-vehicle incident with a high claimed amount, and a
 * repeat policyholder with a preferred repairer.
 */

import { newId } from './store.js';

const daysAgo = (n, hour = 18) => {
  const d = new Date(Date.now() - n * 86400000);
  d.setHours(hour, 15, 0, 0);
  return d.toISOString();
};

const DEMO = [
  {
    policyholder: 'Amara Whitfield',
    policyNumber: 'POL-88214',
    vehicle: { make: 'Volkswagen', model: 'Golf', year: 2019, registration: 'LM19 KRT', colour: 'Deep blue' },
    incidentAt: daysAgo(2, 8),
    reportedAt: daysAgo(2, 9),
    claimedAmount: 77500,
    repairer: 'Northgate Bodyshop',
    location: 'M4 motorway, Reading',
    channel: 'mobile_app',
    view: 'rear',
    notes: 'Rear-ended at low speed in traffic. Bumper scuffed, boot lid slightly misaligned.',
  },
  {
    policyholder: 'Idris Bello',
    policyNumber: 'POL-77410',
    vehicle: { make: 'BMW', model: '3 Series', year: 2017, registration: 'YB17 XPD', colour: 'Silver' },
    incidentAt: daysAgo(1, 2),
    reportedAt: daysAgo(0, 23),
    claimedAmount: 441000,
    repairer: 'Elite Auto Restore Ltd',
    location: 'Unnamed car park, Birmingham',
    channel: 'web_form',
    view: 'front',
    notes: 'Single-vehicle impact. Claimant reports striking a bollard; no third party details provided.',
    priorFraudFlags: 1,
  },
  {
    policyholder: 'Sofia Marchetti',
    policyNumber: 'POL-40122',
    vehicle: { make: 'Ford', model: 'Focus', year: 2020, registration: 'GX20 FHL', colour: 'White' },
    incidentAt: daysAgo(6, 14),
    reportedAt: daysAgo(6, 15),
    claimedAmount: 131000,
    repairer: 'City Motors Repair',
    location: 'Sainsbury car park, Leeds',
    channel: 'broker',
    view: 'side',
    notes: 'Trolley damage while parked. Photographs taken on scene.',
  },
  {
    policyholder: 'Marcus Lindqvist',
    policyNumber: 'POL-40122',
    vehicle: { make: 'Ford', model: 'Focus', year: 2020, registration: 'GX20 FHL', colour: 'White' },
    incidentAt: daysAgo(40, 21),
    reportedAt: daysAgo(39, 10),
    claimedAmount: 220500,
    repairer: 'City Motors Repair',
    location: 'Retail park, Sheffield',
    channel: 'broker',
    view: 'front',
    notes: 'Second claim on this policy in six weeks. Same repairer nominated both times.',
    priorFraudFlags: 1,
  },
  {
    policyholder: 'Hannah Okonkwo',
    policyNumber: 'POL-99031',
    vehicle: { make: 'Toyota', model: 'Corolla', year: 2022, registration: 'PL22 WDV', colour: 'Grey' },
    incidentAt: daysAgo(4, 17),
    reportedAt: daysAgo(4, 18),
    claimedAmount: 199500,
    repairer: 'Dealer Approved Body Centre',
    location: 'A40, Oxford',
    channel: 'mobile_app',
    view: 'side',
    notes: 'Sideswiped while parked on street. Third-party insurer already contacted.',
  },
];

export async function seedDemoData(store, logger) {
  const existing = await store.listClaims({});
  if (existing.length) return { seeded: 0 };

  const now = new Date().toISOString();
  for (const demo of DEMO) {
    const seq = await store.bumpCounter('claim_reference');
    const claim = {
      id: newId('clm'),
      reference: `MCV-${new Date().getFullYear()}-${String(seq).padStart(4, '0')}`,
      status: 'awaiting_assessment',
      channel: 'mobile_app',
      priorFraudFlags: 0,
      ...demo,
      vehicle: { ...demo.vehicle },
      createdBy: 'system_seed',
      createdAt: now,
      updatedAt: now,
    };
    await store.createClaim(claim);
    await store.appendAudit({
      id: newId('aud'),
      action: 'claim.created',
      claimId: claim.id,
      actorId: 'system_seed',
      actorName: 'Demo seed',
      detail: { reference: claim.reference, source: 'demo_seed' },
    });
  }
  logger?.info('demo_seeded', { claims: DEMO.length });
  return { seeded: DEMO.length };
}
