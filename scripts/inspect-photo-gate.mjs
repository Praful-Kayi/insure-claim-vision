/**
 * Tuning helper for the vehicle-photo gate.
 *
 * Prints the measurements the gate derives for each fixture frame so a threshold change can be
 * justified by numbers instead of guesswork. Not part of the test suite:
 *
 *   node scripts/inspect-photo-gate.mjs
 */

import { validateVehiclePhoto } from '../shared/inference/vehicle.js';
import {
  carPanel,
  flatWall,
  pagePhoto,
  photoCarStreet,
  photoDentCloseUp,
  photoNightFlash,
  photoWhiteCar,
  scenery,
  selfie,
} from '../tests/fixtures/photo-frames.js';

const frames = [
  ['photo:car street', photoCarStreet(), true],
  ['photo:white car', photoWhiteCar(), true],
  ['photo:dent close-up', photoDentCloseUp(), true],
  ['photo:night flash', photoNightFlash(), true],
  ['panel:car panel', carPanel(), true],
  ['wrong:page of text', pagePhoto(), false],
  ['wrong:selfie', selfie(), false],
  ['wrong:scenery', scenery(), false],
  ['wrong:blank wall', flatWall(), false],
];

const pct = (v) => `${(v * 100).toFixed(1)}%`;
let failures = 0;

for (const [label, image, shouldAccept] of frames) {
  const result = validateVehiclePhoto(image);
  const ok = result.accepted === shouldAccept;
  if (!ok) failures += 1;
  const f = result.features;
  console.log(
    `${ok ? 'ok  ' : 'FAIL'} ${label.padEnd(22)} accepted=${String(result.accepted).padEnd(5)} ` +
      `score=${result.score.toFixed(2)} ` +
      `panel=${pct(f.panelFraction)} gloss=${pct(f.glossFraction)} dark=${pct(f.darkFraction)} ` +
      `edge=${pct(f.edgeDensity)} sat=${f.meanSat.toFixed(3)} skinBlob=${pct(f.skinBlobFraction)} ` +
      `white=${pct(f.whiteFraction)} mid=${pct(f.midtoneFraction)} hueBins=${f.hueCount}`
  );
  const docs = {
    person: f.personScore,
    document: f.documentScore,
    landscape: f.landscapeScore,
    flat: f.flatScore,
  };
  console.log(
    `     scores: person=${docs.person.toFixed(2)} document=${docs.document.toFixed(2)} ` +
      `landscape=${docs.landscape.toFixed(2)} flat=${docs.flat.toFixed(2)} ` +
      `sky=${pct(f.skyFraction)}`
  );
  if (result.reasons.length) {
    console.log(`     reasons: ${result.reasons.map((r) => `${r.code} (${r.detail})`).join('; ')}`);
  }
}

console.log(`\n${frames.length - failures}/${frames.length} fixtures matched expectations`);
process.exit(failures === 0 ? 0 : 1);
