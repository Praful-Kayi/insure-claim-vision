/**
 * Perceptual hashing (average hash, 8x8) of claim photos.
 *
 * Used for two things:
 *  1. duplicate-photo detection — the same image reused across claims is a classic
 *     staged-claim signal and is fed to the fraud model as a feature;
 *  2. an evidence digest stored with the assessment so an adjuster can prove which
 *     image a decision was made on.
 */

const HASH_SIZE = 8;

/** Downscale to 8x8 grey by box averaging, then threshold on the mean. */
export function averageHash(image) {
  const { width, height, data } = image;
  if (!width || !height || !data) throw new Error('averageHash requires { width, height, data }');

  const cells = HASH_SIZE * HASH_SIZE;
  const sums = new Float64Array(cells);
  const counts = new Float64Array(cells);

  for (let y = 0; y < height; y++) {
    const cy = Math.min(HASH_SIZE - 1, Math.floor((y / height) * HASH_SIZE));
    for (let x = 0; x < width; x++) {
      const cx = Math.min(HASH_SIZE - 1, Math.floor((x / width) * HASH_SIZE));
      const p = (y * width + x) * 4;
      const lum = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      sums[cy * HASH_SIZE + cx] += lum;
      counts[cy * HASH_SIZE + cx] += 1;
    }
  }

  const grey = Array.from(sums, (s, i) => (counts[i] ? s / counts[i] : 0));
  const mean = grey.reduce((a, b) => a + b, 0) / grey.length;

  let bits = '';
  for (const v of grey) bits += v >= mean ? '1' : '0';
  return {
    hash: bitsToHex(bits),
    bits,
    size: HASH_SIZE,
    meanLuminance: Number(mean.toFixed(2)),
  };
}

function bitsToHex(bits) {
  let hex = '';
  for (let i = 0; i < bits.length; i += 4) {
    hex += parseInt(bits.slice(i, i + 4), 2).toString(16);
  }
  return hex;
}

/** Hamming distance between two hex hashes (lower = more similar). */
export function hammingDistance(a, b) {
  if (!a || !b || a.length !== b.length) return Infinity;
  let distance = 0;
  for (let i = 0; i < a.length; i++) {
    const x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    distance += (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1);
  }
  return distance;
}

/** Duplicate when the perceptual hashes differ by <= 6 of 64 bits. */
export function isDuplicate(hashA, hashB, tolerance = 6) {
  return hammingDistance(hashA, hashB) <= tolerance;
}
