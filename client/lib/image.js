/**
 * Image handling.
 *
 * Claim photos never leave the browser as an original file: they are decoded on a canvas,
 * downscaled to a fixed working width and sent to the API as raw RGBA. That keeps the
 * payload small, makes inference deterministic across devices, and means no EXIF GPS
 * metadata is forwarded. `demoPhoto` synthesises a claim photo locally so the whole
 * workflow can be demonstrated without uploading personal data.
 */

export const MAX_SIDE = 640;

function toCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  return { canvas, ctx };
}

function pack(canvas, ctx) {
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return {
    image: { width: canvas.width, height: canvas.height, data: new Uint8Array(data.buffer.slice(0)) },
    preview: canvas.toDataURL('image/jpeg', 0.86),
  };
}

/** Decode an uploaded file to {image:{width,height,data}, preview:dataUrl}. */
export async function fileToPixels(file) {
  if (!file) throw new Error('No file selected.');
  if (!/^image\/(jpeg|png|webp|heic|heif)$/i.test(file.type)) {
    throw new Error('Upload a JPEG, PNG or WebP photo of the vehicle damage.');
  }
  if (file.size > 10 * 1024 * 1024) throw new Error('Photo is larger than 10 MB. Please use a smaller image.');

  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(64, Math.round(bitmap.width * scale));
  const height = Math.max(64, Math.round(bitmap.height * scale));
  const { canvas, ctx } = toCanvas(width, height);
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close?.();
  return { ...pack(canvas, ctx), name: file.name };
}

/* ------------------------------------------------------------------ demo photos */

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Rear body is plum rather than red: a saturated red falls inside the YCbCr skin locus used by
// the vehicle gate, which made rear demo photos read as a large skin blob and get rejected.
const BODY_COLOURS = {
  front: ['#2c3f66', '#3f5b8c'],
  rear: ['#4e2648', '#7d4676'],
  side: ['#c9ccd2', '#e2e5ea'],
};

/**
 * Synthesise a plausible claim photo: a panel-lit vehicle body with panel seams, a window,
 * and localised damage (scuffed paint, dents, exposed primer/rust) whose texture and tone
 * contrast is what the vision stage is designed to localise.
 */
export function demoPhoto(view = 'front', seed = 7) {
  const rand = mulberry32(seed + view.length * 31);
  const W = 560;
  const H = 400;
  const { canvas, ctx } = toCanvas(W, H);

  // Workshop backdrop.
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#3a3f46');
  bg.addColorStop(0.62, '#4a5058');
  bg.addColorStop(1, '#2b2f34');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 9000; i++) {
    const v = Math.floor(40 + rand() * 40);
    ctx.fillStyle = `rgba(${v},${v + 3},${v + 6},0.35)`;
    ctx.fillRect(rand() * W, rand() * H, 1.4, 1.4);
  }

  // Vehicle body.
  const [c1, c2] = BODY_COLOURS[view] || BODY_COLOURS.front;
  const bodyGrad = ctx.createLinearGradient(0, 90, 0, 320);
  bodyGrad.addColorStop(0, c2);
  bodyGrad.addColorStop(0.45, c1);
  bodyGrad.addColorStop(1, '#1b2330');
  ctx.fillStyle = bodyGrad;
  roundRect(ctx, 58, 104, W - 116, 218, 26);
  ctx.fill();

  // Highlight sweep + window.
  const gloss = ctx.createLinearGradient(90, 110, 300, 200);
  gloss.addColorStop(0, 'rgba(255,255,255,0.22)');
  gloss.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = gloss;
  roundRect(ctx, 70, 112, 260, 90, 18);
  ctx.fill();

  ctx.fillStyle = 'rgba(18,24,34,0.86)';
  roundRect(ctx, view === 'rear' ? 96 : 110, 122, 250, 74, 16);
  ctx.fill();

  // Panel seams (consistent, low-contrast edges).
  ctx.strokeStyle = 'rgba(10,14,20,0.55)';
  ctx.lineWidth = 2;
  for (const x of [186, 300, 392]) {
    ctx.beginPath();
    ctx.moveTo(x, 108);
    ctx.lineTo(x, 316);
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.beginPath();
  ctx.moveTo(64, 250);
  ctx.lineTo(W - 64, 250);
  ctx.stroke();

  // Headlamp / tail-lamp cluster.
  ctx.fillStyle = view === 'rear' ? 'rgba(190,40,40,0.85)' : 'rgba(226,232,240,0.9)';
  roundRect(ctx, view === 'rear' ? 70 : W - 150, 196, 82, 40, 10);
  ctx.fill();

  // Damage: 2–3 localised defects.
  const spots = view === 'side' ? 3 : 2;
  for (let s = 0; s < spots; s++) {
    const cx = 110 + rand() * (W - 220);
    const cy = 170 + rand() * 110;
    const rx = 22 + rand() * 26;
    const ry = 14 + rand() * 18;
    drawDamage(ctx, cx, cy, rx, ry, rand);
  }

  return { ...pack(canvas, ctx), name: `demo-${view}.jpg` };
}

function drawDamage(ctx, cx, cy, rx, ry, rand) {
  ctx.save();
  // Dent: darker, low-light crater.
  const dent = ctx.createRadialGradient(cx, cy, 1, cx, cy, Math.max(rx, ry));
  dent.addColorStop(0, 'rgba(8,10,14,0.85)');
  dent.addColorStop(0.65, 'rgba(20,24,30,0.45)');
  dent.addColorStop(1, 'rgba(20,24,30,0)');
  ctx.fillStyle = dent;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, rand() * Math.PI, 0, Math.PI * 2);
  ctx.fill();

  // Exposed primer / rust speckle: high local variance.
  const speckles = 130 + Math.floor(rand() * 90);
  for (let i = 0; i < speckles; i++) {
    const a = rand() * Math.PI * 2;
    const r = Math.sqrt(rand());
    const x = cx + Math.cos(a) * rx * r;
    const y = cy + Math.sin(a) * ry * r;
    const t = rand();
    if (t > 0.72) ctx.fillStyle = `rgba(${140 + rand() * 60},${58 + rand() * 30},${30 + rand() * 20},0.85)`;
    else if (t > 0.42) ctx.fillStyle = `rgba(${214 + rand() * 30},${214 + rand() * 30},${210 + rand() * 30},0.75)`;
    else ctx.fillStyle = `rgba(${8 + rand() * 24},${10 + rand() * 24},${14 + rand() * 24},0.8)`;
    const size = 1.2 + rand() * 3.4;
    ctx.fillRect(x, y, size, size);
  }

  // Scratches: directional high-frequency strokes.
  const scratches = 10 + Math.floor(rand() * 8);
  for (let i = 0; i < scratches; i++) {
    const a = rand() * Math.PI * 2;
    const len = 8 + rand() * 34;
    ctx.strokeStyle = rand() > 0.5 ? 'rgba(240,244,248,0.55)' : 'rgba(12,14,18,0.7)';
    ctx.lineWidth = 0.8 + rand() * 1.5;
    ctx.beginPath();
    ctx.moveTo(cx + (rand() - 0.5) * rx, cy + (rand() - 0.5) * ry);
    ctx.lineTo(cx + Math.cos(a) * len, cy + Math.sin(a) * len);
    ctx.stroke();
  }
  ctx.restore();
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** Base64 payload for the API (raw RGBA bytes). */
export function toBase64(bytes) {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}
