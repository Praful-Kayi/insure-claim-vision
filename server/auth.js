/**
 * Adjuster authentication & authority.
 *
 * Deliberately dependency-free: PINs are stored as scrypt hashes with a per-user salt and
 * sessions are HMAC-signed, httpOnly cookies. There is no password reset flow and no user
 * self-registration — the platform is an internal claims tool, so adjusters are provisioned
 * by the claims operations team (see `seedAdjusters`).
 */

import crypto from 'node:crypto';

export const SESSION_COOKIE = 'icv_session';
const DEFAULT_TTL_MS = 8 * 60 * 60 * 1000;

export const ROLE_LABELS = {
  adjuster: 'Motor adjuster',
  senior: 'Senior adjuster',
  siu: 'SIU investigator',
};

/** Role that may sign off each routing authority level. */
export const ROUTE_AUTHORITY = {
  auto_approve: ['adjuster', 'senior', 'siu'],
  adjuster_review: ['adjuster', 'senior', 'siu'],
  senior_review: ['senior', 'siu'],
  siu_referral: ['siu', 'senior'],
};

export function hashPin(pin, salt = crypto.randomBytes(16).toString('hex')) {
  const hash = crypto.scryptSync(String(pin), salt, 32, { N: 16384, r: 8, p: 1 }).toString('hex');
  return { salt, hash };
}

export function verifyPin(pin, { salt, hash }) {
  if (!salt || !hash) return false;
  const candidate = crypto.scryptSync(String(pin), salt, 32, { N: 16384, r: 8, p: 1 });
  const expected = Buffer.from(hash, 'hex');
  return candidate.length === expected.length && crypto.timingSafeEqual(candidate, expected);
}

/**
 * Demo adjusters. PINs are printed on the login screen of the demo deployment; in a real
 * deployment these records are provisioned from the insurer's IdP and the PIN is replaced
 * by SSO (see README → Production hardening).
 */
export function seedAdjusters() {
  const people = [
    { id: 'adj_maya', name: 'Maya Okafor', email: 'adjuster@insureclaim.io', role: 'adjuster', team: 'Motor Fast Track', title: 'Motor Claims Adjuster', phone: '+44 20 7946 0812', pin: '4242' },
    { id: 'adj_daniel', name: 'Daniel Reyes', email: 'senior@insureclaim.io', role: 'senior', team: 'Motor Complex', title: 'Senior Adjuster — Complex Motor', phone: '+44 20 7946 0913', pin: '5151' },
    { id: 'adj_priya', name: 'Priya Nair', email: 'siu@insureclaim.io', role: 'siu', team: 'Special Investigations', title: 'SIU Investigator', phone: '+44 20 7946 0744', pin: '7373' },
  ];
  return people.map(({ pin, ...person }) => {
    const { salt, hash } = hashPin(pin);
    return { ...person, salt, pinHash: hash, active: true, createdAt: new Date().toISOString() };
  });
}

export function sessionSecret() {
  if (process.env.SESSION_SECRET && process.env.SESSION_SECRET.length >= 16) return process.env.SESSION_SECRET;
  // Ephemeral secret: sessions do not survive a restart, which is the safe default.
  return crypto.createHash('sha256').update(`icv-dev-${process.pid}-${Date.now()}`).digest('hex');
}

const b64url = (buf) => Buffer.from(buf).toString('base64url');

export function createSessionToken(user, secret, ttlMs = DEFAULT_TTL_MS) {
  const payload = b64url(JSON.stringify({
    sub: user.id,
    name: user.name,
    role: user.role,
    exp: Date.now() + ttlMs,
  }));
  const sig = crypto.createHmac('sha256', secret).update(payload).digest('base64url');
  return `${payload}.${sig}`;
}

export function readSessionToken(token, secret) {
  if (!token || !token.includes('.')) return null;
  const [payload, sig] = token.split('.');
  const expected = crypto.createHmac('sha256', secret).update(payload).digest('base64url');
  const a = Buffer.from(sig || '');
  const b = Buffer.from(expected);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
  try {
    const data = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8'));
    if (!data.exp || data.exp < Date.now()) return null;
    return data;
  } catch {
    return null;
  }
}

export function parseCookies(header = '') {
  const out = {};
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    out[part.slice(0, idx).trim()] = decodeURIComponent(part.slice(idx + 1).trim());
  }
  return out;
}

export function sessionCookie(token, { maxAge = DEFAULT_TTL_MS / 1000, secure = false } = {}) {
  const attrs = [
    `${SESSION_COOKIE}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    `Max-Age=${Math.floor(maxAge)}`,
  ];
  if (secure) attrs.push('Secure');
  return attrs.join('; ');
}

export function clearCookie() {
  return `${SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0`;
}

/** Express middleware: resolve the session, or 401 for protected routes. */
export function requireUser(secret, { optional = false } = {}) {
  return (req, res, next) => {
    const token = parseCookies(req.headers.cookie || '')[SESSION_COOKIE];
    const session = readSessionToken(token, secret);
    if (!session) {
      if (optional) return next();
      return res.status(401).json({ error: 'unauthenticated', message: 'Sign in to continue.' });
    }
    req.user = session;
    next();
  };
}

export function canHandleRoute(route, role) {
  return (ROUTE_AUTHORITY[route] || []).includes(role);
}
