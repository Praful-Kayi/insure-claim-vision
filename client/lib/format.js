/** Presentation helpers shared by the dashboard pages. */

// Claims are priced in Indian rupees; en-IN gives lakh/crore grouping (₹1,23,456).
export const CURRENCY = 'INR';

const LOCALES = { INR: 'en-IN', GBP: 'en-GB', USD: 'en-US', EUR: 'de-DE' };

export const currency = (value, code = CURRENCY) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return new Intl.NumberFormat(LOCALES[code] || 'en-IN', {
    style: 'currency',
    currency: code,
    maximumFractionDigits: 0,
  }).format(Number(value));
};

export const money = (value, code = CURRENCY) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return new Intl.NumberFormat(LOCALES[code] || 'en-IN', {
    style: 'currency',
    currency: code,
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(Number(value));
};

export const pct = (value, digits = 0) => `${(Number(value || 0) * 100).toFixed(digits)}%`;

export const titleCase = (value = '') =>
  String(value)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());

export const dateTime = (value) => {
  if (!value) return '—';
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' });
};

export const timeAgo = (value) => {
  if (!value) return '—';
  const diff = Date.now() - new Date(value).getTime();
  const mins = Math.round(diff / 60000);
  if (mins < 1) return 'just now';
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  return `${days}d ago`;
};

export const SEVERITY_TONE = { minor: 'ok', moderate: 'warn', severe: 'bad', none: 'neutral' };
export const BAND_TONE = { low: 'ok', medium: 'warn', high: 'bad', critical: 'bad' };
export const STATUS_TONE = {
  awaiting_assessment: 'neutral',
  assessed: 'info',
  approved: 'ok',
  overridden: 'warn',
  referred: 'warn',
  rejected: 'bad',
};

export const signed = (value, digits = 2) => {
  const n = Number(value || 0);
  return `${n > 0 ? '+' : ''}${n.toFixed(digits)}`;
};
