/**
 * Money formatting shared by the inference pipeline and the API.
 *
 * The platform prices motor claims in Indian rupees. `Intl.NumberFormat('en-IN')` gives the
 * Indian digit grouping an Indian adjuster expects — ₹1,23,456 (lakh/crore) rather than
 * ₹123,456 — so every amount in a decision reason, red flag or audit note reads the same way
 * as the dashboard cards.
 */

export const CURRENCY = 'INR';

const SYMBOLS = { INR: '₹', GBP: '£', USD: '$', EUR: '€' };
const LOCALES = { INR: 'en-IN', GBP: 'en-GB', USD: 'en-US', EUR: 'de-DE' };

/**
 * @param {number|string|null} value amount to render
 * @param {string} currency ISO code carried by the assessment (defaults to INR)
 * @param {{decimals?: number}} options
 */
export function formatMoney(value, currency = CURRENCY, { decimals = 0 } = {}) {
  if (value === null || value === undefined || value === '') return '—';
  const n = Number(value);
  if (Number.isNaN(n)) return '—';
  const code = SYMBOLS[currency] ? currency : CURRENCY;
  const digits = Number.isInteger(decimals) && decimals > 0 ? decimals : 0;
  const body = new Intl.NumberFormat(LOCALES[code], {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(n);
  return `${SYMBOLS[code]}${body}`;
}

export default formatMoney;
