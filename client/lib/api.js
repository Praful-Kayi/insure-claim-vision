/** Thin fetch wrapper around the platform API (same-origin, cookie session). */

async function request(path, { method = 'GET', body, signal } = {}) {
  const res = await fetch(path, {
    method,
    credentials: 'same-origin',
    headers: body ? { 'content-type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  const text = await res.text();
  const data = text ? JSON.parse(text) : {};
  if (!res.ok) {
    const error = new Error(data.message || `Request failed (${res.status})`);
    error.status = res.status;
    error.code = data.error;
    error.details = data.details;
    throw error;
  }
  return data;
}

export const api = {
  me: () => request('/api/me'),
  updateProfile: (patch) => request('/api/me', { method: 'PATCH', body: patch }),
  changePin: (currentPin, newPin) => request('/api/me/pin', { method: 'POST', body: { currentPin, newPin } }),
  login: (email, pin) => request('/api/auth/login', { method: 'POST', body: { email, pin } }),
  logout: () => request('/api/auth/logout', { method: 'POST' }),
  adjusters: () => request('/api/adjusters'),
  model: () => request('/api/model'),
  claims: (params = {}) => {
    const qs = new URLSearchParams(Object.entries(params).filter(([, v]) => v)).toString();
    return request(`/api/claims${qs ? `?${qs}` : ''}`);
  },
  claim: (id) => request(`/api/claims/${id}`),
  /** Gate check: is this frame a photograph of a vehicle part? */
  validatePhoto: (image) => request('/api/photo/validate', { method: 'POST', body: { image } }),
  createClaim: (claim) => request('/api/claims', { method: 'POST', body: claim }),
  assess: (id, image, view, preview) =>
    request(`/api/claims/${id}/assess`, { method: 'POST', body: { image, view, preview } }),
  decide: (id, decision) => request(`/api/claims/${id}/decisions`, { method: 'POST', body: decision }),
  audit: (params = {}) => {
    const qs = new URLSearchParams(Object.entries(params).filter(([, v]) => v)).toString();
    return request(`/api/audit${qs ? `?${qs}` : ''}`);
  },
  verifyAudit: () => request('/api/audit/verify'),
  metrics: () => request('/api/metrics'),
  health: () => request('/api/health'),
};
