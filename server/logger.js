/**
 * Structured logging (JSON lines).
 *
 * Every line is a single JSON object so the platform can ship logs to Loki/CloudWatch
 * and filter on `claimId`, `assessmentId`, `route` or `latencyMs` without regex parsing.
 * Request logs carry a correlation id that is echoed in the `x-request-id` response header.
 */

import crypto from 'node:crypto';

const LEVELS = { debug: 10, info: 20, warn: 30, error: 40 };

export function createLogger({ level = process.env.LOG_LEVEL || 'info', base = {} } = {}) {
  const threshold = LEVELS[level] ?? LEVELS.info;
  const sink = (entry) => {
    const line = JSON.stringify(entry);
    if (entry.level === 'error') process.stderr.write(`${line}\n`);
    else process.stdout.write(`${line}\n`);
  };
  const emit = (lvl, msg, fields = {}) => {
    if ((LEVELS[lvl] ?? 0) < threshold) return;
    sink({ ts: new Date().toISOString(), level: lvl, msg, service: 'insureclaim-vision', ...base, ...fields });
  };
  return {
    debug: (msg, fields) => emit('debug', msg, fields),
    info: (msg, fields) => emit('info', msg, fields),
    warn: (msg, fields) => emit('warn', msg, fields),
    error: (msg, fields) => emit('error', msg, fields),
    child: (fields) => createLogger({ level, base: { ...base, ...fields } }),
  };
}

/** Express middleware: correlation id + access log with latency. */
export function requestLogger(logger) {
  return (req, res, next) => {
    const id = req.get('x-request-id') || crypto.randomUUID();
    req.id = id;
    res.set('x-request-id', id);
    const started = process.hrtime.bigint();
    res.on('finish', () => {
      const latencyMs = Number(process.hrtime.bigint() - started) / 1e6;
      logger.info('http_request', {
        requestId: id,
        method: req.method,
        path: req.originalUrl.split('?')[0],
        status: res.statusCode,
        latencyMs: Number(latencyMs.toFixed(1)),
        userId: req.user?.id || null,
        claimId: req.params?.id || null,
      });
    });
    next();
  };
}
