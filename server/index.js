/**
 * Server entry point.
 *
 * One process serves both the JSON API and the built React bundle, so the platform
 * deploys as a single container: `npm run build && npm start`.
 */

import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { createApi } from './api.js';
import { createStore } from './store.js';
import { createLogger } from './logger.js';
import { seedDemoData } from './seed.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..');
const distDir = path.join(root, 'dist');

export async function createServer({ seed = process.env.SEED_DEMO !== 'false' } = {}) {
  const logger = createLogger({ level: process.env.LOG_LEVEL || 'info' });
  const store = await createStore({ logger });
  if (seed) await seedDemoData(store, logger);

  const app = createApi({ store, logger });

  // Static bundle + SPA fallback (API routes are registered first).
  if (fs.existsSync(distDir)) {
    app.use(
      express.static(distDir, {
        maxAge: '1h',
        setHeaders: (res, filePath) => {
          if (filePath.endsWith('.html')) res.setHeader('cache-control', 'no-cache');
        },
      })
    );
    app.get(/^(?!\/api\/).*/, (_req, res) => {
      res.setHeader('cache-control', 'no-cache');
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    app.get('/', (_req, res) => {
      res.type('text/plain').send('InsureClaim Vision API is running. Build the client with `npm run build`.');
    });
  }

  return { app, store, logger };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const port = Number(process.env.PORT) || 3000;
  const { app, logger } = await createServer();
  const server = app.listen(port, '0.0.0.0', () => {
    logger.info('server_listening', { port, node: process.version, env: process.env.NODE_ENV || 'development' });
    console.log(`InsureClaim Vision listening on http://0.0.0.0:${port}`);
  });

  const shutdown = (signal) => {
    logger.info('server_shutdown', { signal });
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(0), 8000).unref();
  };
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
}
