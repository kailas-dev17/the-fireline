import app from '../server.ts';

// Fail-closed read-only public API default on Vercel deployments unless
// explicitly overridden via Vercel project environment variables.
if (process.env.VERCEL === '1' && process.env.READ_ONLY_PUBLIC_MODE === undefined) {
  process.env.READ_ONLY_PUBLIC_MODE = 'true';
}

export default app;
