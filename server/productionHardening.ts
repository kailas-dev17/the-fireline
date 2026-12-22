import type { Server } from 'node:http';
import zlib from 'node:zlib';
import type { NextFunction, Request, RequestHandler, Response } from 'express';

/**
 * Evaluates READ_ONLY_PUBLIC_MODE dynamically from process.env so production
 * deployments can enforce strict read-only API access without code changes.
 */
export function isReadOnlyPublicMode(env: NodeJS.ProcessEnv = process.env): boolean {
  return (env.READ_ONLY_PUBLIC_MODE ?? '').trim().toLowerCase() === 'true';
}

const READ_ONLY_ALLOWED_METHODS: ReadonlySet<string> = new Set(['GET', 'HEAD', 'OPTIONS']);

/**
 * Normalizes a request path for case-insensitive and percent-encoding-safe
 * prefix matching against /api/.
 */
export function normalizeRequestPath(rawPath: string): string {
  let decoded = rawPath;
  try {
    decoded = decodeURIComponent(rawPath);
  } catch {
    // Keep raw path if percent-encoding is malformed; still lowercase & collapse slashes
  }
  const collapsed = decoded.replace(/\/{2,}/g, '/');
  return collapsed.toLowerCase();
}

export function isApiRequestPath(rawPath: string): boolean {
  const normalized = normalizeRequestPath(rawPath);
  return normalized === '/api' || normalized.startsWith('/api/');
}

const API_CSP = "default-src 'none'; frame-ancestors 'none'";

const PROD_FRONTEND_CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
  "font-src 'self' https://fonts.gstatic.com data:",
  "img-src 'self' data: blob:",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join('; ');

const DEV_FRONTEND_CSP = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline'",
  "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
  "font-src 'self' https://fonts.gstatic.com data:",
  "img-src 'self' data: blob:",
  "connect-src 'self' ws: wss:",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join('; ');

/**
 * Sets production HTTP security headers without breaking Vite bundles,
 * Google Fonts, React inline style attributes, Canvas rendering, or Blob downloads.
 * - API responses receive a strict default-src 'none' CSP.
 * - Frontend routes receive a tested CSP tailored to dist/index.html & React JSX.
 */
export function createSecurityHeadersMiddleware(
  getIsProd: () => boolean = () => process.env.NODE_ENV === 'production'
): RequestHandler {
  return (req: Request, res: Response, next: NextFunction): void => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('X-Frame-Options', 'DENY');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');

    const csp = isApiRequestPath(req.path)
      ? API_CSP
      : getIsProd()
        ? PROD_FRONTEND_CSP
        : DEV_FRONTEND_CSP;
    res.setHeader('Content-Security-Policy', csp);

    next();
  };
}

/**
 * Strict method-based public API guard.
 * When READ_ONLY_PUBLIC_MODE=true:
 * - Allows only GET, HEAD, and OPTIONS under /api/ (case-insensitive & normalized).
 * - Rejects every other HTTP method (POST, PATCH, PUT, DELETE, etc.) under /api/
 *   with HTTP 403 and exact JSON:
 *     { "error": "Public API is read-only", "code": "READ_ONLY_PUBLIC_MODE" }
 * - Mounted BEFORE express.json() so rejected requests never parse JSON bodies.
 * - Does not interfere with non-API frontend SPA routes.
 * - Preserves normal behavior when READ_ONLY_PUBLIC_MODE is false or absent.
 */
export function createReadOnlyPublicModeMiddleware(
  getEnabled: () => boolean = () => isReadOnlyPublicMode()
): RequestHandler {
  return (req: Request, res: Response, next: NextFunction): void => {
    if (!getEnabled()) {
      next();
      return;
    }

    if (!isApiRequestPath(req.path)) {
      next();
      return;
    }

    if (READ_ONLY_ALLOWED_METHODS.has(req.method.toUpperCase())) {
      next();
      return;
    }

    // RFC 9112 §9.6: signal Connection: close when rejecting before reading the
    // request body so HTTP/1.1 keep-alive clients/proxies never reuse a socket
    // with unread payload bytes (avoids ECONNRESET races).
    res.setHeader('Connection', 'close');
    res.status(403).json({
      error: 'Public API is read-only',
      code: 'READ_ONLY_PUBLIC_MODE',
    });
  };
}

/**
 * Structured JSON 404 handler for unknown /api/* routes so they never fall
 * through to the React SPA index.html catch-all.
 */
export function createApiNotFoundHandler(): RequestHandler {
  return (req: Request, res: Response): void => {
    res.status(404).json({
      ok: false,
      code: 'API_ROUTE_NOT_FOUND',
      error: `Unknown API endpoint: ${req.method.toUpperCase()} ${req.originalUrl}`,
      method: req.method.toUpperCase(),
      path: req.originalUrl,
    });
  };
}

const COMPRESSION_THRESHOLD_BYTES = 1024;
export const MAX_ACCEPT_ENCODING_HEADER_LENGTH = 512;

export function selectCompressionEncoding(
  acceptEncodingHeader: string | undefined
): 'br' | 'gzip' | null {
  if (!acceptEncodingHeader) return null;
  const bounded = acceptEncodingHeader.slice(0, MAX_ACCEPT_ENCODING_HEADER_LENGTH);
  let brQ = 0;
  let gzipQ = 0;

  for (const rawPart of bounded.split(',')) {
    const part = rawPart.trim().toLowerCase();
    if (!part) continue;
    const [token, ...params] = part.split(';').map((s) => s.trim());
    let q = 1;
    for (const p of params) {
      if (p.startsWith('q=')) {
        const parsed = Number(p.slice(2));
        q = Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
      }
    }
    if (token === 'br') brQ = q;
    else if (token === 'gzip') gzipQ = q;
  }

  if (brQ > 0 && brQ >= gzipQ) return 'br';
  if (gzipQ > 0) return 'gzip';
  return null;
}

function isCompressibleContentType(
  contentTypeHeader: number | string | string[] | undefined
): boolean {
  if (!contentTypeHeader) return false;
  const raw = Array.isArray(contentTypeHeader)
    ? contentTypeHeader.join(';')
    : String(contentTypeHeader);
  const mime = raw.split(';')[0].trim().toLowerCase();
  if (!mime) return false;
  if (mime.startsWith('text/')) return true;
  if (
    mime === 'application/json' ||
    mime.endsWith('+json') ||
    mime === 'application/javascript' ||
    mime === 'application/xml' ||
    mime.endsWith('+xml') ||
    mime === 'image/svg+xml'
  ) {
    return true;
  }
  return false;
}

/**
 * RFC 9110 §8.8.3: Transforming response representation bytes (Content-Encoding)
 * invalidates a strong ETag. Convert strong validators ("...") to weak (W/"...").
 */
function weakenStrongEtagIfNeeded(res: Response): void {
  const etag = res.getHeader('ETag');
  if (typeof etag === 'string') {
    const trimmed = etag.trim();
    if (trimmed.length > 0 && !trimmed.startsWith('W/') && !trimmed.startsWith('w/')) {
      res.setHeader('ETag', `W/${trimmed}`);
    }
  }
}

function toBuffer(chunk: unknown, encoding?: BufferEncoding): Buffer {
  if (Buffer.isBuffer(chunk)) return chunk;
  if (chunk instanceof Uint8Array) {
    return Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  }
  if (typeof chunk === 'string') return Buffer.from(chunk, encoding ?? 'utf8');
  return Buffer.from(String(chunk), 'utf8');
}

/**
 * Lightweight, zero-dependency HTTP response compression middleware using Node's
 * built-in node:zlib (Brotli / Gzip).
 * - Compresses JSON, HTML, JS, CSS, text, SVG payloads >= 1 KB when client supports br/gzip.
 * - Sets Vary: Accept-Encoding on compressible responses even when client omits Accept-Encoding.
 * - Excludes HEAD, <200, 204, 206 Partial Content, 304, Content-Range, no-transform,
 *   already-encoded responses, binary formats, and payloads below threshold.
 * - Converts strong ETags to weak validators (W/...) before applying Content-Encoding.
 * - Caps Accept-Encoding parsing at 512 chars and destroys zlib streams on client disconnect.
 */
export function createResponseCompressionMiddleware(
  thresholdBytes = COMPRESSION_THRESHOLD_BYTES
): RequestHandler {
  return (req: Request, res: Response, next: NextFunction): void => {
    if (req.method === 'HEAD') {
      next();
      return;
    }

    const encoding = selectCompressionEncoding(req.headers['accept-encoding']);
    const origWrite = res.write.bind(res) as (...args: unknown[]) => boolean;
    const origEnd = res.end.bind(res) as (...args: unknown[]) => Response;

    let decided = false;
    let compressing = false;
    let compressor: zlib.BrotliCompress | zlib.Gzip | null = null;
    let clientClosed = false;

    const cleanupCompressor = (): void => {
      clientClosed = true;
      if (compressor) {
        const active = compressor;
        compressor = null;
        if (!active.destroyed) {
          active.destroy();
        }
      }
    };

    res.once('close', () => {
      if (!res.writableEnded) {
        cleanupCompressor();
      }
    });

    const isEligibleRepresentation = (): boolean => {
      if (
        res.statusCode < 200 ||
        res.statusCode === 204 ||
        res.statusCode === 206 ||
        res.statusCode === 304
      ) {
        return false;
      }
      if (res.getHeader('Content-Range') !== undefined) return false;
      if (res.getHeader('Content-Encoding') !== undefined) return false;
      const cacheControl = String(res.getHeader('Cache-Control') ?? '').toLowerCase();
      if (cacheControl.includes('no-transform')) return false;
      if (!isCompressibleContentType(res.getHeader('Content-Type'))) return false;
      return true;
    };

    const shouldCompress = (knownSize?: number): boolean => {
      if (!isEligibleRepresentation()) return false;

      // Always advertise Vary: Accept-Encoding on eligible compressible content types
      // even when the client sent no Accept-Encoding header (prevents proxy cache mismatch).
      if (!res.headersSent) {
        res.vary('Accept-Encoding');
      }

      if (!encoding) return false;

      const headerLenRaw = res.getHeader('Content-Length');
      const headerLen =
        typeof headerLenRaw === 'number'
          ? headerLenRaw
          : typeof headerLenRaw === 'string' && /^\d+$/.test(headerLenRaw)
            ? Number(headerLenRaw)
            : undefined;
      const effectiveSize = knownSize ?? headerLen;
      if (effectiveSize !== undefined && effectiveSize < thresholdBytes) {
        return false;
      }
      return true;
    };

    const startStreamCompressor = (): void => {
      if (!encoding) return;
      if (!res.headersSent) {
        res.removeHeader('Content-Length');
        weakenStrongEtagIfNeeded(res);
        res.setHeader('Content-Encoding', encoding);
      }

      const stream =
        encoding === 'br'
          ? zlib.createBrotliCompress({
              params: {
                [zlib.constants.BROTLI_PARAM_QUALITY]: 4,
              },
            })
          : zlib.createGzip({ level: 6 });

      compressor = stream;
      let waitingForSocketDrain = false;

      stream.on('drain', () => {
        if (!waitingForSocketDrain && !clientClosed && !res.writableEnded) {
          res.emit('drain');
        }
      });

      stream.on('data', (compressedChunk: Buffer) => {
        if (clientClosed || res.writableEnded) {
          cleanupCompressor();
          return;
        }
        const ok = origWrite(compressedChunk);
        if (!ok && !stream.destroyed) {
          waitingForSocketDrain = true;
          stream.pause();
          res.once('drain', () => {
            waitingForSocketDrain = false;
            if (!clientClosed && !stream.destroyed) {
              stream.resume();
            }
          });
        }
      });

      stream.on('end', () => {
        compressor = null;
        if (!clientClosed && !res.writableEnded) {
          origEnd();
        }
      });

      stream.on('error', () => {
        compressor = null;
        if (!clientClosed && !res.writableEnded) {
          origEnd();
        }
      });

      compressing = true;
    };

    res.write = ((
      chunk: unknown,
      encOrCb?: BufferEncoding | ((err?: Error | null) => void),
      cb?: (err?: Error | null) => void
    ): boolean => {
      if (!decided) {
        decided = true;
        if (shouldCompress(undefined)) {
          startStreamCompressor();
        }
      }

      if (compressing && compressor) {
        if (clientClosed || compressor.destroyed) return false;
        const bufEncoding = typeof encOrCb === 'string' ? encOrCb : undefined;
        const callback = typeof encOrCb === 'function' ? encOrCb : cb;
        const buf = toBuffer(chunk, bufEncoding);
        return callback ? compressor.write(buf, callback) : compressor.write(buf);
      }

      return origWrite(chunk, encOrCb, cb);
    }) as typeof res.write;

    res.end = ((
      chunk?: unknown,
      encOrCb?: BufferEncoding | (() => void),
      cb?: () => void
    ): Response => {
      const hasChunk = chunk !== undefined && chunk !== null && typeof chunk !== 'function';
      const bufEncoding = typeof encOrCb === 'string' ? encOrCb : undefined;
      const callback =
        typeof chunk === 'function'
          ? (chunk as () => void)
          : typeof encOrCb === 'function'
            ? encOrCb
            : cb;

      if (!decided) {
        decided = true;
        if (!hasChunk) {
          // Still evaluate Vary for eligible empty responses if needed
          if (isEligibleRepresentation() && !res.headersSent) {
            res.vary('Accept-Encoding');
          }
          return origEnd(chunk, encOrCb, cb);
        }

        const buf = toBuffer(chunk, bufEncoding);
        if (!shouldCompress(buf.byteLength) || !encoding) {
          return origEnd(buf, callback);
        }

        const compressDone = (err: Error | null, compressed: Buffer): void => {
          if (clientClosed || res.writableEnded) {
            return;
          }
          if (err || compressed.byteLength >= buf.byteLength) {
            if (!res.headersSent) {
              res.removeHeader('Content-Encoding');
              res.setHeader('Content-Length', buf.byteLength);
            }
            origEnd(buf, callback);
            return;
          }
          if (!res.headersSent) {
            weakenStrongEtagIfNeeded(res);
            res.setHeader('Content-Encoding', encoding);
            res.setHeader('Content-Length', compressed.byteLength);
          }
          origEnd(compressed, callback);
        };

        if (encoding === 'br') {
          zlib.brotliCompress(
            buf,
            { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 4 } },
            compressDone
          );
        } else {
          zlib.gzip(buf, { level: 6 }, compressDone);
        }
        return res;
      }

      if (compressing && compressor) {
        if (callback) {
          res.once('finish', callback);
        }
        if (hasChunk) {
          compressor.end(toBuffer(chunk, bufEncoding));
        } else {
          compressor.end();
        }
        return res;
      }

      return origEnd(chunk, encOrCb, cb);
    }) as typeof res.end;

    next();
  };
}

export interface ShutdownLifecycleState {
  isShuttingDown: () => boolean;
  setShuttingDown: (server: Server) => void;
  resetForTests: () => void;
  middleware: RequestHandler;
}

/**
 * Tracks active responses and enforces HTTP 503 + Connection: close as soon as
 * graceful shutdown begins, preventing new requests on existing keep-alive
 * sockets from spawning workers and immediately closing keep-alive sockets
 * when in-flight responses finish.
 */
export function createShutdownLifecycleGuard(): ShutdownLifecycleState {
  let shuttingDown = false;
  let boundServer: Server | null = null;
  const activeResponses = new Set<Response>();

  const middleware: RequestHandler = (_req: Request, res: Response, next: NextFunction): void => {
    if (shuttingDown) {
      res.setHeader('Connection', 'close');
      res.status(503).json({
        ok: false,
        code: 'SERVER_SHUTTING_DOWN',
        error: 'Server is shutting down and not accepting new requests.',
      });
      return;
    }

    activeResponses.add(res);
    const cleanup = (): void => {
      activeResponses.delete(res);
      if (shuttingDown) {
        // Immediately close now-idle keep-alive sockets so server.close() finishes without waiting for grace timeout
        boundServer?.closeIdleConnections?.();
      }
    };
    res.once('finish', cleanup);
    res.once('close', cleanup);

    next();
  };

  return {
    isShuttingDown: () => shuttingDown,
    setShuttingDown: (server: Server) => {
      shuttingDown = true;
      boundServer = server;
      for (const activeRes of activeResponses) {
        if (!activeRes.headersSent && !activeRes.writableEnded) {
          activeRes.setHeader('Connection', 'close');
        }
      }
    },
    resetForTests: () => {
      shuttingDown = false;
      boundServer = null;
      activeResponses.clear();
    },
    middleware,
  };
}

export interface GracefulShutdownResource {
  name: string;
  dispose: () => Promise<void> | void;
}

export interface GracefulShutdownOptions {
  server: Server;
  /** Independent workers/resources disposed concurrently with bounded timeout. */
  resources: readonly GracefulShutdownResource[];
  /** Optional dependent resources disposed sequentially after concurrent resources finish. */
  postResources?: readonly GracefulShutdownResource[];
  /** Optional lifecycle guard toggled immediately on signal receipt. */
  lifecycleGuard?: Pick<ShutdownLifecycleState, 'setShuttingDown'>;
  gracePeriodMs?: number;
  disposalTimeoutMs?: number;
  logger?: Pick<Console, 'log' | 'warn' | 'error'>;
  onComplete?: (exitCode: number) => void;
}

export interface GracefulShutdownController {
  shutdown: (signal: string) => Promise<number>;
  isShuttingDown: () => boolean;
}

async function disposeWithTimeout(
  resource: GracefulShutdownResource,
  timeoutMs: number
): Promise<{ name: string; ok: boolean; timedOut: boolean; error?: unknown }> {
  let timer: NodeJS.Timeout | null = null;
  try {
    const result = await Promise.race([
      Promise.resolve()
        .then(() => resource.dispose())
        .then(() => ({ timedOut: false as const })),
      new Promise<{ timedOut: true }>((resolve) => {
        timer = setTimeout(() => resolve({ timedOut: true }), timeoutMs);
      }),
    ]);

    if (result.timedOut) {
      return {
        name: resource.name,
        ok: false,
        timedOut: true,
        error: new Error(`Disposal of ${resource.name} timed out after ${timeoutMs} ms.`),
      };
    }
    return { name: resource.name, ok: true, timedOut: false };
  } catch (err) {
    return { name: resource.name, ok: false, timedOut: false, error: err };
  } finally {
    if (timer) {
      clearTimeout(timer);
    }
  }
}

/**
 * Coordinates safe SIGTERM/SIGINT shutdown for Cloud Run & local development:
 * 1. Deduplicates repeated shutdown signals.
 * 2. Marks lifecycle guard shutting down (rejects new keep-alive requests with 503 + Connection: close).
 * 3. Stops accepting new connections via server.close() and closes idle keep-alive sockets.
 * 4. Waits for in-flight HTTP requests to drain up to gracePeriodMs (default 8,000 ms,
 *    safely inside Cloud Run's 10 s SIGTERM->SIGKILL window).
 * 5. Disposes independent workers concurrently via Promise.allSettled with a bounded
 *    disposalTimeoutMs (default 1,500 ms) so one hung worker cannot block the rest.
 */
export function createGracefulShutdownController(
  options: GracefulShutdownOptions
): GracefulShutdownController {
  const gracePeriodMs = Math.max(150, options.gracePeriodMs ?? 8_000);
  const disposalTimeoutMs = Math.max(150, options.disposalTimeoutMs ?? 1_500);
  const logger = options.logger ?? console;
  const onComplete = options.onComplete ?? ((code: number) => process.exit(code));

  let activePromise: Promise<number> | null = null;

  const shutdown = (signal: string): Promise<number> => {
    if (activePromise) {
      return activePromise;
    }

    activePromise = (async () => {
      logger.log(
        `[shutdown] Received ${signal}. Stopping new connections and draining in-flight requests...`
      );
      options.lifecycleGuard?.setShuttingDown(options.server);

      let forcedByDeadline = false;
      let exitCode = 0;

      const closePromise = new Promise<void>((resolve) => {
        options.server.close((err) => {
          if (err && (err as NodeJS.ErrnoException).code !== 'ERR_SERVER_NOT_RUNNING') {
            logger.error('[shutdown] HTTP server close error:', err);
            exitCode = 1;
          }
          resolve();
        });
        options.server.closeIdleConnections?.();
      });

      let deadlineTimer: NodeJS.Timeout | null = null;
      const deadlinePromise = new Promise<void>((resolve) => {
        deadlineTimer = setTimeout(() => {
          forcedByDeadline = true;
          logger.warn(
            `[shutdown] Grace period (${gracePeriodMs} ms) expired with in-flight requests still open; forcing teardown.`
          );
          options.server.closeAllConnections?.();
          resolve();
        }, gracePeriodMs);
      });

      await Promise.race([closePromise, deadlinePromise]);
      if (deadlineTimer) {
        clearTimeout(deadlineTimer);
      }

      if (!forcedByDeadline) {
        logger.log('[shutdown] In-flight HTTP requests drained cleanly. Disposing workers...');
      }

      const settled = await Promise.allSettled(
        options.resources.map((resource) => disposeWithTimeout(resource, disposalTimeoutMs))
      );

      for (const outcome of settled) {
        if (outcome.status === 'fulfilled') {
          if (outcome.value.ok) {
            logger.log(`[shutdown] Disposed ${outcome.value.name}.`);
          } else if (outcome.value.timedOut) {
            logger.warn(`[shutdown] ${String(outcome.value.error)}`);
            exitCode = 1;
          } else {
            logger.error(`[shutdown] Failed to dispose ${outcome.value.name}:`, outcome.value.error);
            exitCode = 1;
          }
        } else {
          logger.error('[shutdown] Unexpected disposal rejection:', outcome.reason);
          exitCode = 1;
        }
      }

      if (options.postResources && options.postResources.length > 0) {
        for (const postRes of options.postResources) {
          const outcome = await disposeWithTimeout(postRes, disposalTimeoutMs);
          if (outcome.ok) {
            logger.log(`[shutdown] Disposed ${outcome.name}.`);
          } else {
            logger.error(`[shutdown] Failed to dispose ${outcome.name}:`, outcome.error);
            exitCode = 1;
          }
        }
      }

      if (forcedByDeadline) {
        options.server.closeAllConnections?.();
      }

      onComplete(exitCode);
      return exitCode;
    })();

    return activePromise;
  };

  return {
    shutdown,
    isShuttingDown: () => activePromise !== null,
  };
}
