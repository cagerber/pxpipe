/**
 * HTTP/2 + HTTP/1.1 MITM server for Cursor's Connect-RPC hosts
 * (`api2.cursor.sh`, `agentn.global.api5.cursor.sh`, `*.api5.cursor.sh`).
 *
 * Why a dedicated server alongside warp's HTTP/1.1 `mitmServer`:
 *  - `mitmServer` forces `ALPNProtocols: ['http/1.1']`, which breaks Cursor's
 *    HTTP/2 Connect-RPC streams with `tlsv1 alert no application protocol`
 *    (ALPN 120).
 *  - `http2.createSecureServer({ SNICallback, allowHTTP1: true })` negotiates
 *    `h2` for Connect-RPC streams (firing `'stream'`) AND seamlessly handles
 *    HTTP/1.1 control-plane calls on `api2.cursor.sh` (firing `'request'`).
 *  - Non-`/agent.v1.AgentService/Run` HTTP/2 streams are proxied verbatim over
 *    pooled upstream HTTP/2 sessions (zero mutation, zero dashboard noise).
 *  - `/agent.v1.AgentService/Run` streams are intercepted bidirectionally via
 *    {@link CursorAgentSession}, rendering bulky `grok-4.7` context into
 *    `<= 1024x1024` `jetbrains-mono-10` PNGs and posting turn telemetry to the
 *    running pxpipe daemon on loopback.
 */

import { request as httpRequest, type IncomingMessage, type ServerResponse } from 'node:http';
import {
  connect as http2Connect,
  createSecureServer,
  type ClientHttp2Session,
  type Http2SecureServer,
  type IncomingHttpHeaders as H2IncomingHeaders,
  type OutgoingHttpHeaders as H2OutgoingHeaders,
  type SecureClientSessionOptions,
  type ServerHttp2Stream,
} from 'node:http2';
import type { TLSSocket } from 'node:tls';
import { gunzipSync, gzipSync } from 'node:zlib';

import {
  CONNECT_FLAG_COMPRESSED,
  CONNECT_FLAG_END_STREAM,
  CURSOR_AGENT_RUN_PATH,
  ConnectFrameParser,
  CursorAgentSession,
  encodeConnectFrame,
  type KvRewriteCacheEntry,
} from '../core/cursor-agent.js';
import { bytesToBase64 } from '../core/png.js';
import type { ProxyEvent } from '../core/proxy.js';
import { getAllowedModelBases } from '../core/applicability.js';
import type { CertificateAuthority } from './ca.js';

/** Strip optional `:port` from a hostname or authority string. */
function bareHostname(hostPort: string): string {
  const lower = hostPort.trim().toLowerCase();
  if (lower.startsWith('[')) {
    const end = lower.indexOf(']');
    return end >= 0 ? lower.slice(1, end) : lower;
  }
  const idx = lower.lastIndexOf(':');
  return idx >= 0 ? lower.slice(0, idx) : lower;
}

/**
 * Hosts that speak HTTP/2 Connect-RPC for Cursor CLI inference / control plane.
 */
const DEBUG = /^(1|true|yes|on)$/i.test(process.env.PXPIPE_CURSOR_DEBUG ?? '');
const dbg = (...a: unknown[]): void => {
  if (DEBUG) console.error('[pxpipe cursor-h2]', ...a);
};

export function isCursorH2Host(hostPort: string): boolean {
  const host = bareHostname(hostPort);
  return host === 'api2.cursor.sh' || host === 'api5.cursor.sh' || host.endsWith('.api5.cursor.sh');
}

const H2_HOP_HEADERS = new Set([
  'connection',
  'keep-alive',
  'proxy-connection',
  'transfer-encoding',
  'upgrade',
  'host',
]);

function filterH2RequestHeaders(
  incoming: H2IncomingHeaders,
  authority: string,
): H2OutgoingHeaders {
  const out: H2OutgoingHeaders = {
    ':method': String(incoming[':method'] ?? 'POST'),
    ':path': String(incoming[':path'] ?? '/'),
    ':scheme': 'https',
    ':authority': authority,
  };
  for (const [k, v] of Object.entries(incoming)) {
    if (v === undefined) continue;
    const lower = k.toLowerCase();
    if (lower.startsWith(':') || H2_HOP_HEADERS.has(lower)) continue;
    out[lower] = v;
  }
  return out;
}

function filterH2ResponseHeaders(incoming: H2IncomingHeaders): H2OutgoingHeaders {
  const out: H2OutgoingHeaders = {};
  for (const [k, v] of Object.entries(incoming)) {
    if (v === undefined) continue;
    const lower = k.toLowerCase();
    if (lower === ':status') {
      out[':status'] = v;
      continue;
    }
    if (lower.startsWith(':') || H2_HOP_HEADERS.has(lower)) continue;
    out[lower] = v;
  }
  if (out[':status'] === undefined) out[':status'] = 200;
  return out;
}

function filterTrailers(incoming: H2IncomingHeaders): H2OutgoingHeaders {
  const out: H2OutgoingHeaders = {};
  for (const [k, v] of Object.entries(incoming)) {
    if (v === undefined) continue;
    const lower = k.toLowerCase();
    if (lower.startsWith(':') || H2_HOP_HEADERS.has(lower)) continue;
    out[lower] = v;
  }
  return out;
}

/** Serialized wire form of ProxyEvent posted from warp → running pxpipe daemon. */
export interface SerializedCursorEvent {
  event: Omit<ProxyEvent, 'info'> & {
    info?: Omit<NonNullable<ProxyEvent['info']>, 'firstImagePng' | 'imagePngs'> & {
      imagePngsBase64?: string[];
    };
  };
}

export function serializeCursorEvent(ev: ProxyEvent): SerializedCursorEvent {
  if (!ev.info) return { event: { ...ev, info: undefined } };
  const { firstImagePng: _first, imagePngs, ...restInfo } = ev.info;
  return {
    event: {
      ...ev,
      info: {
        ...restInfo,
        imagePngsBase64: imagePngs?.map((p) => bytesToBase64(p)),
      },
    },
  };
}

export interface CursorH2ServerOptions {
  ca: CertificateAuthority;
  /** Handler for HTTP/1.1 requests negotiated over `allowHTTP1: true`. */
  onHttp1Request?: (req: IncomingMessage, res: ServerResponse) => void;
  /** Local pxpipe daemon port for live compression toggle + telemetry ingest. */
  pxpipePort?: number;
  /** Optional callback fired on every completed `/agent.v1.AgentService/Run` turn. */
  onTurnEvent?: (event: ProxyEvent) => void;
  /** First-seen banner hook matching warp's `onDivert`. */
  onDivert?: (host: string, path: string, target: string) => void;
  /** Explicit override for compression enabled (otherwise env + daemon toggle). */
  enabled?: boolean;
  /** Test override for the model scope; otherwise the daemon's live selection. */
  modelBases?: readonly string[];
  /** Threshold overrides (primarily for tests). */
  minChars?: number;
  userMsgMinChars?: number;
  /** Test hook: redirect upstream H2 dials to a mock authority (`host:port`). */
  upstreamAuthorityOverride?: string;
  /** Test hook: extra TLS options passed to `http2.connect` (e.g. `rejectUnauthorized: false`). */
  upstreamConnectOptions?: SecureClientSessionOptions;
}

export interface CursorH2Server {
  readonly server: Http2SecureServer;
  /** Close pooled upstream HTTP/2 sessions cleanly. */
  closeUpstreams: () => void;
}

export function createCursorH2Server(options: CursorH2ServerOptions): CursorH2Server {
  const {
    ca,
    onHttp1Request,
    pxpipePort,
    onTurnEvent,
    onDivert,
    upstreamAuthorityOverride,
    upstreamConnectOptions,
  } = options;

  const envDisabled = /^(1|true|yes|on)$/i.test(process.env.PXPIPE_DISABLE ?? '');

  // Shared across turns within this warp lifetime so repeated KV blob pulls stay byte-identical.
  const kvRewriteCache = new Map<string, KvRewriteCacheEntry>();
  const upstreamPool = new Map<string, ClientHttp2Session>();
  const announced = new Set<string>();

  // What the user has selected right now. Short TTL so a dashboard change
  // applies from the next turn.
  type Selection = { enabled: boolean; models: readonly string[] };
  const OFF: Selection = { enabled: false, models: [] };
  let cached: { selection: Selection; expiresAt: number } | undefined;
  const currentSelection = async (): Promise<Selection> => {
    if (envDisabled || options.enabled === false) return OFF;
    // No daemon to ask: use this process's own PXPIPE_MODELS / default scope.
    if (options.modelBases || !pxpipePort) {
      return { enabled: true, models: options.modelBases ?? getAllowedModelBases() };
    }
    const now = Date.now();
    if (cached && cached.expiresAt > now) return cached.selection;
    // If the daemon cannot say what is selected, send the original through.
    const selection = await new Promise<Selection>((resolve) => {
      const req = httpRequest(
        {
          hostname: '127.0.0.1',
          port: pxpipePort,
          path: '/_internal/cursor-config',
          method: 'GET',
          timeout: 150,
        },
        (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.on('end', () => {
            try {
              const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
                enabled?: boolean;
                models?: unknown;
              };
              const models = Array.isArray(parsed.models)
                ? parsed.models.filter((m): m is string => typeof m === 'string')
                : [];
              resolve({ enabled: parsed.enabled === true, models });
            } catch {
              resolve(OFF);
            }
          });
        },
      );
      req.on('error', () => resolve(OFF));
      req.on('timeout', () => {
        req.destroy();
        resolve(OFF);
      });
      req.end();
    });
    cached = { selection, expiresAt: now + 2000 };
    return selection;
  };

  const postEventToDaemon = (ev: ProxyEvent): void => {
    if (!pxpipePort) return;
    const body = Buffer.from(JSON.stringify(serializeCursorEvent(ev)), 'utf8');
    const req = httpRequest({
      hostname: '127.0.0.1',
      port: pxpipePort,
      path: '/_internal/cursor-event',
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'content-length': String(body.byteLength),
      },
      timeout: 2000,
    });
    req.on('error', () => {
      // Best-effort telemetry: never disrupt the live cursor-agent stream.
    });
    req.on('timeout', () => req.destroy());
    req.end(body);
  };

  const getUpstreamSession = (authority: string): ClientHttp2Session => {
    const dialTarget = upstreamAuthorityOverride ?? authority;
    const existing = upstreamPool.get(dialTarget);
    if (existing && !existing.closed && !existing.destroyed) return existing;

    const session = http2Connect(`https://${dialTarget}`, {
      ...upstreamConnectOptions,
      servername: upstreamConnectOptions?.servername ?? bareHostname(authority),
    });
    const evict = () => {
      if (upstreamPool.get(dialTarget) === session) upstreamPool.delete(dialTarget);
    };
    session.on('close', evict);
    session.on('goaway', evict);
    session.on('error', () => {
      evict();
      try {
        session.destroy();
      } catch {
        /* ignore */
      }
    });
    upstreamPool.set(dialTarget, session);
    return session;
  };

  const proxyH2Stream = (
    downstream: ServerHttp2Stream,
    headers: H2IncomingHeaders,
  ): void => {
    const tlsSock = downstream.session?.socket as TLSSocket | undefined;
    const sni = tlsSock?.servername || '';
    const authority = String(headers[':authority'] || sni || 'api2.cursor.sh');
    const path = String(headers[':path'] || '/');
    dbg('stream', authority, path);
    const isAgentRun = path === CURSOR_AGENT_RUN_PATH || path.startsWith(`${CURSOR_AGENT_RUN_PATH}?`);

    const upHeaders = filterH2RequestHeaders(headers, authority);
    const upSession = getUpstreamSession(authority);
    const upstream = upSession.request(upHeaders, { waitForTrailers: true });

    let pendingTrailers: H2OutgoingHeaders | undefined;
    let trailersSent = false;
    let downstreamResponded = false;
    let status = 200;
    const startedAt = performance.now();
    let firstByteMs: number | undefined;
    let eventEmitted = false;

    const trySendTrailers = () => {
      if (trailersSent || !pendingTrailers || downstream.closed || downstream.destroyed) return;
      trailersSent = true;
      try {
        downstream.sendTrailers(pendingTrailers);
      } catch {
        /* stream already finished */
      }
    };

    downstream.on('wantTrailers', trySendTrailers);

    upstream.on('response', (respHeaders) => {
      dbg('upstream response', path, respHeaders[':status']);
      firstByteMs = performance.now() - startedAt;
      status = Number(respHeaders[':status'] ?? 200);
      if (downstream.closed || downstream.destroyed) return;
      downstreamResponded = true;
      try {
        downstream.respond(filterH2ResponseHeaders(respHeaders), { waitForTrailers: true });
      } catch {
        upstream.destroy();
      }
    });

    upstream.on('trailers', (trailers) => {
      const filtered = filterTrailers(trailers);
      if (Object.keys(filtered).length > 0) {
        pendingTrailers = filtered;
        trySendTrailers();
      }
    });

    const tearDown = (err?: Error) => {
      if (!upstream.closed && !upstream.destroyed) {
        try {
          upstream.close();
        } catch {
          upstream.destroy();
        }
      }
      if (!downstream.closed && !downstream.destroyed) {
        if (!downstreamResponded) {
          try {
            downstream.respond({ ':status': 502, 'content-type': 'text/plain' });
            downstream.end(`pxpipe warp h2: upstream error: ${err?.message ?? 'closed'}`);
            return;
          } catch {
            /* fall through */
          }
        }
        downstream.destroy(err);
      }
    };

    upstream.on('error', (err) => {
      dbg('upstream error', path, err.message);
      tearDown(err);
    });
    downstream.on('error', () => {
      if (!upstream.closed && !upstream.destroyed) upstream.destroy();
    });
    downstream.on('aborted', () => {
      if (!upstream.closed && !upstream.destroyed) upstream.destroy();
    });

    // Non-Run RPCs (GetUsableModels, NameAgent, Analytics, etc.) pipe verbatim.
    if (!isAgentRun) {
      downstream.pipe(upstream);
      upstream.pipe(downstream);
      return;
    }

    const announceKey = `${bareHostname(authority)}${CURSOR_AGENT_RUN_PATH}`;
    if (!announced.has(announceKey)) {
      announced.add(announceKey);
      onDivert?.(authority, CURSOR_AGENT_RUN_PATH, 'h2-cursor-agent');
    }

    const session = new CursorAgentSession({
      enabled: true,
      minChars: options.minChars,
      userMsgMinChars: options.userMsgMinChars,
      kvRewriteCache,
      host: bareHostname(authority),
    });

    const emitOnce = () => {
      if (eventEmitted) return;
      eventEmitted = true;
      if (!session.model && !session.usage && session.imageCount === 0) return;
      const ev = session.toProxyEvent(status, performance.now() - startedAt, firstByteMs);
      onTurnEvent?.(ev);
      postEventToDaemon(ev);
    };

    // ---- Client -> Upstream (ordered async Connect-RPC frame transform) ----
    // Attach listeners synchronously on tick 0 so no early frame is ever lost;
    // seed txChain with the cached daemon toggle check before frame 1 runs.
    const txParser = new ConnectFrameParser();
    let txChain: Promise<void> = currentSelection()
      .then(({ enabled, models }) => {
        session.setEnabled(enabled);
        session.setModelBases(models);
      })
      .catch(() => {
        /* fail open */
      });

    const enqueueTx = (fn: () => Promise<void>) => {
      txChain = txChain.then(fn).catch(() => {
        /* fail open */
      });
    };

    downstream.on('data', (chunk: Buffer) => {
      dbg('client data', chunk.byteLength);
      const frames = txParser.push(chunk);
      if (frames.length === 0) return;
      enqueueTx(async () => {
        for (const frame of frames) {
          if (upstream.closed || upstream.destroyed) return;
          if ((frame.flags & CONNECT_FLAG_END_STREAM) !== 0) {
            upstream.write(encodeConnectFrame(frame.payload, frame.flags));
            continue;
          }
          const wasGzip = (frame.flags & CONNECT_FLAG_COMPRESSED) !== 0;
          let raw = frame.payload;
          if (wasGzip) {
            try {
              raw = gunzipSync(frame.payload);
            } catch {
              upstream.write(encodeConnectFrame(frame.payload, frame.flags));
              continue;
            }
          }
          const { payload: nextPayload, modified } = await session.transformClientMessage(raw);
          if (!modified) {
            upstream.write(encodeConnectFrame(frame.payload, frame.flags));
          } else if (wasGzip) {
            upstream.write(encodeConnectFrame(gzipSync(nextPayload), frame.flags));
          } else {
            upstream.write(encodeConnectFrame(nextPayload, frame.flags));
          }
        }
      });
    });

    downstream.on('end', () => {
      enqueueTx(async () => {
        if (upstream.closed || upstream.destroyed) return;
        const leftover = txParser.drainPending();
        if (leftover.byteLength > 0) upstream.write(leftover);
        upstream.end();
      });
    });

    // ---- Upstream -> Client (zero-latency pass-through + out-of-band observe) ----
    const rxParser = new ConnectFrameParser();
    upstream.on('data', (chunk: Buffer) => {
      if (!downstream.closed && !downstream.destroyed) {
        downstream.write(chunk);
      }
      const frames = rxParser.push(chunk);
      for (const frame of frames) {
        let raw = frame.payload;
        if ((frame.flags & CONNECT_FLAG_COMPRESSED) !== 0) {
          try {
            raw = gunzipSync(frame.payload);
          } catch {
            continue;
          }
        }
        if ((frame.flags & CONNECT_FLAG_END_STREAM) !== 0) {
          session.observeEndStreamTrailer(raw);
        } else {
          session.observeServerMessage(raw);
        }
      }
    });

    upstream.on('end', () => {
      emitOnce();
      if (!downstream.closed && !downstream.destroyed) {
        downstream.end();
      }
    });

    upstream.on('close', () => {
      emitOnce();
    });
  };

  const server = createSecureServer({
    SNICallback: (name, cb) => {
      try {
        cb(null, ca.secureContextFor(name || 'api2.cursor.sh'));
      } catch (err) {
        cb(err as Error);
      }
    },
    allowHTTP1: true,
  });

  server.on('stream', (stream, headers) => {
    try {
      proxyH2Stream(stream as ServerHttp2Stream, headers);
    } catch (err) {
      if (!stream.closed && !stream.destroyed) {
        stream.destroy(err instanceof Error ? err : new Error(String(err)));
      }
    }
  });

  if (onHttp1Request) {
    server.on('request', (req, res) => {
      // HTTP/2 streams are already handled by the 'stream' listener above.
      if (req.httpVersionMajor >= 2) return;
      onHttp1Request(req as unknown as IncomingMessage, res as unknown as ServerResponse);
    });
  }

  server.on('sessionError', () => {
    /* client disconnect or TLS probe — ignore */
  });
  server.on('clientError', (_err, socket) => {
    socket.destroy();
  });

  const closeUpstreams = () => {
    for (const s of upstreamPool.values()) {
      try {
        s.close();
      } catch {
        s.destroy();
      }
    }
    upstreamPool.clear();
  };

  return { server, closeUpstreams };
}
