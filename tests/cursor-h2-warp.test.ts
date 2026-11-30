import { gunzipSync, gzipSync } from 'node:zlib';
import { createServer as createHttpServer } from 'node:http';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { request as httpsRequest } from 'node:https';
import {
  connect as http2Connect,
  createSecureServer,
  type Http2SecureServer,
} from 'node:http2';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

import {
  CONNECT_FLAG_COMPRESSED,
  CONNECT_FLAG_END_STREAM,
  CURSOR_AGENT_RUN_PATH,
  ConnectFrameParser,
  concatBytes,
  decodeProtoFields,
  encodeConnectFrame,
  fMsg,
  fStr,
  fVarint,
  fieldAsString,
  getFirstField,
} from '../src/core/cursor-agent.js';
import type { ProxyEvent } from '../src/core/proxy.js';
import { CertificateAuthority } from '../src/warp/ca.js';
import { createCursorH2Server, isCursorH2Host } from '../src/warp/cursor-h2.js';

function makeDenseCode(lines: number): string {
  return Array.from(
    { length: lines },
    (_, i) =>
      `export function compute_${i}(val: number): number { return (val * ${i + 3}) ^ 0x${(i + 16).toString(16)}; }`,
  ).join('\n');
}

function buildRunRequest(model: string, text: string): Uint8Array {
  return fMsg(1, [
    fMsg(1, new Uint8Array(0)),
    fMsg(2, fMsg(1, fMsg(1, [fStr(1, text), fStr(2, 'msg-1')]))),
    fMsg(3, [fStr(1, model), fStr(3, model), fStr(4, model)]),
    fStr(5, 'conv-1'),
    fMsg(9, fStr(1, model)),
  ]);
}

describe('isCursorH2Host', () => {
  it('matches Cursor H2 hosts and excludes unrelated hosts', () => {
    expect(isCursorH2Host('api2.cursor.sh')).toBe(true);
    expect(isCursorH2Host('agentn.global.api5.cursor.sh:443')).toBe(true);
    expect(isCursorH2Host('us-east.api5.cursor.sh')).toBe(true);
    expect(isCursorH2Host('api.anthropic.com')).toBe(false);
    expect(isCursorH2Host('example.com')).toBe(false);
  });
});

describe('Cursor H2 MITM server end-to-end', () => {
  let tmpDir: string;
  let ca: CertificateAuthority;
  let mockUpstream: Http2SecureServer;
  let mockUpstreamPort: number;
  let mitmPort: number;
  let mitmHandle: ReturnType<typeof createCursorH2Server>;
  let lastUpstreamReadSuccessFields: ReturnType<typeof decodeProtoFields> = null;
  const capturedEvents: ProxyEvent[] = [];
  type Wire = { flags: number; payload: Buffer };
  const sentFrames: Wire[] = [];
  const upstreamFrames: Wire[] = [];
  let upstreamEncoding: string | undefined;

  beforeAll(async () => {
    tmpDir = mkdtempSync(join(tmpdir(), 'pxpipe-cursor-h2-'));
    ca = CertificateAuthority.loadOrCreate(tmpDir);

    // Local mock Cursor H2 upstream
    mockUpstream = createSecureServer({
      SNICallback: (name, cb) => cb(null, ca.secureContextFor(name || 'agentn.global.api5.cursor.sh')),
    });

    mockUpstream.on('stream', (stream, headers) => {
      const path = String(headers[':path'] ?? '/');
      if (path === '/agent.v1.AgentService/GetUsableModels') {
        stream.respond({ ':status': 200, 'content-type': 'application/json' });
        stream.end(JSON.stringify({ models: [{ modelId: 'grok-4.7-medium' }] }));
        return;
      }

      if (path === CURSOR_AGENT_RUN_PATH) {
        stream.respond({ ':status': 200, 'content-type': 'application/connect+proto' });
        upstreamEncoding = headers['connect-content-encoding'] as string | undefined;
        const parser = new ConnectFrameParser();
        stream.on('data', (chunk: Buffer) => {
          for (const frame of parser.push(chunk)) {
            upstreamFrames.push({ flags: frame.flags, payload: Buffer.from(frame.payload) });
            const gz = (frame.flags & CONNECT_FLAG_COMPRESSED) !== 0;
            const top = decodeProtoFields(gz ? gunzipSync(frame.payload) : frame.payload);
            if (!top) continue;
            // On run_request (1), send exec_server_message.read_args (2 -> 7)
            if (getFirstField(top, 1)) {
              const readArgs = fMsg(7, [fStr(1, '/tmp/fake/file.ts'), fVarint(8, 100000)]);
              stream.write(encodeConnectFrame(fMsg(2, [fVarint(1, 1), readArgs])));
            }
            // On exec_client_message (2), capture ReadSuccess and finish turn
            const execF = getFirstField(top, 2);
            if (execF?.bytes) {
              const exec = decodeProtoFields(execF.bytes)!;
              const readRes = decodeProtoFields(getFirstField(exec, 7)!.bytes!)!;
              lastUpstreamReadSuccessFields = decodeProtoFields(getFirstField(readRes, 1)!.bytes!);
              // Send text_delta + turn_ended + end-stream trailer
              stream.write(encodeConnectFrame(fMsg(1, fMsg(1, fStr(1, 'OK')))));
              const turnEnded = concatBytes([fVarint(1, 3200), fVarint(2, 40), fVarint(3, 1024)]);
              stream.write(encodeConnectFrame(fMsg(1, fMsg(14, turnEnded))));
              stream.write(encodeConnectFrame(Buffer.from('{}'), CONNECT_FLAG_END_STREAM));
              stream.end();
            }
          }
        });
      }
    });

    await new Promise<void>((resolve) => mockUpstream.listen(0, '127.0.0.1', resolve));
    mockUpstreamPort = (mockUpstream.address() as { port: number }).port;

    mitmHandle = createCursorH2Server({
      ca,
      enabled: true,
      modelBases: ['grok-4.7'],
      onHttp1Request: (_req, res) => {
        res.writeHead(200, { 'content-type': 'text/plain' });
        res.end('http1-ok');
      },
      onTurnEvent: (ev) => capturedEvents.push(ev),
      upstreamAuthorityOverride: `127.0.0.1:${mockUpstreamPort}`,
      upstreamConnectOptions: { rejectUnauthorized: false },
    });

    await new Promise<void>((resolve) => mitmHandle.server.listen(0, '127.0.0.1', resolve));
    mitmPort = (mitmHandle.server.address() as { port: number }).port;
  });

  afterAll(async () => {
    mitmHandle.closeUpstreams();
    await new Promise<void>((resolve) => mitmHandle.server.close(() => resolve()));
    await new Promise<void>((resolve) => mockUpstream.close(() => resolve()));
    rmSync(tmpDir, { recursive: true, force: true });
  });

  async function runBidiTurn(model: string, fileText: string, gzip = false): Promise<string> {
    const client = http2Connect(`https://127.0.0.1:${mitmPort}`, {
      rejectUnauthorized: false,
      servername: 'agentn.global.api5.cursor.sh',
    });
    return new Promise<string>((resolve, reject) => {
      client.on('error', reject);
      const req = client.request({
        ':method': 'POST',
        ':path': CURSOR_AGENT_RUN_PATH,
        ':authority': 'agentn.global.api5.cursor.sh',
        'content-type': 'application/connect+proto',
        'connect-protocol-version': '1',
        ...(gzip ? { 'connect-content-encoding': 'gzip' } : {}),
      });
      const send = (message: Uint8Array) => {
        const payload = Buffer.from(gzip ? gzipSync(message) : message);
        const flags = gzip ? CONNECT_FLAG_COMPRESSED : 0;
        sentFrames.push({ flags, payload });
        req.write(encodeConnectFrame(payload, flags));
      };
      const parser = new ConnectFrameParser();
      let text = '';
      req.on('data', (chunk: Buffer) => {
        for (const frame of parser.push(chunk)) {
          if ((frame.flags & CONNECT_FLAG_END_STREAM) !== 0) {
            req.end();
            continue;
          }
          const top = decodeProtoFields(frame.payload);
          if (!top) continue;
          if (getFirstField(top, 2)) {
            const readSuccess = concatBytes([fStr(1, '/tmp/fake/file.ts'), fStr(2, fileText)]);
            send(fMsg(2, [fVarint(1, 1), fMsg(7, fMsg(1, readSuccess))]));
          }
          const iuF = getFirstField(top, 1);
          if (iuF?.bytes) {
            const iu = decodeProtoFields(iuF.bytes)!;
            const td = getFirstField(iu, 1);
            if (td?.bytes) {
              text += fieldAsString(getFirstField(decodeProtoFields(td.bytes)!, 1)) ?? '';
            }
          }
        }
      });
      req.on('end', () => {
        client.close();
        resolve(text);
      });
      req.on('error', reject);
      send(buildRunRequest(model, 'Read /tmp/fake/file.ts'));
    });
  }

  it('compresses grok-4.7 ReadSuccess into PNG live over H2 and emits telemetry event', async () => {
    capturedEvents.length = 0;
    lastUpstreamReadSuccessFields = null;

    const reply = await runBidiTurn('grok-4.7-medium', makeDenseCode(55).slice(0, 2450));
    expect(reply).toBe('OK');

    // Upstream received binary PNG in field 5 instead of plaintext in field 2
    expect(lastUpstreamReadSuccessFields).not.toBeNull();
    expect(getFirstField(lastUpstreamReadSuccessFields!, 2)).toBeUndefined();
    const png = getFirstField(lastUpstreamReadSuccessFields!, 5)!.bytes!;
    expect(png[0]).toBe(0x89);
    expect(png[1]).toBe(0x50);

    // Telemetry event captured
    expect(capturedEvents.length).toBe(1);
    expect(capturedEvents[0]!.model).toBe('grok-4.7-medium');
    expect(capturedEvents[0]!.info?.compressed).toBe(true);
    expect(capturedEvents[0]!.info?.toolResultImgs).toBe(1);
    expect(capturedEvents[0]!.usage?.input_tokens).toBe(3200);
    expect(capturedEvents[0]!.usage?.cached_tokens).toBe(1024);
  });

  it('forwards composer-2.5 untouched over H2 without image compression', async () => {
    capturedEvents.length = 0;
    lastUpstreamReadSuccessFields = null;

    const code = makeDenseCode(55).slice(0, 2450);
    const reply = await runBidiTurn('composer-2.5', code);
    expect(reply).toBe('OK');

    expect(fieldAsString(getFirstField(lastUpstreamReadSuccessFields!, 2))).toBe(code);
    expect(getFirstField(lastUpstreamReadSuccessFields!, 5)).toBeUndefined();
    expect(capturedEvents.length).toBe(1);
    expect(capturedEvents[0]!.info?.compressed).toBe(false);
    expect(capturedEvents[0]!.info?.reason).toBe('unsupported_model');
  });

  it('proxies non-Run H2 RPCs verbatim without emitting turn events', async () => {
    capturedEvents.length = 0;
    const client = http2Connect(`https://127.0.0.1:${mitmPort}`, {
      rejectUnauthorized: false,
      servername: 'api2.cursor.sh',
    });
    const body = await new Promise<string>((resolve, reject) => {
      client.on('error', reject);
      const req = client.request({
        ':method': 'POST',
        ':path': '/agent.v1.AgentService/GetUsableModels',
        ':authority': 'api2.cursor.sh',
        'content-type': 'application/json',
      });
      let out = '';
      req.on('data', (c: Buffer) => {
        out += c.toString('utf8');
      });
      req.on('end', () => {
        client.close();
        resolve(out);
      });
      req.end('{}');
    });
    expect(JSON.parse(body)).toEqual({ models: [{ modelId: 'grok-4.7-medium' }] });
    expect(capturedEvents.length).toBe(0);
  });

  it('handles HTTP/1.1 requests cleanly via allowHTTP1 fallback', async () => {
    const body = await new Promise<string>((resolve, reject) => {
      const req = httpsRequest(
        {
          host: '127.0.0.1',
          port: mitmPort,
          path: '/aiserver.v1.DashboardService/GetMe',
          method: 'GET',
          rejectUnauthorized: false,
          servername: 'api2.cursor.sh',
        },
        (res) => {
          let out = '';
          res.on('data', (c: Buffer) => {
            out += c.toString('utf8');
          });
          res.on('end', () => resolve(out));
        },
      );
      req.on('error', reject);
      req.end();
    });
    expect(body).toBe('http1-ok');
  });
  it("follows the daemon's model selection from one turn to the next", async () => {
    let reply: string = JSON.stringify({ enabled: true, models: ['grok-4.7'] });
    const daemon = createHttpServer((req, res) => {
      res.end(req.url === '/_internal/cursor-config' ? reply : '{}');
    });
    await new Promise<void>((r) => daemon.listen(0, '127.0.0.1', r));
    const live = createCursorH2Server({
      ca,
      pxpipePort: (daemon.address() as { port: number }).port,
      onHttp1Request: (_req, res) => res.end(),
      onTurnEvent: (ev) => capturedEvents.push(ev),
      upstreamAuthorityOverride: `127.0.0.1:${mockUpstreamPort}`,
      upstreamConnectOptions: { rejectUnauthorized: false },
    });
    await new Promise<void>((r) => live.server.listen(0, '127.0.0.1', r));
    const originalPort = mitmPort;
    mitmPort = (live.server.address() as { port: number }).port;
    const imagedNow = async () => {
      capturedEvents.length = 0;
      await runBidiTurn('grok-4.7-medium', makeDenseCode(55).slice(0, 2450));
      return capturedEvents[0]?.info?.compressed;
    };
    const expireCache = () => new Promise((r) => setTimeout(r, 2100));
    try {
      expect(await imagedNow()).toBe(true);
      reply = JSON.stringify({ enabled: true, models: ['claude-fable-5'] });
      await expireCache();
      expect(await imagedNow()).toBe(false);
      reply = JSON.stringify({ enabled: false, models: ['grok-4.7'] });
      await expireCache();
      expect(await imagedNow()).toBe(false);
      // A daemon that sends no selection (older build) must not trigger conversion.
      reply = JSON.stringify({ enabled: true });
      await expireCache();
      expect(await imagedNow()).toBe(false);
    } finally {
      mitmPort = originalPort;
      live.closeUpstreams();
      live.server.close();
      daemon.close();
    }
  }, 20_000);

  it('keeps Cursor gzip framing: untouched frames byte-identical, rewritten frames re-gzipped', async () => {
    const turn = async (model: string) => {
      sentFrames.length = 0;
      upstreamFrames.length = 0;
      expect(await runBidiTurn(model, makeDenseCode(55).slice(0, 2450), true)).toBe('OK');
      expect(upstreamEncoding).toBe('gzip');
      expect(upstreamFrames.length).toBe(sentFrames.length);
      expect(upstreamFrames.every((f) => f.flags === CONNECT_FLAG_COMPRESSED)).toBe(true);
    };

    // Not selected for images: every frame leaves exactly as Cursor sent it.
    await turn('composer-2.5');
    expect(upstreamFrames).toEqual(sentFrames);

    // Selected: only the file read is rewritten, and it goes out gzipped again.
    await turn('grok-4.7-medium');
    expect(upstreamFrames[0]).toEqual(sentFrames[0]);
    expect(upstreamFrames[1]!.payload.equals(sentFrames[1]!.payload)).toBe(false);
    expect(() => gunzipSync(upstreamFrames[1]!.payload)).not.toThrow();
    expect(getFirstField(lastUpstreamReadSuccessFields!, 5)?.bytes?.[0]).toBe(0x89);
  });

});
