import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { computeThreadDeltaSavings } from '../src/core/baseline.js';
import { DashboardState } from '../src/dashboard.js';
import { aggregateSessions } from '../src/sessions.js';
import { fold, newSummary } from '../src/stats.js';
import { createProxy, type ProxyEvent } from '../src/core/proxy.js';
import { isThreadContinuation } from '../src/core/measurement.js';
import { toTrackEvent } from '../src/core/tracker.js';

// A server-side thread continue carries only the delta. Upstream bills the
// server-held thread on top (cache_read), so count_tokens on the delta is not a
// counterfactual for the whole request. Pairing them reported large "negative
// savings" on every passthrough continue; the row must be marked 'partial'.

let ambientPxpipeModels: string | undefined;
beforeAll(() => {
  ambientPxpipeModels = process.env.PXPIPE_MODELS;
  process.env.PXPIPE_MODELS = 'claude-fable-5,gpt-5.6-sol,gemini-3.6-flash';
});
afterAll(() => {
  if (ambientPxpipeModels === undefined) delete process.env.PXPIPE_MODELS;
  else process.env.PXPIPE_MODELS = ambientPxpipeModels;
});

const enc = (o: unknown) => new TextEncoder().encode(JSON.stringify(o));

const deltaMessages = [
  { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_A', content: 'short output' }] },
];

async function runProxy(
  body: Record<string, unknown>,
  countTokens: (probeBody: string) => number | null = () => 420,
): Promise<ProxyEvent | undefined> {
  const real = globalThis.fetch;
  globalThis.fetch = ((req: Request | string | URL, init?: RequestInit) => {
    const r = req instanceof Request ? req : new Request(String(req), init);
    if (r.url.includes('/count_tokens')) {
      return r.text().then((text) => {
        const tokens = countTokens(text);
        return tokens === null
          ? new Response('{}', { status: 500 })
          : new Response(JSON.stringify({ input_tokens: tokens }), {
              headers: { 'content-type': 'application/json' },
            });
      });
    }
    return Promise.resolve(new Response(JSON.stringify({
      id: 'msg_1',
      type: 'message',
      role: 'assistant',
      content: [{ type: 'text', text: 'ok' }],
      usage: { input_tokens: 2, output_tokens: 1, cache_creation_input_tokens: 400, cache_read_input_tokens: 80_000 },
    }), { headers: { 'content-type': 'application/json' } }));
  }) as typeof fetch;
  let captured: ProxyEvent | undefined;
  try {
    const proxy = createProxy({ transform: {}, onRequest: (e) => { captured = e; } });
    const res = await proxy(new Request('http://localhost/v1/messages', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    }));
    await res.text();
    await new Promise((r) => setTimeout(r, 20));
  } finally {
    globalThis.fetch = real;
  }
  return captured;
}

describe('isThreadContinuation', () => {
  it('detects thread.type === "continue"', () => {
    expect(isThreadContinuation(enc({ thread: { type: 'continue', previous_message_id: 'msg_x' }, messages: [] }))).toBe(true);
  });

  it('is false for full bodies, other thread types, and junk', () => {
    expect(isThreadContinuation(enc({ messages: [] }))).toBe(false);
    expect(isThreadContinuation(enc({ thread: { type: 'create' }, messages: [] }))).toBe(false);
    expect(isThreadContinuation(enc({ thread: 'continue' }))).toBe(false);
    expect(isThreadContinuation(new TextEncoder().encode('not json'))).toBe(false);
  });
});

describe('baseline probe on a server-side thread continue', () => {
  it('keeps the delta baseline but marks the probe partial so rollups skip it', async () => {
    const ev = await runProxy({
      model: 'claude-3-5-haiku-latest',
      thread: { type: 'continue', previous_message_id: 'msg_prev' },
      system: 'billing',
      messages: deltaMessages,
    });
    expect(ev?.info?.baselineTokens).toBe(420);
    expect(ev?.info?.baselineProbeStatus).toBe('partial');
    expect(ev?.info?.threadContinue).toBe(true);
    const track = toTrackEvent(ev!);
    expect(track.baseline_probe_status).toBe('partial');
    expect(track.thread_continue).toBe(true);
  });

  it('leaves a full (non-thread) request as ok', async () => {
    const ev = await runProxy({
      model: 'claude-3-5-haiku-latest',
      system: 'short',
      messages: [{ role: 'user', content: 'hi' }],
    });
    expect(ev?.info?.baselineProbeStatus).toBe('ok');
    expect(ev?.info?.threadContinue).toBeUndefined();
    expect(toTrackEvent(ev!).thread_continue).toBeUndefined();
  });
});

describe('computeThreadDeltaSavings', () => {
  it('prices the delta difference at the rate paid for new tokens', () => {
    // All new tokens written at the 5-minute rate.
    expect(computeThreadDeltaSavings(20_000, 6_000, 0, 6_000)).toEqual({ savedTokens: 14_000, savedInputEff: 17_500 });
    // 1-hour writes cost 2x.
    expect(computeThreadDeltaSavings(20_000, 6_000, 0, 6_000, 0, 6_000)?.savedInputEff).toBe(28_000);
    // Uncached request: fresh input rate.
    expect(computeThreadDeltaSavings(20_000, 6_000, 6_000, 0)?.savedInputEff).toBe(14_000);
  });

  it('reports a loss when imaging grew the delta', () => {
    expect(computeThreadDeltaSavings(1_000, 1_400, 400, 0)).toEqual({ savedTokens: -400, savedInputEff: -400 });
  });

  it('claims nothing without both probes and new-token usage', () => {
    expect(computeThreadDeltaSavings(undefined, 6_000, 2, 400)).toBeUndefined();
    expect(computeThreadDeltaSavings(20_000, undefined, 2, 400)).toBeUndefined();
    expect(computeThreadDeltaSavings(20_000, 6_000, 0, 0)).toBeUndefined();
  });
});

describe('compressed thread continue', () => {
  const bigOutput = Array.from({ length: 900 }, (_, i) => `line_${i} const value_${i} = lookup(${i * 7});`).join('\n');
  const body = {
    model: 'claude-fable-5',
    thread: { type: 'continue', previous_message_id: 'msg_prev' },
    system: 'billing',
    messages: [{ role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_A', content: bigOutput }] }],
  };
  // actual = 2 + 400 * 1.25 + 80_000 * 0.1; saved = (20_000 - 6_000) tokens at the row's new-token rate.
  const actualEff = 2 + 400 * 1.25 + 8_000;
  const savedEff = 14_000 * ((2 + 400 * 1.25) / 402);

  it('probes both deltas and every rollup credits the same difference', async () => {
    const ev = await runProxy(body, (probe) => (probe.includes('"image"') ? 6_000 : 20_000));
    expect(ev?.info?.compressed).toBe(true);
    expect(ev?.info?.baselineTokens).toBe(20_000);
    expect(ev?.info?.threadForwardedTokens).toBe(6_000);
    expect(ev?.info?.baselineProbeStatus).toBe('partial');
    const track = toTrackEvent(ev!);
    expect(track.thread_forwarded_tokens).toBe(6_000);

    const summary = fold(newSummary(), track);
    expect(summary.measuredActualTokensTotal).toBe(80_402);
    expect(summary.baselineTokensTotal).toBe(94_402);

    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pxpipe-thread-'));
    try {
      const eventsFile = path.join(dir, 'events.jsonl');
      fs.writeFileSync(eventsFile, JSON.stringify({ ...track, first_user_sha8: 'abcd1234' }) + '\n');
      const { sessions } = await aggregateSessions({
        eventsFile,
        sidecarDir: path.join(dir, '4xx-bodies'),
      });
      expect(sessions.get('abcd1234')?.tokensSavedEst).toBe(Math.round(savedEff));

      const live = new DashboardState(dir, async () => new Map());
      live.update(ev!);
      const restarted = new DashboardState(dir, async () => new Map());
      await restarted.replay(eventsFile);
      for (const dash of [live, restarted]) {
        const { recent } = (await dash.serveRecent().json()) as {
          recent: Array<{ baseline_input?: number; actual_input?: number }>;
        };
        expect(recent[0]?.actual_input).toBeCloseTo(actualEff, 0);
        expect(recent[0]?.baseline_input).toBeCloseTo(actualEff + savedEff, 0);
      }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('claims nothing when the forwarded-delta probe fails', async () => {
    const ev = await runProxy(body, (probe) => (probe.includes('"image"') ? null : 20_000));
    expect(ev?.info?.threadForwardedTokens).toBeUndefined();
    expect(fold(newSummary(), toTrackEvent(ev!)).baselineMeasuredEvents).toBe(0);
  });

  it('does not probe the forwarded delta on a passthrough continue', async () => {
    let probes = 0;
    const ev = await runProxy({ ...body, model: 'claude-3-5-haiku-latest' }, () => {
      probes++;
      return 20_000;
    });
    expect(ev?.info?.threadForwardedTokens).toBeUndefined();
    expect(probes).toBe(1);
  });
});
