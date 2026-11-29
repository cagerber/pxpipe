/**
 * Cursor passthrough: `pxpipe warp -- cursor-agent` must at least be able to
 * reach the dashboard.
 *
 * cursor-agent speaks Cursor's proprietary ConnectRPC surface (`aiserver.v1.*`,
 * protobuf bodies) against api2.cursor.sh. pxpipe does not speak that protocol
 * — there is nothing to transform — so the contract here is narrower than the
 * Claude/Gemini one:
 *
 *   - Anything addressed to api2.cursor.sh (warp absolute-form) or carrying an
 *     `/aiserver.v1.` path (direct mode) forwards to the Cursor gateway, NOT to
 *     the Anthropic upstream. Before this change such a request landed on
 *     api.anthropic.com and 404'd, which cursor-agent surfaced as a bogus
 *     "invalid API key".
 *   - A shape pxpipe actually transforms is never re-routed by the host check:
 *     an Anthropic Messages request stays on the Anthropic upstream even if a
 *     misbehaving warp sent it under a cursor host.
 *   - The Cursor upstream is configurable (PXPIPE_CURSOR_UPSTREAM) and the
 *     default never gains a trailing slash.
 */

import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CURSOR_UPSTREAM,
  isCursorPassthroughRequest,
  resolveCursorUpstream,
  type ProxyConfig,
} from '../src/core/proxy.js';

const u = (s: string): URL => new URL(s);

const NONE = {
  isMessages: false,
  isOpenAIChat: false,
  isOpenAIResponses: false,
  isGoogle: false,
};

describe('isCursorPassthroughRequest', () => {
  it('routes absolute-form cursor gateway requests (warp mode)', () => {
    expect(
      isCursorPassthroughRequest(u('https://api2.cursor.sh/aiserver.v1.DashboardService/GetMe'), NONE),
    ).toBe(true);
  });

  it('routes bare aiserver.v1 paths (direct mode, path-only request line)', () => {
    expect(isCursorPassthroughRequest(u('https://proxy.local/aiserver.v1.ChatService/StreamChat'), NONE)).toBe(
      true,
    );
  });

  it('routes every cursor.sh host — the passthrough is host-preserving', () => {
    // Observed 2026.11.x: api2 = auth/control-plane (HTTP/1.1, divertable),
    // agentn.global.api5 = model inference (gRPC/HTTP-2 — must stay tunneled;
    // diverting it fails with a TLS ALPN alert). The passthrough forwards to
    // whichever cursor.sh host the request addressed, so if inference ever
    // becomes proxyable it needs no new upstream config.
    expect(isCursorPassthroughRequest(u('https://api2.cursor.sh/aiserver.v1.DashboardService/GetMe'), NONE)).toBe(
      true,
    );
    expect(
      isCursorPassthroughRequest(u('https://agentn.global.api5.cursor.sh/aiserver.v1.AiService/StreamChat'), NONE),
    ).toBe(true);
    expect(isCursorPassthroughRequest(u('https://repo42.cursor.com/whatever'), NONE)).toBe(false);
  });

  it('matches the aiserver.v1 prefix, not the host, in direct mode', () => {
    expect(isCursorPassthroughRequest(u('https://proxy.local/aiserver.v1.AgentService/Status'), NONE)).toBe(
      true,
    );
  });

  it('never reroutes a shape pxpipe transforms, even under a cursor host', () => {
    const host = u('https://api2.cursor.sh/v1/messages');
    for (const shape of [
      { ...NONE, isMessages: true },
      { ...NONE, isOpenAIChat: true },
      { ...NONE, isOpenAIResponses: true },
      { ...NONE, isGoogle: true },
    ]) {
      expect(isCursorPassthroughRequest(host, shape)).toBe(false);
    }
  });

  it('leaves unknown non-cursor paths on their own upstream', () => {
    expect(isCursorPassthroughRequest(u('https://example.com/v1/whatever'), NONE)).toBe(false);
  });
});

describe('resolveCursorUpstream', () => {
  it('defaults to api2.cursor.sh', () => {
    expect(resolveCursorUpstream({})).toBe(DEFAULT_CURSOR_UPSTREAM);
    expect(resolveCursorUpstream({})).toBe('https://api2.cursor.sh');
  });

  it('honours an override and strips a trailing slash', () => {
    const config: ProxyConfig = { cursorUpstream: 'https://cursor-mirror.local/' };
    expect(resolveCursorUpstream(config)).toBe('https://cursor-mirror.local');
  });
});
