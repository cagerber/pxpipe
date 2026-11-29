import { afterEach, describe, expect, it } from 'vitest';
import { createProxy, type ProxyEvent } from '../src/core/proxy';

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

/** Drive one passthrough request into a fetch that rejects with `failure`. */
async function failedRequest(failure: Error) {
  globalThis.fetch = (() => Promise.reject(failure)) as typeof fetch;
  let seen!: (e: ProxyEvent) => void;
  const event = new Promise<ProxyEvent>((r) => (seen = r));
  const proxy = createProxy({
    openAIUpstream: 'http://mock',
    transform: { compress: false },
    onRequest: (e) => seen(e),
  });
  const res = await proxy(
    new Request('http://localhost/v1/responses', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: 'Bearer test' },
      body: JSON.stringify({ model: 'gpt-5.6-sol', input: 'hello' }),
    }),
  );
  return { res, body: await res.text(), event: await event };
}

const coded = (code: string, message = 'secret.internal.host') =>
  Object.assign(new Error(message), { code });

describe('upstream fetch failure reporting', () => {
  it('records the cause code and keeps it out of the client response', async () => {
    const { res, body, event } = await failedRequest(
      new TypeError('fetch failed', { cause: coded('UND_ERR_CONNECT_TIMEOUT') }),
    );
    expect(res.status).toBe(502);
    expect(JSON.parse(body)).toEqual({ error: 'pxpipe upstream unreachable' });
    expect(event.error).toBe('upstream_error: fetch failed (UND_ERR_CONNECT_TIMEOUT)');
  });

  it('reports each distinct code of a multi-address connect failure once', async () => {
    const cause = new AggregateError([
      coded('ETIMEDOUT'),
      coded('ENETUNREACH'),
      coded('ETIMEDOUT'),
    ]);
    const { event } = await failedRequest(new TypeError('fetch failed', { cause }));
    expect(event.error).toBe('upstream_error: fetch failed (ETIMEDOUT, ENETUNREACH)');
  });

  it('falls back to the cause name, never its message', async () => {
    const cause = Object.assign(new Error('token=abc123'), { name: 'SocketError' });
    const { event } = await failedRequest(new TypeError('fetch failed', { cause }));
    expect(event.error).toBe('upstream_error: fetch failed (SocketError)');
  });

  it('leaves the message alone when there is no cause', async () => {
    const { event } = await failedRequest(new TypeError('fetch failed'));
    expect(event.error).toBe('upstream_error: fetch failed');
  });
});
