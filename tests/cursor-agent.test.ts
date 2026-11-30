import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { setAllowedModelBases } from '../src/core/applicability.js';
import {
  CONNECT_FLAG_END_STREAM,
  CURSOR_MAX_DIM_PX,
  ConnectFrameParser,
  CursorAgentSession,
  concatBytes,
  decodeProtoFields,
  encodeConnectFrame,
  fBytes,
  fMsg,
  fStr,
  fVarint,
  fieldAsString,
  getFirstField,
  spliceProtoFields,
  type KvRewriteCacheEntry,
} from '../src/core/cursor-agent.js';

function makeDenseCode(lines: number, tag = 'CANARY-TOKEN-42'): string {
  const out: string[] = [];
  for (let i = 0; i < lines; i++) {
    if (i === Math.floor(lines / 2)) {
      out.push(`  // AUDIT_CANARY_TOKEN: ${tag} — preserve this exact marker across rendering`);
    } else {
      out.push(
        `  export function transformBlock_${i}(input: string, idx = ${i}): string { return input.trim().slice(0, ${80 + (i % 40)}); }`,
      );
    }
  }
  return out.join('\n');
}

function pngDimensions(buf: Uint8Array): { width: number; height: number } {
  // PNG signature: 89 50 4E 47 0D 0A 1A 0A
  expect(buf[0]).toBe(0x89);
  expect(buf[1]).toBe(0x50);
  expect(buf[2]).toBe(0x4e);
  expect(buf[3]).toBe(0x47);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  return {
    width: view.getUint32(16, false),
    height: view.getUint32(20, false),
  };
}

function buildRunRequestMsg(model: string, userText: string): Uint8Array {
  const userMsg = concatBytes([fStr(1, userText), fStr(2, 'msg-uuid-1')]);
  const action = fMsg(1, fMsg(1, userMsg));
  const modelDetails = concatBytes([fStr(1, model), fStr(3, model), fStr(4, model)]);
  const runReq = concatBytes([
    fMsg(1, new Uint8Array(0)),
    fMsg(2, action),
    fMsg(3, modelDetails),
    fStr(5, 'conv-uuid-1'),
    fMsg(9, fStr(1, model)),
  ]);
  return fMsg(1, runReq);
}

describe('cursor-agent protobuf & Connect-RPC codec', () => {
  it('round-trips and preserves unknown fields during splice', () => {
    const original = concatBytes([
      fStr(1, 'hello'),
      fVarint(2, 42n),
      fBytes(99, new Uint8Array([1, 2, 3, 4])),
    ]);
    const fields = decodeProtoFields(original);
    expect(fields).not.toBeNull();
    expect(fields!.length).toBe(3);

    const spliced = spliceProtoFields(fields!, new Set([1]), [fStr(1, 'world')]);
    const next = decodeProtoFields(spliced)!;
    expect(fieldAsString(getFirstField(next, 1))).toBe('world');
    expect(getFirstField(next, 2)?.varint).toBe(42n);
    expect(Array.from(getFirstField(next, 99)?.bytes ?? [])).toEqual([1, 2, 3, 4]);
  });

  it('fails open on truncated or malformed protobuf bytes', () => {
    expect(decodeProtoFields(new Uint8Array([0x0a, 0x10, 0x41, 0x42]))).toBeNull();
  });

  it('parses Connect-RPC frames across arbitrary chunk splits', () => {
    const f1 = encodeConnectFrame(new Uint8Array([1, 2, 3]), 0);
    const f2 = encodeConnectFrame(new TextEncoder().encode('{}'), CONNECT_FLAG_END_STREAM);
    const wire = concatBytes([f1, f2]);

    const parser = new ConnectFrameParser();
    const out = [];
    for (let i = 0; i < wire.byteLength; i += 2) {
      out.push(...parser.push(wire.subarray(i, Math.min(wire.byteLength, i + 2))));
    }
    expect(out.length).toBe(2);
    expect(out[0]!.flags).toBe(0);
    expect(Array.from(out[0]!.payload)).toEqual([1, 2, 3]);
    expect(out[1]!.flags).toBe(CONNECT_FLAG_END_STREAM);
    expect(parser.pendingBytes).toBe(0);
  });
});

describe('model selection', () => {
  const compressible = async (model: string, bases?: string[]) => {
    const session = new CursorAgentSession(bases ? { modelBases: bases } : {});
    await session.transformClientMessage(buildRunRequestMsg(model, 'hi'));
    return session.compressible;
  };

  afterEach(() => setAllowedModelBases(null));

  it("follows pxpipe's live model selection", async () => {
    setAllowedModelBases(['grok-4.7']);
    expect(await compressible('grok-4.7-medium')).toBe(true);
    expect(await compressible('composer-2.5')).toBe(false);
    setAllowedModelBases([]);
    expect(await compressible('grok-4.7-medium')).toBe(false);
  });

  it('uses the scope handed over by the daemon', async () => {
    expect(await compressible('composer-2.5', ['composer-2.5'])).toBe(true);
    expect(await compressible('grok-4.7-medium', ['claude-fable-5'])).toBe(false);
  });
});

/** AgentServerMessage.exec_server_message.read_args; field 8 marks a model-initiated read. */
function announceRead(session: CursorAgentSession, execId: number, fromModel = true): void {
  const readArgs = [fStr(1, '/tmp/foo.ts'), ...(fromModel ? [fVarint(8, 100000)] : [])];
  session.observeServerMessage(fMsg(2, [fVarint(1, execId), fMsg(7, readArgs)]));
}

/** Just over the read hook's minimum, small enough for one 84-col x 512px Grok page. */
const onePage = (code: string): string => code.slice(0, 2450);

describe('CursorAgentSession compression hooks', () => {
  beforeEach(() => setAllowedModelBases(['grok-4.7']));
  afterEach(() => setAllowedModelBases(null));

  it('compresses profitable single-page ReadSuccess.content into ReadSuccess.data PNG <= 1024x1024', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Read /tmp/foo.ts'));
    expect(session.compressible).toBe(true);

    // ~55 lines x ~115 chars = ~6300 chars (~1575 text tokens) -> 1 page <= 1024x1024 (~500-750 img tokens)
    const code = onePage(makeDenseCode(55));
    const readSuccess = concatBytes([
      fStr(1, '/tmp/foo.ts'),
      fStr(2, code),
      fVarint(3, 55),
      fVarint(4, code.length),
      fStr(9, 'deadbeef'),
    ]);
    announceRead(session, 7);
    const execMsg = fMsg(2, [fVarint(1, 7), fStr(15, 'exec-1'), fMsg(7, fMsg(1, readSuccess))]);

    const { payload, modified } = await session.transformClientMessage(execMsg);
    expect(modified).toBe(true);
    expect(session.toolResultImgs).toBe(1);
    expect(session.imageCount).toBe(1);

    // Inspect rewritten ReadSuccess: field 2 (content) removed, field 5 (data) has PNG, path & sha preserved
    const top = decodeProtoFields(payload)!;
    const exec = decodeProtoFields(getFirstField(top, 2)!.bytes!)!;
    const readRes = decodeProtoFields(getFirstField(exec, 7)!.bytes!)!;
    const rs = decodeProtoFields(getFirstField(readRes, 1)!.bytes!)!;
    expect(getFirstField(rs, 2)).toBeUndefined();
    expect(fieldAsString(getFirstField(rs, 1)).split('\n')[0]).toBe('/tmp/foo.ts');
    expect(fieldAsString(getFirstField(rs, 9))).toBe('deadbeef');

    const png = getFirstField(rs, 5)!.bytes!;
    const { width, height } = pngDimensions(png);
    expect(width).toBeLessThanOrEqual(CURSOR_MAX_DIM_PX);
    // Grok profile: 84 cols x 9px + 8px padding, page height capped at 512px.
    expect(width).toBe(764);
    expect(height).toBeLessThanOrEqual(512);
  });

  it("leaves the edit tool's own read as text, so the file is not treated as binary", async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Edit /tmp/foo.ts'));
    const readSuccess = concatBytes([fStr(1, '/tmp/foo.ts'), fStr(2, makeDenseCode(55))]);
    const execMsg = fMsg(2, [fVarint(1, 3), fMsg(7, fMsg(1, readSuccess))]);

    // No announcement at all, then an announced internal read.
    expect((await session.transformClientMessage(execMsg)).modified).toBe(false);
    announceRead(session, 3, false);
    const { payload, modified } = await session.transformClientMessage(execMsg);
    expect(modified).toBe(false);
    expect(payload).toEqual(execMsg);
  });

  it('sends exact values as text beside the rendered read', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Read /tmp/foo.ts'));
    const code = `${makeDenseCode(55).slice(0, 2400)}\nexport const KEY_A = '9F3A0C8B6D2E';`;
    announceRead(session, 4);
    const { payload } = await session.transformClientMessage(
      fMsg(2, [fVarint(1, 4), fMsg(7, fMsg(1, concatBytes([fStr(1, '/tmp/foo.ts'), fStr(2, code)])))]),
    );
    const exec = decodeProtoFields(getFirstField(decodeProtoFields(payload)!, 2)!.bytes!)!;
    const readRes = decodeProtoFields(getFirstField(exec, 7)!.bytes!)!;
    const rs = decodeProtoFields(getFirstField(readRes, 1)!.bytes!)!;
    const [path, ...sheet] = fieldAsString(getFirstField(rs, 1)).split('\n');
    expect(path).toBe('/tmp/foo.ts');
    expect(sheet.join('\n')).toContain('9F3A0C8B6D2E');
    expect(getFirstField(rs, 5)).toBeDefined();
  });

  it('leaves multi-page ReadSuccess untouched so files are never truncated', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Read huge file'));

    // 250 lines exceeds a single <= 1024px page in jetbrains-mono-10
    const huge = makeDenseCode(250);
    const readSuccess = concatBytes([fStr(1, '/tmp/huge.ts'), fStr(2, huge), fVarint(3, 250)]);
    announceRead(session, 8);
    const execMsg = fMsg(2, [fVarint(1, 8), fMsg(7, fMsg(1, readSuccess))]);

    const { payload, modified } = await session.transformClientMessage(execMsg);
    expect(modified).toBe(false);
    expect(payload).toBe(execMsg);
  });

  it('skips compression completely for composer-2.5 (server-side captioner guard)', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('composer-2.5', 'Read /tmp/foo.ts'));
    expect(session.compressible).toBe(false);
    expect(session.skipReason).toBe('unsupported_model');

    const code = makeDenseCode(55);
    const readSuccess = concatBytes([fStr(1, '/tmp/foo.ts'), fStr(2, code)]);
    announceRead(session, 1);
    const execMsg = fMsg(2, [fVarint(1, 1), fMsg(7, fMsg(1, readSuccess))]);
    const { modified } = await session.transformClientMessage(execMsg);
    expect(modified).toBe(false);
  });

  it('compresses large McpSuccess text into McpImageContent items', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-low', 'Call MCP tool'));

    const code = makeDenseCode(55);
    const item = fMsg(1, fStr(1, code)); // McpToolResultContentItem.text (1) -> McpTextContent.text (1)
    const mcpSuccess = fMsg(1, item);
    const execMsg = fMsg(2, [fVarint(1, 2), fMsg(11, fMsg(1, mcpSuccess))]);

    const { payload, modified } = await session.transformClientMessage(execMsg);
    expect(modified).toBe(true);
    expect(session.toolResultImgs).toBeGreaterThanOrEqual(1);

    const top = decodeProtoFields(payload)!;
    const exec = decodeProtoFields(getFirstField(top, 2)!.bytes!)!;
    const mcpRes = decodeProtoFields(getFirstField(exec, 11)!.bytes!)!;
    const ms = decodeProtoFields(getFirstField(mcpRes, 1)!.bytes!)!;
    const items = ms.filter((f) => f.num === 1).map((f) => decodeProtoFields(f.bytes!)!);
    // The exact-value list travels as McpTextContent ahead of the pages.
    const outItem = items.find((fields) => getFirstField(fields, 2))!;
    const imgContent = decodeProtoFields(getFirstField(outItem, 2)!.bytes!)!;
    expect(fieldAsString(getFirstField(imgContent, 2))).toBe('image/png');
    const { width, height } = pngDimensions(getFirstField(imgContent, 1)!.bytes!);
    expect(width).toBeLessThanOrEqual(CURSOR_MAX_DIM_PX);
    expect(height).toBeLessThanOrEqual(CURSOR_MAX_DIM_PX);
  });

  it('compresses bulk outbound UserMessage.text into SelectedImage', async () => {
    const session = new CursorAgentSession();
    const bulkPrompt = makeDenseCode(65);
    const { payload, modified } = await session.transformClientMessage(
      buildRunRequestMsg('grok-4.7-high', bulkPrompt),
    );
    expect(modified).toBe(true);
    expect(session.imageCount).toBeGreaterThanOrEqual(1);

    const top = decodeProtoFields(payload)!;
    const req = decodeProtoFields(getFirstField(top, 1)!.bytes!)!;
    const action = decodeProtoFields(getFirstField(req, 2)!.bytes!)!;
    const uma = decodeProtoFields(getFirstField(action, 1)!.bytes!)!;
    const um = decodeProtoFields(getFirstField(uma, 1)!.bytes!)!;
    expect(fieldAsString(getFirstField(um, 1))).toContain('[pxpipe:');
    const selCtx = decodeProtoFields(getFirstField(um, 3)!.bytes!)!;
    const selImg = decodeProtoFields(getFirstField(selCtx, 1)!.bytes!)!;
    expect(fieldAsString(getFirstField(selImg, 7))).toBe('image/png');
    const { width, height } = pngDimensions(getFirstField(selImg, 8)!.bytes!);
    expect(width).toBeLessThanOrEqual(CURSOR_MAX_DIM_PX);
    expect(height).toBeLessThanOrEqual(CURSOR_MAX_DIM_PX);
  });

  it('rewrites historical KV role=tool blobs to experimental_content and caches by blob_id', async () => {
    const kvCache = new Map<string, KvRewriteCacheEntry>();
    const session1 = new CursorAgentSession({ kvRewriteCache: kvCache });
    await session1.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Turn 2'));

    // Server asks for blob_id [0xaa, 0xbb] with kv id = 11
    const blobId = new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd]);
    session1.observeServerMessage(fMsg(4, [fVarint(1, 11), fMsg(2, fBytes(1, blobId))]));

    const code = makeDenseCode(55);
    const toolJson = JSON.stringify({
      role: 'tool',
      content: [
        { type: 'tool-result', toolCallId: 'call_1', toolName: 'Shell', result: code },
      ],
    });
    const kvReply = fMsg(3, [fVarint(1, 11), fMsg(2, fStr(1, toolJson))]);

    const r1 = await session1.transformClientMessage(kvReply);
    expect(r1.modified).toBe(true);
    expect(kvCache.size).toBe(1);

    const top = decodeProtoFields(r1.payload)!;
    const kv = decodeProtoFields(getFirstField(top, 3)!.bytes!)!;
    const getRes = decodeProtoFields(getFirstField(kv, 2)!.bytes!)!;
    const parsed = JSON.parse(fieldAsString(getFirstField(getRes, 1))!) as {
      role: string;
      content: Array<{ result: string; experimental_content: Array<{ type: string; data: string; mimeType: string }> }>;
    };
    expect(parsed.role).toBe('tool');
    expect(parsed.content[0]!.result).toContain('[pxpipe:');
    expect(parsed.content[0]!.experimental_content[0]!.type).toBe('image');
    expect(parsed.content[0]!.experimental_content[0]!.mimeType).toBe('image/png');
    const decodedPng = new Uint8Array(Buffer.from(parsed.content[0]!.experimental_content[0]!.data, 'base64'));
    pngDimensions(decodedPng);

    // Turn 3: cache hit produces byte-identical blob and still credits stats
    const session2 = new CursorAgentSession({ kvRewriteCache: kvCache });
    await session2.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Turn 3'));
    session2.observeServerMessage(fMsg(4, [fVarint(1, 12), fMsg(2, fBytes(1, blobId))]));
    const r2 = await session2.transformClientMessage(
      fMsg(3, [fVarint(1, 12), fMsg(2, fStr(1, toolJson))]),
    );
    expect(r2.modified).toBe(true);
    expect(session2.imageCount).toBe(session1.imageCount);
    expect(session2.origChars).toBe(session1.origChars);
  });

  it('never compresses Cursor <user_info> setup KV blobs', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Hi'));

    const userInfoJson = JSON.stringify({
      role: 'user',
      content: `<user_info>\n${makeDenseCode(70)}\n</user_info>`,
    });
    const kvReply = fMsg(3, [fVarint(1, 1), fMsg(2, fStr(1, userInfoJson))]);
    const { modified } = await session.transformClientMessage(kvReply);
    expect(modified).toBe(false);
  });

  it('observes TurnEndedUpdate usage and emits ProxyEvent for dashboard accounting', async () => {
    const session = new CursorAgentSession();
    await session.transformClientMessage(buildRunRequestMsg('grok-4.7-medium', 'Hi'));

    // AgentServerMessage { 1 interaction_update { 14 turn_ended { 1=4877, 2=55, 3=2560 } } }
    const turnEnded = concatBytes([fVarint(1, 4877), fVarint(2, 55), fVarint(3, 2560)]);
    session.observeServerMessage(fMsg(1, fMsg(14, turnEnded)));

    const ev = session.toProxyEvent(200, 1234, 210);
    expect(ev.model).toBe('grok-4.7-medium');
    expect(ev.accountingProvider).toBe('openai');
    expect(ev.status).toBe(200);
    expect(ev.usage?.input_tokens).toBe(4877);
    expect(ev.usage?.output_tokens).toBe(55);
    expect(ev.usage?.cached_tokens).toBe(2560);
  });
});
