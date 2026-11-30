/**
 * Clean-room Cursor `agent.v1.AgentService/Run` Connect-RPC codec and
 * image-compression session transformer.
 *
 * Protocol facts verified against Cursor CLI 2026.11.22 and live `api2.cursor.sh`
 * / `agentn.global.api5.cursor.sh` traffic:
 *
 *  - Transport: HTTP/2 bidirectional Connect-RPC stream (`application/connect+proto`),
 *    5-byte frame envelope: `flags (1B) || length (4B BE) || payload`.
 *    `flags & 0x01` = gzip compressed; `flags & 0x02` = end-of-stream JSON trailers.
 *  - No `x-cursor-checksum` header is required or verified on `AgentService/Run`.
 *  - Server resize ceiling: Cursor passes PNGs byte-for-byte untouched when
 *    `max(width, height) <= 1024`; anything larger is downscaled to 1024px and
 *    re-encoded as 24-bit RGB. Keep every rendered page `<= 1024x1024`.
 *  - Native vision vs. server captioner: `grok-4.7*` is true native vision
 *    (~900 px/token, exact OCR at `jetbrains-mono-10`, prompt cache intact).
 *    `composer-*` runs a lossy server-side VLM captioner (`imageDescriptions`),
 *    so `composer-*` is explicitly excluded from image compression.
 */

import { bytesToBase64 } from './png.js';
import { getAllowedModelBases, isModelInScope } from './applicability.js';
import { renderTextToPngs, type RenderedImage } from './render.js';
import { factSheetText, factSheetTextFromTokens, type FactSheetFormat } from './factsheet.js';
import { resolveGptProfile } from './gpt-model-profiles.js';
import { prepareImagedRenderText } from './openai.js';
import { visionTokens } from './vision-cost.js';
import type { ProxyEvent } from './proxy.js';
import type { TransformInfo } from './transform.js';

// ---------- Constants & profile ----------

export const CURSOR_AGENT_RUN_PATH = '/agent.v1.AgentService/Run';

/** Hard cap: Cursor downscales or re-encodes anything larger. Font, columns and page
 *  height come from the model's shared pxpipe profile. */
export const CURSOR_MAX_DIM_PX = 1024;
/** Minimum char length before considering image compression. */
export const CURSOR_MIN_CHARS = 2400;
/** Minimum char length for outbound UserMessage.text compression. */
export const CURSOR_USER_MSG_MIN_CHARS = 3200;
/** Require at least 15% net token reduction (textTokens / imageTokens >= 1.15). */
export const CURSOR_PROFIT_RATIO = 1.15;
/** Max PNG pages per compressed multi-image block (MCP, KV blob, UserMessage). */
export const CURSOR_MAX_PAGES_PER_BLOCK = 4;


/** Uppercase hex runs, which the shared fact-sheet patterns skip and Grok misreads from pixels. */
const CURSOR_UPPER_HEX = /\b(?=[0-9A-F]*\d)(?=[0-9A-F]*[A-F])[0-9A-F]{7,64}\b/g;

/** Exact-value text sent beside every image: pxpipe's shared fact sheet, plus the
 *  uppercase hex runs its patterns skip. Best effort: pattern-based and capped. */
export function cursorFactSheet(content: string, format: FactSheetFormat): string {
  const sheet = factSheetText(content, format);
  const extra = [...new Set(content.match(CURSOR_UPPER_HEX) ?? [])].filter((t) => !sheet.includes(t));
  return [sheet, extra.length ? factSheetTextFromTokens(extra.slice(0, 96)) : ''].filter(Boolean).join('\n');
}

export const CONNECT_FLAG_COMPRESSED = 0x01;
export const CONNECT_FLAG_END_STREAM = 0x02;

// ---------- Lossless protobuf micro-codec ----------

export const WIRE_VARINT = 0;
export const WIRE_FIXED64 = 1;
export const WIRE_LEN = 2;
export const WIRE_FIXED32 = 5;

export interface ProtoField {
  num: number;
  wire: number;
  /** Raw encoded bytes of this field (tag + payload), enabling lossless pass-through. */
  raw: Uint8Array;
  /** For WIRE_VARINT: decoded unsigned bigint. */
  varint?: bigint;
  /** For WIRE_LEN / WIRE_FIXED32 / WIRE_FIXED64: payload bytes (without tag/length). */
  bytes?: Uint8Array;
}

export function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

export function encodeVarint(val: number | bigint): Uint8Array {
  let n = typeof val === 'bigint' ? val : BigInt(val);
  if (n < 0n) n = BigInt.asUintN(64, n);
  const out: number[] = [];
  do {
    let b = Number(n & 0x7fn);
    n >>= 7n;
    if (n > 0n) b |= 0x80;
    out.push(b);
  } while (n > 0n);
  return new Uint8Array(out);
}

export function fVarint(num: number, val: number | bigint): Uint8Array {
  return concatBytes([encodeVarint((BigInt(num) << 3n) | BigInt(WIRE_VARINT)), encodeVarint(val)]);
}

export function fBytes(num: number, data: Uint8Array): Uint8Array {
  return concatBytes([
    encodeVarint((BigInt(num) << 3n) | BigInt(WIRE_LEN)),
    encodeVarint(data.byteLength),
    data,
  ]);
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: false });

export function fStr(num: number, str: string): Uint8Array {
  return fBytes(num, textEncoder.encode(str));
}

export function fMsg(num: number, parts: Uint8Array | readonly Uint8Array[]): Uint8Array {
  const body = parts instanceof Uint8Array ? parts : concatBytes(parts);
  return fBytes(num, body);
}

/**
 * Decode a protobuf message into a flat list of fields while preserving exact
 * raw slices for every field. Returns `null` if the wire bytes are malformed
 * (so callers fail open and forward the original bytes untouched).
 */
export function decodeProtoFields(buf: Uint8Array): ProtoField[] | null {
  const fields: ProtoField[] = [];
  let i = 0;
  while (i < buf.byteLength) {
    const start = i;
    let tag = 0n;
    let shift = 0n;
    let done = false;
    while (i < buf.byteLength) {
      const b = buf[i++]!;
      tag |= BigInt(b & 0x7f) << shift;
      if ((b & 0x80) === 0) {
        done = true;
        break;
      }
      shift += 7n;
      if (shift > 63n) return null;
    }
    if (!done) return null;
    const num = Number(tag >> 3n);
    const wire = Number(tag & 7n);
    if (num <= 0) return null;

    if (wire === WIRE_VARINT) {
      let v = 0n;
      shift = 0n;
      let vDone = false;
      while (i < buf.byteLength) {
        const b = buf[i++]!;
        v |= BigInt(b & 0x7f) << shift;
        if ((b & 0x80) === 0) {
          vDone = true;
          break;
        }
        shift += 7n;
        if (shift > 63n) return null;
      }
      if (!vDone) return null;
      fields.push({ num, wire, raw: buf.subarray(start, i), varint: v });
    } else if (wire === WIRE_FIXED64) {
      if (i + 8 > buf.byteLength) return null;
      const bytes = buf.subarray(i, i + 8);
      i += 8;
      fields.push({ num, wire, raw: buf.subarray(start, i), bytes });
    } else if (wire === WIRE_LEN) {
      let len = 0n;
      shift = 0n;
      let lDone = false;
      while (i < buf.byteLength) {
        const b = buf[i++]!;
        len |= BigInt(b & 0x7f) << shift;
        if ((b & 0x80) === 0) {
          lDone = true;
          break;
        }
        shift += 7n;
        if (shift > 35n) return null;
      }
      if (!lDone) return null;
      const n = Number(len);
      if (!Number.isSafeInteger(n) || n < 0 || i + n > buf.byteLength) return null;
      const bytes = buf.subarray(i, i + n);
      i += n;
      fields.push({ num, wire, raw: buf.subarray(start, i), bytes });
    } else if (wire === WIRE_FIXED32) {
      if (i + 4 > buf.byteLength) return null;
      const bytes = buf.subarray(i, i + 4);
      i += 4;
      fields.push({ num, wire, raw: buf.subarray(start, i), bytes });
    } else {
      // Unknown/deprecated wire type (groups 3/4, or 6/7) — fail open.
      return null;
    }
  }
  return fields;
}

export function encodeProtoFields(fields: readonly ProtoField[]): Uint8Array {
  return concatBytes(fields.map((f) => f.raw));
}

export function getFirstField(fields: readonly ProtoField[], num: number): ProtoField | undefined {
  return fields.find((f) => f.num === num);
}

export function fieldAsString(field: ProtoField | undefined): string | undefined {
  if (!field || field.wire !== WIRE_LEN || !field.bytes) return undefined;
  return textDecoder.decode(field.bytes);
}

/**
 * Rebuild a message preserving all untouched fields verbatim, dropping fields
 * in `dropNums`, and appending `additions`.
 */
export function spliceProtoFields(
  fields: readonly ProtoField[],
  dropNums: ReadonlySet<number>,
  additions: readonly Uint8Array[],
): Uint8Array {
  const kept: Uint8Array[] = [];
  for (const f of fields) {
    if (!dropNums.has(f.num)) kept.push(f.raw);
  }
  for (const a of additions) kept.push(a);
  return concatBytes(kept);
}

// ---------- Connect-RPC 5-byte streaming framer ----------

export interface ConnectFrame {
  flags: number;
  payload: Uint8Array;
}

export function encodeConnectFrame(payload: Uint8Array, flags = 0): Uint8Array {
  const out = new Uint8Array(5 + payload.byteLength);
  out[0] = flags & 0xff;
  const view = new DataView(out.buffer, out.byteOffset, 5);
  view.setUint32(1, payload.byteLength, false);
  out.set(payload, 5);
  return out;
}

/**
 * Incremental parser for Connect-RPC streaming envelopes across arbitrary chunk
 * boundaries.
 */
export class ConnectFrameParser {
  private buf: Uint8Array = new Uint8Array(0);

  push(chunk: Uint8Array): ConnectFrame[] {
    if (chunk.byteLength === 0) return [];
    this.buf = this.buf.byteLength === 0 ? chunk : concatBytes([this.buf, chunk]);
    const frames: ConnectFrame[] = [];
    let off = 0;
    while (this.buf.byteLength - off >= 5) {
      const flags = this.buf[off]!;
      const view = new DataView(this.buf.buffer, this.buf.byteOffset + off, 5);
      const len = view.getUint32(1, false);
      if (this.buf.byteLength - off < 5 + len) break;
      const payload = this.buf.subarray(off + 5, off + 5 + len);
      frames.push({ flags, payload });
      off += 5 + len;
    }
    if (off > 0) {
      this.buf = off === this.buf.byteLength ? new Uint8Array(0) : this.buf.slice(off);
    }
    return frames;
  }

  get pendingBytes(): number {
    return this.buf.byteLength;
  }

  drainPending(): Uint8Array {
    const rem = this.buf;
    this.buf = new Uint8Array(0);
    return rem;
  }
}

// ---------- Rendering & profitability gate ----------

export function estimateCursorTextTokens(chars: number): number {
  return Math.ceil(chars / 4);
}

export interface RenderedBlockResult {
  pages: RenderedImage[];
  origChars: number;
  baselineImagedTokens: number;
  imageTokens: number;
  imageBytes: number;
  imagePixels: number;
  droppedChars: number;
  /** Exact values to send as text beside the pages; '' when there are none. */
  sheet: string;
}

export interface RenderGateOptions {
  /** Selects the shared pxpipe render profile. */
  model?: string;
  minChars?: number;
  maxPages?: number;
  profitRatio?: number;
  cols?: number;
  maxHeightPx?: number;
}

/**
 * Render `text` with the model's pxpipe profile into Cursor-safe PNG page(s)
 * and apply the break-even gate, counting the fact sheet. Returns `null` if the
 * block is too small, exceeds `maxPages`, or does not save tokens.
 */
export async function renderCursorBlock(
  text: string,
  opts: RenderGateOptions = {},
): Promise<RenderedBlockResult | null> {
  const minChars = opts.minChars ?? CURSOR_MIN_CHARS;
  const maxPages = opts.maxPages ?? CURSOR_MAX_PAGES_PER_BLOCK;
  const profitRatio = opts.profitRatio ?? CURSOR_PROFIT_RATIO;
  const profile = resolveGptProfile(opts.model);
  const cols = opts.cols ?? profile.stripCols;
  const maxHeightPx = Math.min(CURSOR_MAX_DIM_PX, opts.maxHeightPx ?? profile.maxHeightPx);

  if (text.length < minChars) return null;

  const pages = await renderTextToPngs(
    prepareImagedRenderText(text, profile.history.reflow ?? true),
    cols,
    profile.style,
    maxHeightPx,
  );
  if (pages.length === 0 || pages.length > maxPages) return null;

  let imageTokens = 0;
  let imageBytes = 0;
  let imagePixels = 0;
  let droppedChars = 0;
  for (const p of pages) {
    if (p.width > CURSOR_MAX_DIM_PX || p.height > CURSOR_MAX_DIM_PX) return null;
    imageTokens += visionTokens(profile, p.width, p.height);
    imageBytes += p.png.byteLength;
    imagePixels += p.width * p.height;
    droppedChars += p.droppedChars ?? 0;
  }

  const baselineImagedTokens = estimateCursorTextTokens(text.length);
  const sheet = cursorFactSheet(text, profile.factSheetFormat);
  const sheetTokens = sheet ? estimateCursorTextTokens(sheet.length) : 0;
  if (baselineImagedTokens < (imageTokens + sheetTokens) * profitRatio) return null;

  return {
    pages,
    origChars: text.length,
    baselineImagedTokens,
    imageTokens,
    imageBytes,
    imagePixels,
    droppedChars,
    sheet,
  };
}

function bytesToHex(buf: Uint8Array): string {
  const hex = new Array<string>(buf.byteLength);
  for (let i = 0; i < buf.byteLength; i++) {
    hex[i] = buf[i]!.toString(16).padStart(2, '0');
  }
  return hex.join('');
}

function randomUuidFallback(): string {
  if (typeof globalThis.crypto?.randomUUID === 'function') {
    return globalThis.crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  for (let i = 0; i < 16; i++) bytes[i] = Math.floor(Math.random() * 256);
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const h = bytesToHex(bytes);
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

// ---------- Per-stream Cursor AgentSession transformer ----------

export interface KvRewriteCacheEntry {
  bytes: Uint8Array;
  origChars: number;
  imageCount: number;
  imageBytes: number;
  imagePixels: number;
  imageTokens: number;
  baselineImagedTokens: number;
  nativeInjectedTokens: number;
}

export interface CursorAgentSessionOptions {
  /** Kill switch: when false, observe telemetry only and never mutate frames. */
  enabled?: boolean;
  /** Model scope to compress. Defaults to pxpipe's own scope (dashboard / PXPIPE_MODELS). */
  modelBases?: readonly string[];
  /** Override profitability/size thresholds (mainly for unit tests). */
  minChars?: number;
  userMsgMinChars?: number;
  maxPagesPerBlock?: number;
  /** Optional shared KV rewrite cache across turns in a warp process. */
  kvRewriteCache?: Map<string, KvRewriteCacheEntry>;
  /** Target host for logging/telemetry (e.g. `agentn.global.api5.cursor.sh`). */
  host?: string;
}

export interface CursorTurnUsage {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  reasoningTokens: number;
}

/**
 * Stateful bidirectional Connect-RPC session for one `/agent.v1.AgentService/Run`
 * stream. Transforms outbound `AgentClientMessage` payloads and observes inbound
 * `AgentServerMessage` payloads to accumulate real token usage and compression
 * stats.
 */
export class CursorAgentSession {
  readonly host: string;
  private enabled: boolean;
  private modelBases: readonly string[];
  private readonly minChars: number;
  private readonly userMsgMinChars: number;
  private readonly maxPagesPerBlock: number;
  private readonly kvRewriteCache: Map<string, KvRewriteCacheEntry>;

  /** Tracks `kv_server_message.id -> requested blobIdHex` for stable caching. */
  private readonly pendingGetBlobs = new Map<string, string>();
  /**
   * Exec ids of reads the model asked for. The edit tool issues its own read over
   * the same RPC and rejects `data` as binary. In observed traffic only the
   * model's read carries ReadArgs field 8, so anything else stays plain text.
   */
  private readonly modelReadIds = new Set<string>();

  model: string | undefined;
  routedModel: string | undefined;
  conversationId: string | undefined;
  compressible = false;
  skipReason: string | undefined;

  // Accumulated compression stats for this stream
  origChars = 0;
  compressedChars = 0;
  imageCount = 0;
  toolResultImgs = 0;
  historyImgs = 0;
  imageBytes = 0;
  imagePixels = 0;
  imageTokens = 0;
  baselineImagedTokens = 0;
  nativeInjectedTokens = 0;
  droppedChars = 0;
  transformMs = 0;
  readonly imagePngs: Uint8Array[] = [];
  readonly imageSources: string[] = [];

  usage: CursorTurnUsage | undefined;
  endStreamError: string | undefined;

  constructor(opts: CursorAgentSessionOptions = {}) {
    this.host = opts.host ?? 'agentn.global.api5.cursor.sh';
    this.enabled = opts.enabled ?? true;
    this.modelBases = opts.modelBases ?? getAllowedModelBases();
    this.minChars = opts.minChars ?? CURSOR_MIN_CHARS;
    this.userMsgMinChars = opts.userMsgMinChars ?? CURSOR_USER_MSG_MIN_CHARS;
    this.maxPagesPerBlock = opts.maxPagesPerBlock ?? CURSOR_MAX_PAGES_PER_BLOCK;
    this.kvRewriteCache = opts.kvRewriteCache ?? new Map<string, KvRewriteCacheEntry>();
  }

  /** Apply the daemon's current model selection before the first `run_request`. */
  setModelBases(bases: readonly string[]): void {
    this.modelBases = bases;
  }

  /** Update kill-switch state before the first `run_request` frame is processed. */
  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  /** Observe an uncompressed `AgentServerMessage` protobuf payload (read-only). */
  observeServerMessage(payload: Uint8Array): void {
    const execMsg = getFirstField(decodeProtoFields(payload) ?? [], 2)?.bytes;
    const execFields = execMsg ? decodeProtoFields(execMsg) : null;
    const readArgsBytes = execFields ? getFirstField(execFields, 7)?.bytes : undefined;
    if (execFields && readArgsBytes) {
      const execId = String(getFirstField(execFields, 1)?.varint ?? 0n);
      const readArgs = decodeProtoFields(readArgsBytes);
      if (readArgs && getFirstField(readArgs, 8)) this.modelReadIds.add(execId);
      else this.modelReadIds.delete(execId);
    }

    const top = decodeProtoFields(payload);
    if (!top) return;

    // 4 = kv_server_message
    const kvF = getFirstField(top, 4);
    if (kvF?.bytes) {
      const kv = decodeProtoFields(kvF.bytes);
      if (kv) {
        const id = getFirstField(kv, 1)?.varint;
        const getArgs = getFirstField(kv, 2);
        if (id !== undefined && getArgs?.bytes) {
          const ga = decodeProtoFields(getArgs.bytes);
          const blobId = ga ? getFirstField(ga, 1)?.bytes : undefined;
          if (blobId && blobId.byteLength > 0) {
            this.pendingGetBlobs.set(id.toString(), bytesToHex(blobId));
          }
        }
      }
    }

    // 1 = interaction_update
    const iuF = getFirstField(top, 1);
    if (iuF?.bytes) {
      const iu = decodeProtoFields(iuF.bytes);
      if (!iu) return;

      // 24 = routed_model { 1 display_name }
      const rmF = getFirstField(iu, 24);
      if (rmF?.bytes) {
        const rm = decodeProtoFields(rmF.bytes);
        const dn = rm ? fieldAsString(getFirstField(rm, 1)) : undefined;
        if (dn) this.routedModel = dn;
      }

      // 14 = turn_ended { 1 input_tokens, 2 output_tokens, 3 cache_read_tokens, 4 cache_write_tokens, 5 reasoning_tokens }
      const teF = getFirstField(iu, 14);
      if (teF?.bytes) {
        const te = decodeProtoFields(teF.bytes);
        if (te) {
          this.usage = {
            inputTokens: Number(getFirstField(te, 1)?.varint ?? 0n),
            outputTokens: Number(getFirstField(te, 2)?.varint ?? 0n),
            cacheReadTokens: Number(getFirstField(te, 3)?.varint ?? 0n),
            cacheWriteTokens: Number(getFirstField(te, 4)?.varint ?? 0n),
            reasoningTokens: Number(getFirstField(te, 5)?.varint ?? 0n),
          };
        }
      }
    }
  }

  /** Observe a Connect-RPC end-stream trailer payload (JSON). */
  observeEndStreamTrailer(payload: Uint8Array): void {
    const text = textDecoder.decode(payload).trim();
    if (!text || text === '{}') return;
    try {
      const parsed = JSON.parse(text) as { error?: { code?: string; message?: string } };
      if (parsed.error) {
        this.endStreamError = `${parsed.error.code ?? 'error'}: ${parsed.error.message ?? ''}`.trim();
      }
    } catch {
      this.endStreamError = text.slice(0, 240);
    }
  }

  /**
   * Transform an uncompressed `AgentClientMessage` protobuf payload.
   * Always fails open: any parse mismatch returns the original `payload` untouched.
   */
  async transformClientMessage(payload: Uint8Array): Promise<{ payload: Uint8Array; modified: boolean }> {
    const t0 = performance.now();
    try {
      const top = decodeProtoFields(payload);
      if (!top) return { payload, modified: false };

      // 1 = run_request
      const runReqF = getFirstField(top, 1);
      if (runReqF?.bytes) {
        const res = await this.handleRunRequest(runReqF.bytes);
        if (!res.modified) return { payload, modified: false };
        const rebuilt = spliceProtoFields(top, new Set([1]), [fMsg(1, res.bytes)]);
        this.transformMs += Math.round(performance.now() - t0);
        return { payload: rebuilt, modified: true };
      }

      if (!this.compressible) return { payload, modified: false };

      // 2 = exec_client_message
      const execF = getFirstField(top, 2);
      if (execF?.bytes) {
        const res = await this.handleExecClientMessage(execF.bytes);
        if (!res.modified) return { payload, modified: false };
        const rebuilt = spliceProtoFields(top, new Set([2]), [fMsg(2, res.bytes)]);
        this.transformMs += Math.round(performance.now() - t0);
        return { payload: rebuilt, modified: true };
      }

      // 3 = kv_client_message
      const kvF = getFirstField(top, 3);
      if (kvF?.bytes) {
        const res = await this.handleKvClientMessage(kvF.bytes);
        if (!res.modified) return { payload, modified: false };
        const rebuilt = spliceProtoFields(top, new Set([3]), [fMsg(3, res.bytes)]);
        this.transformMs += Math.round(performance.now() - t0);
        return { payload: rebuilt, modified: true };
      }

      return { payload, modified: false };
    } catch {
      return { payload, modified: false };
    }
  }

  private recordCompressed(
    res: RenderedBlockResult,
    stubChars: number,
    sourceText: string,
    bucket: 'user' | 'tool' | 'history',
  ): void {
    this.origChars += res.origChars;
    this.compressedChars += res.origChars;
    this.imageCount += res.pages.length;
    if (bucket === 'tool') this.toolResultImgs += res.pages.length;
    if (bucket === 'history') this.historyImgs += res.pages.length;
    this.imageBytes += res.imageBytes;
    this.imagePixels += res.imagePixels;
    this.imageTokens += res.imageTokens;
    this.baselineImagedTokens += res.baselineImagedTokens;
    this.nativeInjectedTokens += estimateCursorTextTokens(stubChars);
    this.droppedChars += res.droppedChars;
    for (const p of res.pages) {
      if (this.imagePngs.length < 16) {
        this.imagePngs.push(p.png);
        this.imageSources.push(sourceText.slice(0, 65536));
      }
    }
  }

  private async handleRunRequest(bytes: Uint8Array): Promise<{ bytes: Uint8Array; modified: boolean }> {
    const req = decodeProtoFields(bytes);
    if (!req) return { bytes, modified: false };

    // Extract model_id from requested_model (9) or model_details (3)
    const reqModelF = getFirstField(req, 9);
    const modelDetailsF = getFirstField(req, 3);
    const modelFromRequested = reqModelF?.bytes
      ? fieldAsString(getFirstField(decodeProtoFields(reqModelF.bytes) ?? [], 1))
      : undefined;
    const modelFromDetails = modelDetailsF?.bytes
      ? fieldAsString(getFirstField(decodeProtoFields(modelDetailsF.bytes) ?? [], 1))
      : undefined;
    this.model = modelFromRequested || modelFromDetails;
    this.conversationId = fieldAsString(getFirstField(req, 5));

    if (!this.enabled) {
      this.compressible = false;
      this.skipReason = 'disabled';
      return { bytes, modified: false };
    }

    if (!isModelInScope(this.model, this.modelBases)) {
      this.compressible = false;
      this.skipReason = 'unsupported_model';
      return { bytes, modified: false };
    }
    this.compressible = true;

    // Hook 3: Bulk outbound UserMessage.text -> SelectedImage(s)
    // AgentRunRequest.action (2) -> ConversationAction.user_message_action (1) -> UserMessageAction.user_message (1)
    const actionF = getFirstField(req, 2);
    if (!actionF?.bytes) return { bytes, modified: false };
    const action = decodeProtoFields(actionF.bytes);
    if (!action) return { bytes, modified: false };
    const umaF = getFirstField(action, 1);
    if (!umaF?.bytes) return { bytes, modified: false };
    const uma = decodeProtoFields(umaF.bytes);
    if (!uma) return { bytes, modified: false };
    const umF = getFirstField(uma, 1);
    if (!umF?.bytes) return { bytes, modified: false };
    const um = decodeProtoFields(umF.bytes);
    if (!um) return { bytes, modified: false };

    const userText = fieldAsString(getFirstField(um, 1));
    if (!userText || userText.length < this.userMsgMinChars) {
      return { bytes, modified: false };
    }

    // Do not disturb a user message that already carries native images
    const existingCtxF = getFirstField(um, 3);
    if (existingCtxF?.bytes) {
      const existingCtx = decodeProtoFields(existingCtxF.bytes);
      if (existingCtx && getFirstField(existingCtx, 1)) {
        return { bytes, modified: false };
      }
    }

    const rendered = await renderCursorBlock(userText, {
      model: this.model,
      minChars: this.userMsgMinChars,
      maxPages: this.maxPagesPerBlock,
    });
    if (!rendered) return { bytes, modified: false };

    const selectedImages = rendered.pages.map((p, idx) =>
      fMsg(1, [
        fStr(2, randomUuidFallback()),
        fStr(3, `pxpipe-user-p${idx + 1}.png`),
        fMsg(4, [fVarint(1, p.width), fVarint(2, p.height)]),
        fStr(7, 'image/png'),
        fBytes(8, p.png), // SelectedImage.data = 8
      ]),
    );

    const nextSelectedCtx = existingCtxF?.bytes
      ? concatBytes([existingCtxF.bytes, ...selectedImages])
      : concatBytes(selectedImages);

    const stub = `[pxpipe: ${rendered.pages.length} rendered page(s) of the user prompt (${userText.length} chars) are attached as image(s). Read all attached images carefully and follow the instructions inside them.]` +
            (rendered.sheet ? `\n${rendered.sheet}` : '');
    const nextUm = spliceProtoFields(um, new Set([1, 3]), [fStr(1, stub), fMsg(3, nextSelectedCtx)]);
    const nextUma = spliceProtoFields(uma, new Set([1]), [fMsg(1, nextUm)]);
    const nextAction = spliceProtoFields(action, new Set([1]), [fMsg(1, nextUma)]);
    const nextReq = spliceProtoFields(req, new Set([2]), [fMsg(2, nextAction)]);

    this.recordCompressed(rendered, stub.length, userText, 'user');
    return { bytes: nextReq, modified: true };
  }

  private async handleExecClientMessage(bytes: Uint8Array): Promise<{ bytes: Uint8Array; modified: boolean }> {
    const exec = decodeProtoFields(bytes);
    if (!exec) return { bytes, modified: false };

    // Hook 1: ExecClientMessage.read_result (7) -> ReadResult.success (1) -> ReadSuccess
    const readResF = getFirstField(exec, 7);
    if (readResF?.bytes && this.modelReadIds.delete(String(getFirstField(exec, 1)?.varint ?? 0n))) {
      const readRes = decodeProtoFields(readResF.bytes);
      const readSuccessF = readRes ? getFirstField(readRes, 1) : undefined;
      if (readRes && readSuccessF?.bytes) {
        const rs = decodeProtoFields(readSuccessF.bytes);
        if (rs) {
          const contentF = getFirstField(rs, 2);
          const alreadyData = getFirstField(rs, 5);
          const content = fieldAsString(contentF);
          if (content && !alreadyData && content.length >= this.minChars) {
            // ReadSuccess.data (5) holds a single PNG; only swap if the entire
            // read fits cleanly on 1 Cursor-safe page (<= 1024x1024) with net win.
            const rendered = await renderCursorBlock(content, {
              model: this.model,
              minChars: this.minChars,
              maxPages: 1,
            });
            // ReadSuccess.data (5) holds a single PNG; only swap if the entire
          // read fits on one page.
          if (rendered && rendered.pages.length === 1) {
            const sheet = rendered.sheet;
            const png = rendered.pages[0]!.png;
              // Replace field 2 (content) with field 5 (data); keep lines, etc.
              // ReadSuccess has no free-text slot beside `data`, so the exact values
              // ride on field 1 (path), which the model is shown.
              const replaced = [fBytes(5, png)];
              if (sheet) replaced.unshift(fStr(1, `${fieldAsString(getFirstField(rs, 1))}\n${sheet}`));
              const nextRs = spliceProtoFields(rs, new Set(sheet ? [1, 2, 5] : [2, 5]), replaced);
              const nextReadRes = spliceProtoFields(readRes, new Set([1]), [fMsg(1, nextRs)]);
              const nextExec = spliceProtoFields(exec, new Set([7]), [fMsg(7, nextReadRes)]);
              this.recordCompressed(rendered, sheet.length, content, 'tool');
              return { bytes: nextExec, modified: true };
            }
          }
        }
      }
      return { bytes, modified: false };
    }

    // Hook 2: ExecClientMessage.mcp_result (11) -> McpResult.success (1) -> McpSuccess
    const mcpResF = getFirstField(exec, 11);
    if (mcpResF?.bytes) {
      const mcpRes = decodeProtoFields(mcpResF.bytes);
      const mcpSuccessF = mcpRes ? getFirstField(mcpRes, 1) : undefined;
      if (mcpRes && mcpSuccessF?.bytes) {
        const ms = decodeProtoFields(mcpSuccessF.bytes);
        if (ms) {
          let changed = false;
          const rebuiltItems: Uint8Array[] = [];
          const otherFields: ProtoField[] = [];
          for (const field of ms) {
            if (field.num !== 1 || !field.bytes) {
              otherFields.push(field);
              continue;
            }
            const item = decodeProtoFields(field.bytes);
            const textContentF = item ? getFirstField(item, 1) : undefined;
            const textStr = textContentF?.bytes
              ? fieldAsString(getFirstField(decodeProtoFields(textContentF.bytes) ?? [], 1))
              : undefined;
            if (textStr && textStr.length >= this.minChars) {
              const rendered = await renderCursorBlock(textStr, {
                model: this.model,
                minChars: this.minChars,
                maxPages: this.maxPagesPerBlock,
              });
              if (rendered) {
                changed = true;
                if (rendered.sheet) rebuiltItems.push(fMsg(1, fMsg(1, fStr(1, rendered.sheet))));
                for (const p of rendered.pages) {
                  // McpToolResultContentItem.image (2) -> McpImageContent { data=1, mime_type=2 }
                  rebuiltItems.push(fMsg(1, fMsg(2, [fBytes(1, p.png), fStr(2, 'image/png')])));
                }
                this.recordCompressed(rendered, rendered.sheet.length, textStr, 'tool');
                continue;
              }
            }
            rebuiltItems.push(field.raw);
          }
          if (changed) {
            const nextMs = concatBytes([...otherFields.map((f) => f.raw), ...rebuiltItems]);
            const nextMcpRes = spliceProtoFields(mcpRes, new Set([1]), [fMsg(1, nextMs)]);
            const nextExec = spliceProtoFields(exec, new Set([11]), [fMsg(11, nextMcpRes)]);
            return { bytes: nextExec, modified: true };
          }
        }
      }
    }

    return { bytes, modified: false };
  }

  private async handleKvClientMessage(bytes: Uint8Array): Promise<{ bytes: Uint8Array; modified: boolean }> {
    const kv = decodeProtoFields(bytes);
    if (!kv) return { bytes, modified: false };

    // KvClientMessage { 1 id, 2 get_blob_result { 1 blob_data } }
    const id = getFirstField(kv, 1)?.varint;
    const getResF = getFirstField(kv, 2);
    if (!getResF?.bytes) return { bytes, modified: false };

    const getRes = decodeProtoFields(getResF.bytes);
    const blobDataF = getRes ? getFirstField(getRes, 1) : undefined;
    if (!getRes || !blobDataF?.bytes || blobDataF.bytes.byteLength < this.minChars) {
      return { bytes, modified: false };
    }

    // Fast ASCII prefix sniff: only JSON object blobs (`{"role":...`) are eligible
    if (blobDataF.bytes[0] !== 0x7b /* '{' */) return { bytes, modified: false };

    const blobIdHex = id !== undefined ? this.pendingGetBlobs.get(id.toString()) : undefined;
    if (id !== undefined) this.pendingGetBlobs.delete(id.toString());

    if (blobIdHex) {
      const cached = this.kvRewriteCache.get(`${this.model}:${blobIdHex}`);
      if (cached) {
        this.origChars += cached.origChars;
        this.compressedChars += cached.origChars;
        this.imageCount += cached.imageCount;
        this.historyImgs += cached.imageCount;
        this.imageBytes += cached.imageBytes;
        this.imagePixels += cached.imagePixels;
        this.imageTokens += cached.imageTokens;
        this.baselineImagedTokens += cached.baselineImagedTokens;
        this.nativeInjectedTokens += cached.nativeInjectedTokens;
        const nextGetRes = spliceProtoFields(getRes, new Set([1]), [fBytes(1, cached.bytes)]);
        const nextKv = spliceProtoFields(kv, new Set([2]), [fMsg(2, nextGetRes)]);
        return { bytes: nextKv, modified: true };
      }
    }

    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(textDecoder.decode(blobDataF.bytes)) as Record<string, unknown>;
    } catch {
      return { bytes, modified: false };
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return { bytes, modified: false };
    }

    const beforeOrig = this.origChars;
    const beforeImgCount = this.imageCount;
    const beforeImgBytes = this.imageBytes;
    const beforeImgPixels = this.imagePixels;
    const beforeImgTokens = this.imageTokens;
    const beforeBaseTokens = this.baselineImagedTokens;
    const beforeInjected = this.nativeInjectedTokens;

    let rewrittenJson: string | null = null;

    if (parsed.role === 'tool' && Array.isArray(parsed.content)) {
      rewrittenJson = await this.rewriteKvToolBlob(parsed);
    } else if (parsed.role === 'user') {
      rewrittenJson = await this.rewriteKvUserBlob(parsed);
    }

    if (!rewrittenJson) return { bytes, modified: false };

    const rewrittenBytes = textEncoder.encode(rewrittenJson);
    if (blobIdHex) {
      // Bound cache size to avoid unbounded memory in very long warp sessions
      if (this.kvRewriteCache.size >= 512) {
        const oldest = this.kvRewriteCache.keys().next().value;
        if (oldest !== undefined) this.kvRewriteCache.delete(oldest);
      }
      this.kvRewriteCache.set(`${this.model}:${blobIdHex}`, {
        bytes: rewrittenBytes,
        origChars: this.origChars - beforeOrig,
        imageCount: this.imageCount - beforeImgCount,
        imageBytes: this.imageBytes - beforeImgBytes,
        imagePixels: this.imagePixels - beforeImgPixels,
        imageTokens: this.imageTokens - beforeImgTokens,
        baselineImagedTokens: this.baselineImagedTokens - beforeBaseTokens,
        nativeInjectedTokens: this.nativeInjectedTokens - beforeInjected,
      });
    }

    const nextGetRes = spliceProtoFields(getRes, new Set([1]), [fBytes(1, rewrittenBytes)]);
    const nextKv = spliceProtoFields(kv, new Set([2]), [fMsg(2, nextGetRes)]);
    return { bytes: nextKv, modified: true };
  }

  private async rewriteKvToolBlob(parsed: Record<string, unknown>): Promise<string | null> {
    const content = parsed.content as unknown[];
    let changed = false;
    const nextContent: unknown[] = [];

    for (const item of content) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        nextContent.push(item);
        continue;
      }
      const rec = item as Record<string, unknown>;
      const hasExistingImages =
        Array.isArray(rec.experimental_content) &&
        rec.experimental_content.some(
          (c) => c && typeof c === 'object' && (c as Record<string, unknown>).type === 'image',
        );

      if (
        rec.type === 'tool-result' &&
        !hasExistingImages &&
        typeof rec.result === 'string' &&
        rec.result.length >= this.minChars
      ) {
        const rendered = await renderCursorBlock(rec.result, {
          model: this.model,
          minChars: this.minChars,
          maxPages: this.maxPagesPerBlock,
        });
        if (rendered) {
          changed = true;
          const toolName = typeof rec.toolName === 'string' ? rec.toolName : 'tool';
          const stub = `[pxpipe: ${rendered.pages.length} rendered page(s) of ${toolName} output (${rec.result.length} chars) attached as image(s)]` +
            (rendered.sheet ? `\n${rendered.sheet}` : '');
          const expContent = rendered.pages.map((p) => ({
            type: 'image',
            data: bytesToBase64(p.png),
            mimeType: 'image/png',
          }));
          nextContent.push({
            ...rec,
            result: stub,
            experimental_content: expContent,
          });
          this.recordCompressed(rendered, stub.length, rec.result, 'history');
          continue;
        }
      }
      nextContent.push(item);
    }

    if (!changed) return null;
    return JSON.stringify({ ...parsed, content: nextContent });
  }

  private async rewriteKvUserBlob(parsed: Record<string, unknown>): Promise<string | null> {
    const content = parsed.content;
    if (typeof content === 'string') {
      // Never touch Cursor's workspace setup blob (`<user_info>...`)
      if (content.includes('<user_info>') || content.length < this.userMsgMinChars) {
        return null;
      }
      const rendered = await renderCursorBlock(content, {
        model: this.model,
        minChars: this.userMsgMinChars,
        maxPages: this.maxPagesPerBlock,
      });
      if (!rendered) return null;

      const stub = `[pxpipe: ${rendered.pages.length} rendered page(s) of prior user message (${content.length} chars) attached as image(s)]` +
            (rendered.sheet ? `\n${rendered.sheet}` : '');
      const parts: unknown[] = rendered.pages.map((p) => ({
        type: 'image',
        image: { __type: 'Uint8Array', hex: bytesToHex(p.png) },
      }));
      parts.push({ type: 'text', text: stub });
      this.recordCompressed(rendered, stub.length, content, 'history');
      return JSON.stringify({ ...parsed, content: parts });
    }

    if (Array.isArray(content)) {
      const alreadyHasImage = content.some(
        (c) => c && typeof c === 'object' && (c as Record<string, unknown>).type === 'image',
      );
      if (alreadyHasImage) return null;

      let changed = false;
      const nextContent: unknown[] = [];
      for (const item of content) {
        if (
          item &&
          typeof item === 'object' &&
          (item as Record<string, unknown>).type === 'text' &&
          typeof (item as Record<string, unknown>).text === 'string'
        ) {
          const text = (item as Record<string, unknown>).text as string;
          if (!text.includes('<user_info>') && text.length >= this.userMsgMinChars) {
            const rendered = await renderCursorBlock(text, {
              model: this.model,
              minChars: this.userMsgMinChars,
              maxPages: this.maxPagesPerBlock,
            });
            if (rendered) {
              changed = true;
              const stub = `[pxpipe: ${rendered.pages.length} rendered page(s) of prior user message (${text.length} chars) attached as image(s)]` +
            (rendered.sheet ? `\n${rendered.sheet}` : '');
              for (const p of rendered.pages) {
                nextContent.push({
                  type: 'image',
                  image: { __type: 'Uint8Array', hex: bytesToHex(p.png) },
                });
              }
              nextContent.push({ type: 'text', text: stub });
              this.recordCompressed(rendered, stub.length, text, 'history');
              continue;
            }
          }
        }
        nextContent.push(item);
      }
      if (!changed) return null;
      return JSON.stringify({ ...parsed, content: nextContent });
    }

    return null;
  }

  /** Build a standard pxpipe `ProxyEvent` for dashboard + `events.jsonl` ingestion. */
  toProxyEvent(status: number, durationMs: number, firstByteMs?: number): ProxyEvent {
    const compressed = this.imageCount > 0;
    const info: TransformInfo = {
      compressed,
      reason: compressed ? undefined : (this.skipReason ?? 'below_threshold'),
      origChars: this.origChars,
      compressedChars: this.compressedChars,
      staticChars: 0,
      dynamicChars: 0,
      dynamicBlockCount: 0,
      imageCount: this.imageCount,
      imageBytes: this.imageBytes,
      imagePixels: this.imagePixels,
      imageTokens: this.imageTokens,
      baselineImagedTokens: this.baselineImagedTokens,
      nativeInjectedTokens: this.nativeInjectedTokens,
      toolResultImgs: this.toolResultImgs > 0 ? this.toolResultImgs : undefined,
      collapsedImages: this.historyImgs > 0 ? this.historyImgs : undefined,
      droppedChars: this.droppedChars > 0 ? this.droppedChars : undefined,
      firstImagePng: this.imagePngs[0],
      imagePngs: this.imagePngs.length > 0 ? this.imagePngs : undefined,
      imageSourceTexts: this.imageSources.length > 0 ? this.imageSources : undefined,
    };

    return {
      method: 'POST',
      path: CURSOR_AGENT_RUN_PATH,
      model: this.model ?? this.routedModel,
      // Cursor `TurnEndedUpdate` reports total input_tokens with cache_read as a
      // subset — identical to OpenAI's usage/savings accounting model.
      accountingProvider: 'openai',
      status,
      durationMs: Math.max(0, Math.round(durationMs)),
      firstByteMs: firstByteMs !== undefined ? Math.max(0, Math.round(firstByteMs)) : undefined,
      transformMs: this.transformMs > 0 ? this.transformMs : undefined,
      info,
      usage: this.usage
        ? {
            input_tokens: this.usage.inputTokens,
            output_tokens: this.usage.outputTokens,
            cached_tokens: this.usage.cacheReadTokens,
            cache_read_input_tokens: this.usage.cacheReadTokens,
            cache_write_tokens: this.usage.cacheWriteTokens,
          }
        : undefined,
      error: this.endStreamError,
    };
  }
}
