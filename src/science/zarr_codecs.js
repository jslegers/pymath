/**
 * Zarr-style codecs for pymath.
 * - JSON (store metadata)
 * - Raw / no-op
 * - zlib via CompressionStream / DecompressionStream when available
 * - Pure-JS store of bytes as base64 for portability
 * - Delta filter + fixed-scale-offset style filter
 *
 * Full Blosc/Zstd C-bindings are not embedded; registerCodec() allows natives.
 */

const customCodecs = new Map();

export function registerCodec(name, codec) {
  if (!codec?.encode || !codec?.decode) throw new TypeError('codec needs encode/decode');
  customCodecs.set(name, codec);
}

export function getCodec(name) {
  if (customCodecs.has(name)) return customCodecs.get(name);
  if (name === 'bytes' || name === 'raw' || name == null) return RawCodec;
  if (name === 'zlib' || name === 'gzip') return ZlibCodec;
  if (name === 'delta') return DeltaFilter;
  if (name === 'base64') return Base64Codec;
  if (name === 'json') return JsonCodec;
  throw new Error(`unknown codec: ${name}`);
}

export const RawCodec = {
  id: 'bytes',
  encode: (buf) => buf instanceof Uint8Array ? buf : new Uint8Array(buf),
  decode: (buf) => buf instanceof Uint8Array ? buf : new Uint8Array(buf),
};

export const Base64Codec = {
  id: 'base64',
  encode(buf) {
    const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    if (typeof Buffer !== 'undefined') return Buffer.from(u8).toString('base64');
    let s = '';
    for (let i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]);
    return btoa(s);
  },
  decode(str) {
    if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(str, 'base64'));
    const s = atob(str);
    const u8 = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
    return u8;
  },
};

export const JsonCodec = {
  id: 'json',
  encode: (obj) => new TextEncoder().encode(JSON.stringify(obj)),
  decode: (buf) => JSON.parse(new TextDecoder().decode(buf)),
};

/** Delta filter (not a compressor) — adjacent differences for numeric arrays. */
export const DeltaFilter = {
  id: 'delta',
  encode(f64) {
    const a = f64 instanceof Float64Array ? f64 : Float64Array.from(f64);
    const out = new Float64Array(a.length);
    if (a.length) out[0] = a[0];
    for (let i = 1; i < a.length; i++) out[i] = a[i] - a[i - 1];
    return new Uint8Array(out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength));
  },
  decode(u8) {
    const a = new Float64Array(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength));
    for (let i = 1; i < a.length; i++) a[i] = a[i] + a[i - 1];
    return a;
  },
};

function f64ToBytes(f64) {
  const a = f64 instanceof Float64Array ? f64 : Float64Array.from(f64);
  return new Uint8Array(a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength));
}
function bytesToF64(u8) {
  return new Float64Array(u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength));
}

export const ZlibCodec = {
  id: 'zlib',
  async encode(buf) {
    const u8 = buf instanceof Uint8Array ? buf : f64ToBytes(buf);
    if (typeof CompressionStream === 'undefined') {
      // fallback: store raw with marker
      const out = new Uint8Array(u8.length + 1);
      out[0] = 0; // uncompressed marker
      out.set(u8, 1);
      return out;
    }
    const cs = new CompressionStream('deflate');
    const writer = cs.writable.getWriter();
    writer.write(u8);
    writer.close();
    const chunks = [];
    const reader = cs.readable.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
    }
    const len = chunks.reduce((s, c) => s + c.length, 0);
    const out = new Uint8Array(len + 1);
    out[0] = 1;
    let o = 1;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  },
  async decode(buf) {
    const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    if (u8[0] === 0) return u8.slice(1);
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('zlib decode requires DecompressionStream or uncompressed payload');
    }
    const ds = new DecompressionStream('deflate');
    const writer = ds.writable.getWriter();
    writer.write(u8.slice(1));
    writer.close();
    const chunks = [];
    const reader = ds.readable.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
    }
    const len = chunks.reduce((s, c) => s + c.length, 0);
    const out = new Uint8Array(len);
    let o = 0;
    for (const c of chunks) { out.set(c, o); o += c.length; }
    return out;
  },
};

/** Pipeline: filters then compressor. */
export async function encodePipeline(data, { filters = [], compressor = 'bytes' } = {}) {
  let cur = data instanceof Float64Array ? data : Float64Array.from(data);
  let bytes = f64ToBytes(cur);
  for (const f of filters) {
    const codec = typeof f === 'string' ? getCodec(f) : f;
    const encoded = codec.encode(cur);
    bytes = encoded instanceof Uint8Array ? encoded : f64ToBytes(encoded);
    cur = bytes;
  }
  const comp = getCodec(compressor);
  return comp.encode(bytes);
}

export async function decodePipeline(bytes, { filters = [], compressor = 'bytes', length } = {}) {
  const comp = getCodec(compressor);
  let cur = await comp.decode(bytes);
  for (let i = filters.length - 1; i >= 0; i--) {
    const codec = typeof filters[i] === 'string' ? getCodec(filters[i]) : filters[i];
    cur = codec.decode(cur instanceof Uint8Array ? cur : f64ToBytes(cur));
  }
  if (cur instanceof Float64Array) return cur;
  const u8 = cur instanceof Uint8Array ? cur : new Uint8Array(cur);
  return bytesToF64(u8);
}

export const codecs = Object.freeze({
  registerCodec,
  getCodec,
  encodePipeline,
  decodePipeline,
  RawCodec,
  Base64Codec,
  ZlibCodec,
  DeltaFilter,
  JsonCodec,
});

export default codecs;
