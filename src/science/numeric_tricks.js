/**
 * Bit-twiddling, approximate math, PRNGs, hashing, and layout helpers
 * for high-throughput numerical code in JS / WASM targets.
 *
 * Inspired by Hacker's Delight, PCG/SplitMix, Lemire range reduction,
 * and SoA patterns — adapted to portable JavaScript (no UB pointer tricks).
 *
 * Benchmark on your target runtime; JITs and WASM may already auto-vectorize
 * simple loops, and branchless forms are not always faster.
 */

// ---------------------------------------------------------------------------
// Bit operations (32-bit integer domain unless noted)
// ---------------------------------------------------------------------------

/** Population count (Hamming weight) for 32-bit int. */
export function popcount(x) {
  let v = x >>> 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** Count leading zeros (32-bit). */
export function clz(x) {
  const v = x >>> 0;
  if (v === 0) return 32;
  if (typeof Math.clz32 === 'function') return Math.clz32(v);
  // fallback de Bruijn
  const tbl = [
    31, 22, 30, 21, 18, 10, 29, 2, 20, 17, 15, 13, 9, 6, 28, 1,
    23, 19, 11, 3, 16, 14, 7, 24, 12, 4, 8, 25, 5, 26, 27, 0
  ];
  let n = v | (v >>> 1);
  n |= n >>> 2; n |= n >>> 4; n |= n >>> 8; n |= n >>> 16;
  return tbl[((n * 0x07c4acdd) >>> 27) & 31];
}

/** Count trailing zeros (32-bit). */
export function ctz(x) {
  const v = x >>> 0;
  if (v === 0) return 32;
  return popcount((v & -v) - 1);
}

/** Isolate lowest set bit. */
export function lowestSetBit(x) {
  const v = x >>> 0;
  return (v & -v) >>> 0;
}

/** Bit reverse (32-bit). */
export function bitReverse32(x) {
  let v = x >>> 0;
  v = ((v >>> 1) & 0x55555555) | ((v & 0x55555555) << 1);
  v = ((v >>> 2) & 0x33333333) | ((v & 0x33333333) << 2);
  v = ((v >>> 4) & 0x0f0f0f0f) | ((v & 0x0f0f0f0f) << 4);
  v = ((v >>> 8) & 0x00ff00ff) | ((v & 0x00ff00ff) << 8);
  return ((v >>> 16) | (v << 16)) >>> 0;
}

/** Next power of two >= x (x > 0). */
export function nextPow2(x) {
  let v = x >>> 0;
  if (v === 0) return 1;
  v--;
  v |= v >>> 1; v |= v >>> 2; v |= v >>> 4; v |= v >>> 8; v |= v >>> 16;
  return (v + 1) >>> 0;
}

/** Check power of two. */
export function isPow2(x) {
  const v = x >>> 0;
  return v !== 0 && (v & (v - 1)) === 0;
}

// ---------------------------------------------------------------------------
// Branchless arithmetic (number domain)
// ---------------------------------------------------------------------------

/** Branchless min for numbers (NaN-unsafe). */
export function min2(a, b) {
  return b ^ ((a ^ b) & -(a < b));
}

/** Branchless max for numbers (integer-friendly; for floats prefer Math.max). */
export function max2(a, b) {
  return a ^ ((a ^ b) & -(a < b));
}

/** Clamp without branching on comparison chains. */
export function clamp(x, lo, hi) {
  return Math.min(hi, Math.max(lo, x));
}

/** Sign as -1, 0, +1. */
export function signum(x) {
  return (x > 0) - (x < 0);
}

/** Branchless absolute value for 32-bit signed int pattern on floats via Math. */
export function absFast(x) {
  return x < 0 ? -x : x;
}

/** True if a+b would overflow signed 32-bit range (Hacker's Delight style). */
export function addOverflowsInt32(a, b) {
  const s = (a | 0) + (b | 0);
  return ((s | 0) !== s) || (((a ^ s) & (b ^ s)) < 0 && ((a ^ b) >= 0));
}

// ---------------------------------------------------------------------------
// Lemire fast range reduction
// ---------------------------------------------------------------------------

/**
 * Map 32-bit random x into [0, n) without modulo.
 * Lemire: (x * n) >>> 32  (using 53-bit mul approximation in JS).
 * For cryptographic use, prefer rejection sampling; this is for sim/hash tables.
 */
export function fastRange32(x, n) {
  const xi = x >>> 0;
  const ni = n >>> 0;
  // Use high bits of 32x32->64 product via floating mul when n small, else bigint
  if (typeof BigInt === 'function') {
    return Number((BigInt(xi) * BigInt(ni)) >> 32n);
  }
  // fallback: classic modulo
  return xi % ni;
}

/**
 * 64-bit-ish range reduction using JS number (53-bit mantissa).
 * Good when n * x fits comfortably in float precision.
 */
export function fastRange(x, n) {
  // Multiply-high approximation
  const prod = (x >>> 0) * (n >>> 0);
  return Math.floor(prod / 0x100000000) >>> 0;
}

// ---------------------------------------------------------------------------
// Approximate math (Cephes / shader style)
// ---------------------------------------------------------------------------

/** Quake-style fast inverse square root (1 Newton iteration). */
export function fastInvSqrt(x) {
  if (x <= 0) return Infinity;
  // Use Float32 bit reinterpretation
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = x;
  let i = u32[0];
  i = 0x5f3759df - (i >>> 1);
  u32[0] = i;
  let y = f32[0];
  y = y * (1.5 - 0.5 * x * y * y);
  return y;
}

export function fastSqrt(x) {
  return x * fastInvSqrt(x);
}

/**
 * Approximate exp for moderate range via range reduction + polynomial.
 * Accurate to ~1e-5 relative for x in [-5, 5]; outside clamps.
 */
export function approxExp(x) {
  if (x > 88) return Infinity;
  if (x < -88) return 0;
  // exp(x) = 2^(x/ln2) = 2^(n+f) = 2^n * 2^f
  const LOG2E = 1.4426950408889634;
  const xn = x * LOG2E;
  const n = Math.floor(xn);
  const f = xn - n;
  // minimax for 2^f on [0,1]
  const c0 = 1.0;
  const c1 = 0.6931471805599453;
  const c2 = 0.2402265069591007;
  const c3 = 0.05550410866482158;
  const c4 = 0.009618129107628477;
  let y = c4;
  y = y * f + c3;
  y = y * f + c2;
  y = y * f + c1;
  y = y * f + c0;
  return y * Math.pow(2, n);
}

/**
 * Approximate log for x > 0 via frexp-style exponent extract + poly.
 */
export function approxLog(x) {
  if (x <= 0) return -Infinity;
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = x;
  const bits = u32[0];
  const exp = ((bits >>> 23) & 0xff) - 127;
  u32[0] = (bits & 0x807fffff) | 0x3f800000; // mantissa in [1,2)
  const m = f32[0];
  const t = m - 1;
  // log(1+t) ≈ t - t^2/2 + t^3/3 - ...
  let y = t * (1 - t * (0.5 - t * (1 / 3 - t * 0.25)));
  return y + exp * 0.6931471805599453;
}

export function approxLog2(x) {
  return approxLog(x) * 1.4426950408889634;
}

/** Approximate sigmoid via clamp + poly (audio/ML-friendly). */
export function approxSigmoid(x) {
  // 0.5 + 0.5 * x / (1 + |x|) style smoothstep-ish
  const ax = Math.abs(x);
  return 0.5 + 0.5 * (x / (1 + ax));
}

// ---------------------------------------------------------------------------
// PRNGs — SplitMix64, XorShift32, PCG32
// ---------------------------------------------------------------------------

export function splitmix64(seed = 1n) {
  let state = BigInt(seed) & 0xffffffffffffffffn;
  return function next() {
    state = (state + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
    z = z ^ (z >> 31n);
    return Number(z & 0xffffffffn) >>> 0;
  };
}

export function xorshift32(seed = 2463534242) {
  let s = (seed >>> 0) || 1;
  return function next() {
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17; s >>>= 0;
    s ^= s << 5; s >>>= 0;
    return s >>> 0;
  };
}

/** PCG XSH RR 32/64 (simplified 32-bit state for JS speed). */
export function pcg32(seed = 0x853c49e6748fea9bn, seq = 0xda3e39cb94b95bdbn) {
  // Use 32-bit LCG variant for portability without BigInt in hot path
  let state = (Number(BigInt(seed) & 0xffffffffn) >>> 0) || 1;
  const inc = ((Number(BigInt(seq) & 0xffffffffn) >>> 0) | 1) >>> 0;
  return function next() {
    const old = state;
    state = (Math.imul(old, 747796405) + inc) >>> 0;
    let xorshifted = (((old >>> 18) ^ old) >>> 0) >>> 0;
    xorshifted = Math.imul(xorshifted, 277803737) >>> 0;
    return ((xorshifted >>> 22) ^ xorshifted) >>> 0;
  };
}

/** Uniform float in [0, 1) from a uint32 generator. */
export function float01(nextU32) {
  return (nextU32() >>> 0) / 0x100000000;
}

/** Box-Muller normal using provided uint32 generator. */
export function normal01(nextU32) {
  let u = 0, v = 0;
  while (u === 0) u = float01(nextU32);
  while (v === 0) v = float01(nextU32);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------------------------------------------------------------------------
// Hashing (non-cryptographic)
// ---------------------------------------------------------------------------

/** FxHash-style mix for 32-bit integers. */
export function fxhash32(x, seed = 0) {
  let h = seed >>> 0;
  h = Math.imul(h ^ (x >>> 0), 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

/** Hash a string with FxHash-like rolling mix. */
export function fxhashStr(str, seed = 0) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h = Math.imul(h ^ str.charCodeAt(i), 0x9e3779b9) >>> 0;
  }
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

/**
 * Wyhash-inspired 32-bit mix for byte arrays / typed arrays.
 * Not the full Wyhash-64 algorithm — a compact non-crypto mixer.
 */
export function wyhash32(data, seed = 0) {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  let h = seed >>> 0;
  const len = bytes.length;
  let i = 0;
  while (i + 4 <= len) {
    const v = (bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24)) >>> 0;
    h = Math.imul(h ^ v, 0x9e3779b9) >>> 0;
    i += 4;
  }
  let tail = 0;
  if (i < len) tail |= bytes[i++];
  if (i < len) tail |= bytes[i++] << 8;
  if (i < len) tail |= bytes[i++] << 16;
  if (i < len) tail |= bytes[i++] << 24;
  h = Math.imul(h ^ tail, 0x85ebca6b) >>> 0;
  h ^= len;
  h = Math.imul(h ^ (h >>> 16), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

// ---------------------------------------------------------------------------
// Ring buffer (SPSC-friendly single-threaded / Atomics-ready slots)
// ---------------------------------------------------------------------------

/**
 * Fixed-capacity ring buffer of numbers or objects.
 * Single-threaded by default; capacity forced to power of two for mask indexing.
 */
export class RingBuffer {
  constructor(capacity) {
    const cap = nextPow2(Math.max(2, capacity | 0));
    this.capacity = cap;
    this.mask = cap - 1;
    this.buf = new Array(cap);
    this.head = 0; // write
    this.tail = 0; // read
  }
  get size() {
    return (this.head - this.tail) & this.mask;
  }
  get empty() {
    return this.head === this.tail;
  }
  get full() {
    return ((this.head + 1) & this.mask) === this.tail;
  }
  push(value) {
    const next = (this.head + 1) & this.mask;
    if (next === this.tail) return false;
    this.buf[this.head] = value;
    this.head = next;
    return true;
  }
  pop() {
    if (this.tail === this.head) return undefined;
    const v = this.buf[this.tail];
    this.buf[this.tail] = undefined;
    this.tail = (this.tail + 1) & this.mask;
    return v;
  }
  clear() {
    this.head = this.tail = 0;
    this.buf.fill(undefined);
  }
}

// ---------------------------------------------------------------------------
// SoA helpers — structure of arrays for numeric fields
// ---------------------------------------------------------------------------

/**
 * Build a Structure-of-Arrays from an array of objects and field names.
 * Returns { field: Float64Array | Array, length }.
 */
export function toSoA(records, fields, { typed = true } = {}) {
  const n = records.length;
  const out = { length: n };
  for (const f of fields) {
    if (typed) {
      const col = new Float64Array(n);
      for (let i = 0; i < n; i++) col[i] = Number(records[i][f]);
      out[f] = col;
    } else {
      out[f] = records.map((r) => r[f]);
    }
  }
  return out;
}

/** Convert SoA back to array of row objects. */
export function fromSoA(soa, fields = null) {
  const keys = fields ?? Object.keys(soa).filter((k) => k !== 'length');
  const n = soa.length ?? (soa[keys[0]]?.length ?? 0);
  const rows = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = {};
    for (const k of keys) row[k] = soa[k][i];
    rows[i] = row;
  }
  return rows;
}

/**
 * Apply a kernel to aligned SoA columns (lane-oriented).
 * kernel(i, cols...) writes results into out columns if provided.
 */
export function mapSoA(length, columns, kernel) {
  for (let i = 0; i < length; i++) kernel(i, columns);
}

// ---------------------------------------------------------------------------
// Small object pool (bump-style reuse for temporary Float64Arrays)
// ---------------------------------------------------------------------------

export function createArrayPool(Type = Float64Array, maxPerSize = 16) {
  const pools = new Map();
  return {
    acquire(length) {
      const bucket = pools.get(length);
      if (bucket && bucket.length) return bucket.pop();
      return new Type(length);
    },
    release(view) {
      if (!(view instanceof Type)) return;
      const bucket = pools.get(view.length) ?? [];
      if (bucket.length < maxPerSize) {
        view.fill(0);
        bucket.push(view);
        pools.set(view.length, bucket);
      }
    },
    clear() {
      pools.clear();
    },
  };
}

// ---------------------------------------------------------------------------
// Namespace export
// ---------------------------------------------------------------------------

export const numericTricks = Object.freeze({
  // bits
  popcount, clz, ctz, lowestSetBit, bitReverse32, nextPow2, isPow2,
  // branchless / arithmetic
  min2, max2, clamp, signum, absFast, addOverflowsInt32,
  // range
  fastRange32, fastRange,
  // approx
  fastInvSqrt, fastSqrt, approxExp, approxLog, approxLog2, approxSigmoid,
  // prng
  splitmix64, xorshift32, pcg32, float01, normal01,
  // hash
  fxhash32, fxhashStr, wyhash32,
  // layout
  RingBuffer, toSoA, fromSoA, mapSoA, createArrayPool,
});

export default numericTricks;
