/**
 * Shared typed-array helpers for WebGPU / WASM / CPU paths.
 * Keeps conversion and shape checks in one place to avoid duplicated copies.
 */

export function toF64(x) {
  if (x instanceof Float64Array) return x;
  if (ArrayBuffer.isView(x) && !(x instanceof DataView)) return Float64Array.from(x);
  return Float64Array.from(x);
}

export function toF32(x) {
  if (x instanceof Float32Array) return x;
  if (ArrayBuffer.isView(x) && !(x instanceof DataView)) return Float32Array.from(x);
  return Float32Array.from(x);
}

/** Prefer zero-copy when already the right typed array; otherwise copy once. */
export function asContiguousF64(x) {
  if (x instanceof Float64Array) return x;
  if (ArrayBuffer.isView(x) && !(x instanceof DataView) && x.BYTES_PER_ELEMENT === 8) {
    return new Float64Array(x.buffer, x.byteOffset, x.length);
  }
  return toF64(x);
}

export function asContiguousF32(x) {
  if (x instanceof Float32Array) return x;
  return toF32(x);
}

export function assertDims(m, k, n) {
  for (const [name, value] of Object.entries({ m, k, n })) {
    if (!Number.isInteger(value) || value < 0) throw new RangeError(`${name} must be a non-negative integer`);
  }
}

export function assertMatmulBuffers(a, b, m, k, n) {
  assertDims(m, k, n);
  if (a.length !== m * k || b.length !== k * n) {
    throw new RangeError(`matrix dimensions do not match buffers (got a=${a.length} b=${b.length}, expected ${m * k} and ${k * n})`);
  }
}

/** Stable hypot over a 1-D numeric view (shared by WASM fallback and CPU). */
export function stableHypot(values) {
  const v = asContiguousF64(values);
  let scale = 0, ssq = 1;
  for (let i = 0; i < v.length; i++) {
    const a = Math.abs(v[i]);
    if (Number.isNaN(a)) return NaN;
    if (a === Infinity) return Infinity;
    if (a !== 0) {
      if (scale < a) {
        ssq = 1 + ssq * (scale / a) ** 2;
        scale = a;
      } else {
        ssq += (a / scale) ** 2;
      }
    }
  }
  return scale === 0 ? 0 : scale * Math.sqrt(ssq);
}

export function dotF64(a, b) {
  const x = asContiguousF64(a);
  const y = asContiguousF64(b);
  const n = Math.min(x.length, y.length);
  let s = 0;
  // 4-way unroll for modest speedups on long vectors
  let i = 0;
  const lim = n - (n & 3);
  for (; i < lim; i += 4) {
    s += x[i] * y[i] + x[i + 1] * y[i + 1] + x[i + 2] * y[i + 2] + x[i + 3] * y[i + 3];
  }
  for (; i < n; i++) s += x[i] * y[i];
  return s;
}

export function sumF64(a) {
  const x = asContiguousF64(a);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s;
}

export function saxpyF64(a, x, y) {
  const X = asContiguousF64(x);
  const Y = asContiguousF64(y);
  const n = Math.min(X.length, Y.length);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a * X[i] + Y[i];
  return out;
}

export function addF64(x, y) {
  const X = asContiguousF64(x);
  const Y = asContiguousF64(y);
  const n = Math.min(X.length, Y.length);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = X[i] + Y[i];
  return out;
}

export function mulF64(x, y) {
  const X = asContiguousF64(x);
  const Y = asContiguousF64(y);
  const n = Math.min(X.length, Y.length);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = X[i] * Y[i];
  return out;
}
