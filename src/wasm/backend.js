/**
 * Optional Rust/WASM loader with typed-array fast paths and JS fallbacks.
 * CPU fallbacks share implementations from science/accel and performance.
 */
import { toF64, asContiguousF64, stableHypot, dotF64, sumF64, saxpyF64, addF64, mulF64, assertMatmulBuffers } from '../science/accel/buffers.js';
import { matmulCpu } from '../science/performance.js';

let wasmPromise;
let wasmModule = null;

export async function loadWasm() {
  if (!wasmPromise) {
    wasmPromise = import('./pkg/pymath_rust.js')
      .then(async (m) => {
        await m.default?.();
        wasmModule = m;
        return m;
      })
      .catch(() => {
        wasmModule = null;
        return null;
      });
  }
  return wasmPromise;
}

export function isWasmAvailable() {
  return wasmModule != null;
}

export async function probeWasm() {
  const m = await loadWasm();
  return {
    available: !!m,
    exports: m
      ? Object.keys(m).filter((k) => typeof m[k] === 'function')
      : [],
  };
}

export async function hypotBatch(values) {
  const m = await loadWasm();
  const v = asContiguousF64(values);
  if (m?.hypot_batch) return m.hypot_batch(v);
  return stableHypot(v);
}

export async function polynomialBatch(coefficients, xs) {
  const m = await loadWasm();
  const c = asContiguousF64(coefficients);
  const xArr = asContiguousF64(xs);
  if (m?.polynomial_batch) return m.polynomial_batch(c, xArr);
  const out = new Float64Array(xArr.length);
  for (let k = 0; k < xArr.length; k++) {
    const x = xArr[k];
    let y = 0;
    for (let i = c.length - 1; i >= 0; i--) y = y * x + c[i];
    out[k] = y;
  }
  return out;
}

export async function matmulBatch(a, b, m, k, n) {
  const aArr = asContiguousF64(a);
  const bArr = asContiguousF64(b);
  assertMatmulBuffers(aArr, bArr, m, k, n);
  const mod = await loadWasm();
  if (mod?.matmul_simd) return mod.matmul_simd(aArr, bArr, m, k, n);
  if (mod?.matmul_batch) return mod.matmul_batch(aArr, bArr, m, k, n);
  return matmulCpu(aArr, bArr, m, k, n);
}

export async function dotBatch(a, b) {
  const mod = await loadWasm();
  const x = asContiguousF64(a);
  const y = asContiguousF64(b);
  if (mod?.dot_batch) return mod.dot_batch(x, y);
  return dotF64(x, y);
}

export async function sumBatch(a) {
  const mod = await loadWasm();
  const x = asContiguousF64(a);
  if (mod?.sum_batch) return mod.sum_batch(x);
  return sumF64(x);
}

export async function saxpyBatch(alpha, x, y) {
  const mod = await loadWasm();
  const X = asContiguousF64(x);
  const Y = asContiguousF64(y);
  if (mod?.saxpy_batch) return mod.saxpy_batch(alpha, X, Y);
  return saxpyF64(alpha, X, Y);
}

export async function addBatch(x, y) {
  const mod = await loadWasm();
  const X = asContiguousF64(x);
  const Y = asContiguousF64(y);
  if (mod?.add_batch) return mod.add_batch(X, Y);
  return addF64(X, Y);
}

export async function mulBatch(x, y) {
  const mod = await loadWasm();
  const X = asContiguousF64(x);
  const Y = asContiguousF64(y);
  if (mod?.mul_batch) return mod.mul_batch(X, Y);
  return mulF64(X, Y);
}

export const wasmBackend = Object.freeze({
  loadWasm,
  probeWasm,
  isWasmAvailable,
  hypotBatch,
  polynomialBatch,
  matmulBatch,
  dotBatch,
  sumBatch,
  saxpyBatch,
  addBatch,
  mulBatch,
});

export default wasmBackend;
