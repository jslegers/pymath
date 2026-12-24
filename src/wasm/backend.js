/** Optional Rust/WASM loader with zero-copy Float64Array fast paths and JS fallbacks. */
let wasmPromise;
const toF64 = x => (x instanceof Float64Array ? x : Float64Array.from(x));

export async function loadWasm() {
  if (!wasmPromise) {
    wasmPromise = import("./pkg/pymath_rust.js")
      .then(async m => { await m.default(); return m; })
      .catch(() => null);
  }
  return wasmPromise;
}

function stableHypot(values) {
  let scale = 0, ssq = 1;
  for (let i = 0; i < values.length; i++) {
    const a = Math.abs(Number(values[i]));
    if (Number.isNaN(a)) return NaN;
    if (a === Infinity) return Infinity;
    if (a !== 0) {
      if (scale < a) { ssq = 1 + ssq * (scale / a) ** 2; scale = a; }
      else ssq += (a / scale) ** 2;
    }
  }
  return scale === 0 ? 0 : scale * Math.sqrt(ssq);
}

export async function hypotBatch(values) {
  const m = await loadWasm();
  if (m?.hypot_batch) return m.hypot_batch(toF64(values));
  return stableHypot(values);
}

export async function polynomialBatch(coefficients, xs) {
  const m = await loadWasm();
  if (m?.polynomial_batch) return m.polynomial_batch(toF64(coefficients), toF64(xs));
  const c = toF64(coefficients);
  const xArr = toF64(xs);
  const out = new Float64Array(xArr.length);
  for (let k = 0; k < xArr.length; k++) {
    const x = xArr[k];
    let y = 0;
    for (let i = c.length - 1; i >= 0; i--) y = y * x + c[i];
    out[k] = y;
  }
  return out;
}

/** Async Rust/WASM matrix multiplication. SIMD is selected when the built module exposes it. */
export async function matmulBatch(a, b, m, k, n) {
  const mod = await loadWasm();
  if (mod?.matmul_simd) return mod.matmul_simd(toF64(a), toF64(b), m, k, n);
  if (mod?.matmul_batch) return mod.matmul_batch(toF64(a), toF64(b), m, k, n);
  const aArr = toF64(a);
  const bArr = toF64(b);
  const out = new Float64Array(m * n);
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const v = aArr[i * k + p];
      for (let j = 0; j < n; j++) out[i * n + j] += v * bArr[p * n + j];
    }
  }
  return out;
}
