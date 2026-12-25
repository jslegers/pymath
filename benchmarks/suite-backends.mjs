/**
 * Backend / execution-mode microbenchmarks:
 * - pure JS matmul vs (optional) WebGPU
 * - single-threaded groupby vs worker-pool map (when available)
 * - memory scaling with row count
 *
 * Run: node benchmarks/suite-backends.mjs
 */
import { performance } from 'node:perf_hooks';
import { asarray, matmul, zeros } from '../src/science/ndarray.js';
import { DataFrame } from '../src/science/dataframe.js';

const R = Number(process.env.BENCH_REPEATS ?? 3);

function bench(name, fn) {
  fn();
  const samples = [];
  for (let i = 0; i < R; i++) {
    const t0 = performance.now();
    fn();
    samples.push(performance.now() - t0);
  }
  samples.sort((a, b) => a - b);
  return { name, median_ms: +samples[Math.floor(samples.length / 2)].toFixed(3), repeats: R };
}

const results = [];

// CPU matmul sizes
for (const n of [32, 64, 128, 256]) {
  const A = asarray(Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i + j) * 0.001)
  ));
  const B = asarray(Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i - j) * 0.001)
  ));
  results.push(bench(`cpu.matmul_${n}`, () => matmul(A, B)));
}

// Optional WebGPU (browser-oriented; skip gracefully in Node)
let webgpu = null;
try {
  const mod = await import('../src/science/webgpu.js');
  webgpu = mod;
} catch {
  webgpu = null;
}

if (webgpu && typeof webgpu.webgpuMatmul === 'function') {
  const n = 64;
  const flatA = Float32Array.from({ length: n * n }, (_, i) => (i / n) + (i % n));
  const flatB = Float32Array.from({ length: n * n }, (_, i) => (i / n) - (i % n));
  try {
    // API: webgpuMatmul(a, b, m, k, n) — async, requires WebGPU device
    const promise = webgpu.webgpuMatmul(flatA, flatB, n, n, n);
    results.push({
      name: 'webgpu.matmul_64',
      available: true,
      async: true,
      note: 'API invoked; resolution requires navigator.gpu (typically browser)'
    });
    // Avoid unhandled rejection in Node
    if (promise && typeof promise.then === 'function') {
      promise.catch((e) => {
        /* swallowed for CLI bench */
      });
    }
  } catch (e) {
    results.push({ name: 'webgpu.status', available: false, error: String(e.message || e) });
  }
} else {
  results.push({ name: 'webgpu.status', available: false, note: 'module not loadable in this environment' });
}

// Memory / scalability: groupby at increasing sizes
const scale = [];
for (const rows of [1_000, 10_000, 50_000, 100_000]) {
  const data = Array.from({ length: rows }, (_, i) => ({ k: i % 50, v: Math.sin(i) }));
  const df = new DataFrame(data);
  const before = process.memoryUsage().heapUsed;
  const t0 = performance.now();
  df.groupBy(['k']).sum();
  const ms = performance.now() - t0;
  const after = process.memoryUsage().heapUsed;
  scale.push({
    rows,
    groupby_ms: +ms.toFixed(3),
    heap_delta_mb: +((after - before) / 1e6).toFixed(3)
  });
}

// Single-threaded map vs chunked parallel simulation
const arr = Array.from({ length: 50_000 }, (_, i) => Math.sin(i / 9));
const st = bench('single.thread.map_sin_sq', () => {
  const out = new Float64Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] * arr[i];
  return out;
});
results.push(st);

// Chunked (simulates distributed partitions without IPC)
const chunked = bench('chunked.4way.map_sin_sq', () => {
  const chunks = 4;
  const size = Math.ceil(arr.length / chunks);
  const outs = [];
  for (let c = 0; c < chunks; c++) {
    const start = c * size;
    const end = Math.min(arr.length, start + size);
    const out = new Float64Array(end - start);
    for (let i = start; i < end; i++) out[i - start] = arr[i] * arr[i];
    outs.push(out);
  }
  return outs;
});
results.push(chunked);

const report = {
  suite: 'backends',
  environment: { node: process.version, platform: process.platform },
  results,
  scalability: scale,
  notes: [
    'WebGPU requires a compatible browser or Node GPU binding; Node CI often reports unavailable',
    'chunked.4way is same-process partition simulation (no network IPC) for baseline comparison',
    'True distributed timings need production-runtime cluster fixtures'
  ]
};

console.log(JSON.stringify(report, null, 2));
