/**
 * PyMath-side benchmark suite (JSON output).
 * Covers NumPy-like, pandas-like, Polars-like, SciPy-like workloads,
 * plus rough memory snapshots. Optional: BENCH_N, BENCH_REPEATS, BENCH_ROWS.
 *
 * Run: node benchmarks/suite-pymath.mjs
 */
import { performance } from 'node:perf_hooks';
import {
  asarray, matmul, add, sum, mean, unique, convolve, polyfit,
  zeros, ones, logspace
} from '../src/science/ndarray.js';
import { DataFrame, Series } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';
import { scipy } from '../src/science/scipy.js';
import { fft } from '../src/science/fft.js';

const N = Number(process.env.BENCH_N ?? 256);
const ROWS = Number(process.env.BENCH_ROWS ?? 50_000);
const R = Number(process.env.BENCH_REPEATS ?? 5);

function bench(name, fn, { warmup = true } = {}) {
  if (warmup) fn();
  const samples = [];
  for (let i = 0; i < R; i++) {
    const t0 = performance.now();
    fn();
    samples.push(performance.now() - t0);
  }
  samples.sort((a, b) => a - b);
  return {
    name,
    median_ms: +samples[Math.floor(samples.length / 2)].toFixed(3),
    min_ms: +samples[0].toFixed(3),
    max_ms: +samples[samples.length - 1].toFixed(3),
    repeats: R
  };
}

function mem() {
  const m = process.memoryUsage();
  return {
    rss_mb: +(m.rss / 1e6).toFixed(2),
    heap_used_mb: +(m.heapUsed / 1e6).toFixed(2),
    external_mb: +(m.external / 1e6).toFixed(2)
  };
}

// --- fixtures ---
const A = asarray(Array.from({ length: N }, (_, i) =>
  Array.from({ length: N }, (_, j) => Math.sin(i + j * 0.01))
));
const B = asarray(Array.from({ length: N }, (_, i) =>
  Array.from({ length: N }, (_, j) => Math.cos(i * 0.01 - j))
));
const vec = Array.from({ length: N * 4 }, (_, i) => Math.sin(i / 17));
const rows = Array.from({ length: ROWS }, (_, i) => ({
  key: i % 100,
  value: Math.sin(i / 13),
  group: i % 10
}));
const df = new DataFrame(rows);
const tone = Array.from({ length: 1024 }, (_, i) => Math.sin((2 * Math.PI * 8 * i) / 1024));

const results = [];
const mem_before = mem();

// NumPy-like
results.push(bench('pymath.numpy.matmul', () => matmul(A, B)));
results.push(bench('pymath.numpy.elementwise_add', () => add(A, B)));
results.push(bench('pymath.numpy.reduction_sum', () => sum(A)));
results.push(bench('pymath.numpy.unique', () => unique(Array.from({ length: ROWS }, (_, i) => i % 500))));
results.push(bench('pymath.numpy.convolve', () => convolve(vec, [0.25, 0.5, 0.25])));
results.push(bench('pymath.numpy.polyfit', () => polyfit(
  Array.from({ length: 200 }, (_, i) => i),
  Array.from({ length: 200 }, (_, i) => 0.5 * i * i + i),
  2
)));
results.push(bench('pymath.numpy.fft_1024', () => fft(tone)));

// pandas-like
results.push(bench('pymath.pandas.groupby_sum', () => df.groupBy(['key']).sum()));
results.push(bench('pymath.pandas.value_counts', () => new Series(rows.map((r) => r.key)).value_counts()));
results.push(bench('pymath.pandas.nlargest', () => df.nlargest(100, 'value')));
results.push(bench('pymath.pandas.ewm', () => new Series(vec).ewm({ span: 10 })));
results.push(bench('pymath.pandas.pct_change', () => df.pct_change()));

// Polars-like lazy
results.push(bench('pymath.polars.lazy_filter_select', () =>
  lazy(fromRecords(rows.slice(0, Math.min(ROWS, 20_000))))
    .filter(col('value').gt(0))
    .select('key', 'value')
    .sort('value', { descending: true })
    .limit(100)
    .collect()
));
results.push(bench('pymath.polars.lazy_groupby', () =>
  lazy(fromRecords(rows.slice(0, Math.min(ROWS, 20_000))))
    .groupBy('group')
    .agg({ value: 'sum' })
    .collect()
));

// SciPy-like
results.push(bench('pymath.scipy.linregress', () =>
  scipy.stats.linregress(
    Array.from({ length: 500 }, (_, i) => i),
    Array.from({ length: 500 }, (_, i) => 2 * i + 0.1 * Math.sin(i))
  )
));
results.push(bench('pymath.scipy.welch', () => scipy.signal.welch(tone, { nperseg: 256 })));
results.push(bench('pymath.scipy.curve_fit', () =>
  scipy.optimize.curve_fit(
    (t, a, b) => a * t + b,
    Array.from({ length: 50 }, (_, i) => i),
    Array.from({ length: 50 }, (_, i) => 3 * i + 1),
    [1, 0]
  )
));
results.push(bench('pymath.scipy.ks_2samp', () =>
  scipy.stats.ks_2samp(
    Array.from({ length: 200 }, (_, i) => Math.sin(i)),
    Array.from({ length: 200 }, (_, i) => Math.cos(i))
  )
));
results.push(bench('pymath.scipy.wasserstein', () =>
  scipy.stats.wasserstein_distance(
    Array.from({ length: 100 }, (_, i) => i),
    Array.from({ length: 100 }, (_, i) => i + 5)
  )
));

const mem_after = mem();

const report = {
  suite: 'pymath',
  environment: {
    node: process.version,
    platform: process.platform,
    n: N,
    rows: ROWS,
    repeats: R
  },
  memory: { before: mem_before, after: mem_after },
  results
};

console.log(JSON.stringify(report, null, 2));
