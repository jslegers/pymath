/**
 * Merge pymath + upstream JSON reports into a side-by-side comparison table.
 * Usage:
 *   node benchmarks/suite-pymath.mjs > /tmp/pymath.json
 *   python3 benchmarks/suite-python.py > /tmp/upstream.json
 *   node benchmarks/compare-report.mjs /tmp/pymath.json /tmp/upstream.json
 */
import { readFileSync } from 'node:fs';

const pymathPath = process.argv[2];
const upstreamPath = process.argv[3];
if (!pymathPath || !upstreamPath) {
  console.error('Usage: node benchmarks/compare-report.mjs <pymath.json> <upstream.json>');
  process.exit(2);
}

const pm = JSON.parse(readFileSync(pymathPath, 'utf8'));
const up = JSON.parse(readFileSync(upstreamPath, 'utf8'));

// Map pymath names to upstream names
const pairs = [
  ['pymath.numpy.matmul', 'numpy.matmul'],
  ['pymath.numpy.elementwise_add', 'numpy.elementwise_add'],
  ['pymath.numpy.reduction_sum', 'numpy.reduction_sum'],
  ['pymath.numpy.unique', 'numpy.unique'],
  ['pymath.numpy.convolve', 'numpy.convolve'],
  ['pymath.numpy.polyfit', 'numpy.polyfit'],
  ['pymath.numpy.fft_1024', 'numpy.fft_1024'],
  ['pymath.pandas.groupby_sum', 'pandas.groupby_sum'],
  ['pymath.pandas.value_counts', 'pandas.value_counts'],
  ['pymath.pandas.nlargest', 'pandas.nlargest'],
  ['pymath.pandas.ewm', 'pandas.ewm'],
  ['pymath.pandas.pct_change', 'pandas.pct_change'],
  ['pymath.polars.lazy_filter_select', 'polars.lazy_filter_select'],
  ['pymath.polars.lazy_groupby', 'polars.lazy_groupby'],
  ['pymath.scipy.linregress', 'scipy.linregress'],
  ['pymath.scipy.welch', 'scipy.welch'],
  ['pymath.scipy.curve_fit', 'scipy.curve_fit'],
  ['pymath.scipy.ks_2samp', 'scipy.ks_2samp'],
  ['pymath.scipy.wasserstein', 'scipy.wasserstein'],
];

const pmMap = Object.fromEntries(pm.results.map((r) => [r.name, r]));
const upMap = Object.fromEntries(up.results.map((r) => [r.name, r]));

const rows = pairs.map(([pName, uName]) => {
  const p = pmMap[pName];
  const u = upMap[uName];
  const ratio = p && u && u.median_ms > 0 ? +(p.median_ms / u.median_ms).toFixed(2) : null;
  return {
    workload: pName.replace(/^pymath\./, ''),
    pymath_ms: p?.median_ms ?? null,
    upstream_ms: u?.median_ms ?? null,
    ratio_pymath_over_upstream: ratio,
    upstream_lib: uName.split('.')[0],
  };
});

const report = {
  title: 'PyMath vs upstream libraries',
  pymath_env: pm.environment,
  upstream_env: up.environment,
  memory: { pymath: pm.memory, upstream: up.memory },
  comparison: rows,
  notes: [
    'ratio > 1 means PyMath is slower than the upstream library for that workload',
    'PyMath targets portable JS subsets — not a drop-in replacement for native BLAS/LAPACK',
    'WebGPU / distributed paths are environment-dependent; see suite-backends.mjs',
  ],
};

console.log(JSON.stringify(report, null, 2));

// human table
console.error('\nWorkload'.padEnd(32) + 'PyMath ms'.padStart(12) + 'Upstream ms'.padStart(12) + 'Ratio'.padStart(10));
console.error('-'.repeat(66));
for (const r of rows) {
  console.error(
    r.workload.padEnd(32) +
      String(r.pymath_ms ?? 'n/a').padStart(12) +
      String(r.upstream_ms ?? 'n/a').padStart(12) +
      String(r.ratio_pymath_over_upstream ?? 'n/a').padStart(10)
  );
}
