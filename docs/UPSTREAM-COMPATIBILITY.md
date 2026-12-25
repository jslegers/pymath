# Upstream API compatibility

PyMath provides **focused, dependency-free JavaScript subsets** inspired by NumPy, pandas, Polars, and SciPy. This document tracks compatibility intent, differential testing, and known gaps.

## Status matrix

| Area | Coverage intent | Differential tests | Notes |
|------|-----------------|--------------------|-------|
| NumPy arrays | Construction, math, reductions, set ops, poly, FFT | `tests/differential-parity.test.js` (optional Python) | No full dtype system / advanced indexing |
| pandas | DataFrame/Series, groupby, joins, rolling, ewm | Structural + simple groupby numeric | Not a pandas clone |
| Polars | LazyFrame + Expr subset | Structural lazy collect | Evaluates in JS at `collect()` |
| SciPy | stats, integrate, optimize, signal, spatial, special | linregress / trapz vs SciPy/NumPy | No LAPACK; p-values often approximate |
| WebGPU | Optional matmul/FFT kernels | Manual / suite-backends | Requires GPU environment |
| Distributed | Partition helpers / Raft experimental | Production runtime docs | Not a transparent cluster NumPy |

## Running benchmarks

```bash
# PyMath only
node benchmarks/suite-pymath.mjs > /tmp/pymath.json

# Upstream (NumPy/pandas/SciPy; Polars if installed)
python3 benchmarks/suite-python.py > /tmp/upstream.json

# Side-by-side ratios
node benchmarks/compare-report.mjs /tmp/pymath.json /tmp/upstream.json

# CPU scaling / WebGPU probe / memory scalability
node benchmarks/suite-backends.mjs
```

Environment knobs: `BENCH_N` (matrix size, default 256), `BENCH_ROWS` (table rows, default 50000), `BENCH_REPEATS` (default 5).

## Running differential tests

```bash
node --test tests/differential-parity.test.js
```

When `numpy`/`scipy`/`pandas` are importable in `python3`, numerical cases run against a small oracle; otherwise they are skipped and structural tests still run.

## Compatibility helpers

`src/compat.js` exposes:

- `apiParity` — declared namespaces
- `seriesToNDArray` / `dataframeToNDArray` / `ndarrayToDataFrame` — interchange
- `io` — JSON/NPY/CSV helpers

## Design constraints

1. **Portable JS** — no required native BLAS; performance will lag optimized NumPy/SciPy on large GEMM.
2. **Subset semantics** — names match where practical; edge cases (NaN policies, dtypes, index alignment) may differ.
3. **Approximate inference** — many hypothesis-test p-values use normal approximations.
4. **Breaking changes** — allowed across minor versions when tests and docs are updated together.
