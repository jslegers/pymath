# Changelog — v24

## Added
- NumPy: `unique` options (`return_counts` / `return_index` / `return_inverse`), `convolve`, `moving_average`
- FFT: optimized radix-2 path, `periodogram`
- SciPy: `stats.bootstrap`, `stats.ewma`, `signal.smooth`, `signal.gaussian_filter1d`
- Polars: `rollingMean`, `lag` expressions
- Examples and `tests/v24-expansion.test.js`
- Docs: `docs/expansions/V24-EXPANSION.md`

## Performance
- FFT butterfly uses scalar twiddle recurrence (fewer Complex allocations in the inner loop)
- Convolution kernels use `Float64Array` accumulators

## Breaking
- `unique(x, { return_counts: true })` (and other return_* flags) returns `{ values, ... }` instead of a bare array
