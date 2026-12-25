# pymath v24 Expansion

## NumPy
- `unique(x, { return_counts, return_index, return_inverse })` — options return `{ values, ... }` (breaking only when options are passed; bare `unique(x)` still returns an array).
- `convolve(a, v, mode)` — `full` | `same` | `valid`
- `moving_average(x, window, { center })`

## FFT
- Faster radix-2 path (scalar twiddle recurrence)
- `periodogram(realSignal)` — power spectrum via `rfft`

## SciPy
- `stats.bootstrap(data, statistic, opts)` — percentile CI + SE
- `stats.ewma(data, { alpha, adjust })`
- `signal.smooth` (boxcar), `signal.gaussian_filter1d`

## Polars
- `Expr.rollingMean(window)`, `Expr.lag(n)` (row-context evaluation)

## Breaking notes
- `unique` with any return_* option returns an object instead of an NDArray.
- `integrate.quad` returns a number by default; `{ full_output: true }` returns `{ value, abserr }` (established in v23.1).

## Examples
- `examples/numpy-v24.mjs`
- `examples/scipy-signal-v24.mjs`
