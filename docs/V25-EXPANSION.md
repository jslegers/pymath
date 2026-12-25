# pymath v25 Expansion

## NumPy
- `logspace`, `geomspace`
- `trapz` / `trapezoid`
- `nanpercentile`
- `atleast_1d`, `atleast_2d`, `broadcast_to` (common cases)
- Faster `histogram` / `bincount` (typed buffers, single-pass min/max)

## SciPy
- `stats.ks_2samp` — two-sample Kolmogorov–Smirnov with asymptotic p-value approximation

## Polars
- `Expr.cumsum()`, `Expr.diff(n)`

## Performance
- Histogram min/max without spread `Math.min(...a)`
- Bincount uses `Int32Array` ids + `Float64Array` accumulators

## Examples
- `examples/numpy-v25.mjs`
- `examples/stats-pipeline-v25.mjs`

## Tests
- `tests/v25-expansion.test.js`
