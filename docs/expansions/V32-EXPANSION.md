# pymath v32 Expansion

## NumPy
- `corrcoef(x, y?)` — Pearson correlation (matrix or 2-vector)
- `average(a, { weights })` — weighted mean

## SciPy
- `stats.sem` / `stats.variation`
- `signal.windows.{hann,hamming,blackman,boxcar}`

## pandas
- `Series.clip({ lower, upper })`

## Polars
- `Expr.nUnique()`, `strSlice(start, length?)`, `strReplaceAll(pattern, replacement)`

## Examples
- `examples/v32-stats-windows.mjs`
