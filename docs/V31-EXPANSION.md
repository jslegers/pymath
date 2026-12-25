# pymath v31 Expansion

## NumPy
- `nanargmax` / `nanargmin`
- `vectorize(fn)` — elementwise wrapper for scalar functions

## SciPy
- `stats.energy_distance`
- `stats.circmean`
- `stats.gaussian_kde` — 1-D Scott-bandwidth KDE with `.pdf` / `.evaluate`

## pandas
- `DataFrame.pipe(fn, ...args)`
- `crosstab(index, columns, { normalize })`

## Polars
- Expr: `quantile(q)`, `mode()`, `isUnique()`, `isDuplicated()`

## Examples
- `examples/v31-kitchen-sink.mjs`
