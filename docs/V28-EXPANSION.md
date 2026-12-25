# pymath v28 Expansion

## pandas
- `Series.value_counts({ normalize, sort, ascending, dropna })`
- `Series.pct_change(periods)`
- `Series.nlargest(n)` / `nsmallest(n)`
- `Series.ewm({ alpha, span, adjust })`
- `DataFrame.nlargest(n, columns)` / `nsmallest(n, columns)`

## Polars
- Expr: `std()`, `var()`, `median()` aggregations
- LazyFrame: `head`, `tail`, `slice`, `dropNulls`, `sample({ seed })`

## SciPy
- `stats.entropy(pk, qk?, { base })` — Shannon / KL

## Examples
- `examples/pandas-polars-v28.mjs`
