# pymath v37 — pandas & Polars feature completeness

## pandas
- Series: `isin`, `between`, `astype`, `copy`, `equals`, `apply`, `interpolate`, `expanding`
- DataFrame: `sort_values`, `drop_duplicates`, `reset_index`, `set_index`, `reindex`, `copy`, `equals`, `apply`
- Helpers: `get_dummies`, `cut`, `qcut`

## Polars
- Expr: `shift` (null-safe `isNotNull`)
- LazyFrame: `rename`, `withRowCount`, `melt` / `unpivot`

## Docs
- Rewrote `docs/PANDAS-API.md`, added `docs/POLARS-API.md`
