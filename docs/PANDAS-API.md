# pandas-Style Tabular Data (`DataFrame` & `Series`)

Back to [Core Features Reference](CORE-FEATURES.md).

## Columnar Model

- `DataFrame` stores columns as vectors and supports construction from record arrays, column maps, or zero-copy `SharedStorage` maps via `dataFrameFromSharedColumns()`.
- `Series` wraps column values with optional `nullMask` tracking and index labels.

## Selection, Missing Data & Transforms

- Selection & ordering: `get`, `set`, `select`, `drop`, `head`, `tail`, `filter`, `sortValues`, `describe`.
- Missing values: `isna`, `notna`, `fillna`, `dropna` (row-wise, honoring both missing sentinels and active `nullMasks`).
- Time series & windows: `Series.dt` (`year`, `month`, `day`, `hour`, `minute`, `weekday`, `toDate`, `floor`), `rolling(window, options)`, and `DataFrame.resample()`.
- Grouping, pivots & joins: `groupBy(...).agg()/sum()/mean()`, `pivotTable()`, `concat()`, and `merge()` (`inner`, `left`, `right`, `outer`, `cross`, multi-key).

## Serialization & Interchange

- CSV: `readCSV`, `toCSV`, `toCSVChunks`.
- JSON / JSONL: `encodeDataFrameJSON`, `decodeDataFrameJSON`, `toJSONLines`, `fromJSON`.
- Arrow: `toArrowTable` / `fromArrowTable` (dependency-free columnar descriptor) and optional `toArrowIPC` / `fromArrowIPC` (`apache-arrow`).
