# pandas API reference

This is the public API exported by `pymath/pandas`. It is a pandas-inspired JavaScript implementation, not a complete pandas port.

| API | Kind | Description |
|---|---|---|
| `DataFrame` | Function / class | Column-oriented tabular data structure with pandas-inspired operations. |
| `Series` | Function / class | One-dimensional labeled data structure with missing-value and rolling operations. |
| `concat` | Function / class | Concatenate DataFrames row-wise. |
| `merge` | Function / class | Join two DataFrames using one or more key columns. |
| `pandas` | Namespace / object | Namespace containing the pandas-compatible DataFrame and Series API. |
| `readCSV` | Function / class | Parse CSV text into a DataFrame. |

## Series instance API

| API | Kind | Description |
|---|---|---|
| `length` | Getter | Series operation length. See the implementation for supported arguments and edge-case behavior. |
| `size` | Getter | Series operation size. See the implementation for supported arguments and edge-case behavior. |
| `dt` | Getter | Series operation dt. See the implementation for supported arguments and edge-case behavior. |
| `at` | Method | Series operation at. See the implementation for supported arguments and edge-case behavior. |
| `toArray` | Method | Series operation toArray. See the implementation for supported arguments and edge-case behavior. |
| `tolist` | Method | Series operation tolist. See the implementation for supported arguments and edge-case behavior. |
| `toJSON` | Method | Series operation toJSON. See the implementation for supported arguments and edge-case behavior. |
| `map` | Method | Series operation map. See the implementation for supported arguments and edge-case behavior. |
| `filter` | Method | Series operation filter. See the implementation for supported arguments and edge-case behavior. |
| `sum` | Method | Series operation sum. See the implementation for supported arguments and edge-case behavior. |
| `mean` | Method | Series operation mean. See the implementation for supported arguments and edge-case behavior. |
| `min` | Method | Series operation min. See the implementation for supported arguments and edge-case behavior. |
| `max` | Method | Series operation max. See the implementation for supported arguments and edge-case behavior. |
| `count` | Method | Series operation count. See the implementation for supported arguments and edge-case behavior. |
| `isna` | Method | Series operation isna. See the implementation for supported arguments and edge-case behavior. |
| `notna` | Method | Series operation notna. See the implementation for supported arguments and edge-case behavior. |
| `fillna` | Method | Series operation fillna. See the implementation for supported arguments and edge-case behavior. |
| `dropna` | Method | Series operation dropna. See the implementation for supported arguments and edge-case behavior. |
| `unique` | Method | Series operation unique. See the implementation for supported arguments and edge-case behavior. |
| `valueCounts` | Method | Series operation valueCounts. See the implementation for supported arguments and edge-case behavior. |
| `sortValues` | Method | Series operation sortValues. See the implementation for supported arguments and edge-case behavior. |
| `rolling` | Method | Series operation rolling. See the implementation for supported arguments and edge-case behavior. |

## DataFrame instance API

| API | Kind | Description |
|---|---|---|
| `shape` | Getter | DataFrame operation shape. See the implementation for supported arguments and edge-case behavior. |
| `length` | Getter | DataFrame operation length. See the implementation for supported arguments and edge-case behavior. |
| `empty` | Getter | DataFrame operation empty. See the implementation for supported arguments and edge-case behavior. |
| `get` | Method | DataFrame operation get. See the implementation for supported arguments and edge-case behavior. |
| `set` | Method | DataFrame operation set. See the implementation for supported arguments and edge-case behavior. |
| `select` | Method | DataFrame operation select. See the implementation for supported arguments and edge-case behavior. |
| `drop` | Method | DataFrame operation drop. See the implementation for supported arguments and edge-case behavior. |
| `head` | Method | DataFrame operation head. See the implementation for supported arguments and edge-case behavior. |
| `tail` | Method | DataFrame operation tail. See the implementation for supported arguments and edge-case behavior. |
| `filter` | Method | DataFrame operation filter. See the implementation for supported arguments and edge-case behavior. |
| `sortValues` | Method | DataFrame operation sortValues. See the implementation for supported arguments and edge-case behavior. |
| `isna` | Method | DataFrame operation isna. See the implementation for supported arguments and edge-case behavior. |
| `notna` | Method | DataFrame operation notna. See the implementation for supported arguments and edge-case behavior. |
| `dropna` | Method | DataFrame operation dropna. See the implementation for supported arguments and edge-case behavior. |
| `fillna` | Method | DataFrame operation fillna. See the implementation for supported arguments and edge-case behavior. |
| `mean` | Method | DataFrame operation mean. See the implementation for supported arguments and edge-case behavior. |
| `describe` | Method | DataFrame operation describe. See the implementation for supported arguments and edge-case behavior. |
| `groupBy` | Method | DataFrame operation groupBy. See the implementation for supported arguments and edge-case behavior. |
| `pivotTable` | Method | DataFrame operation pivotTable. See the implementation for supported arguments and edge-case behavior. |
| `resample` | Method | DataFrame operation resample. See the implementation for supported arguments and edge-case behavior. |
| `rename` | Method | DataFrame operation rename. See the implementation for supported arguments and edge-case behavior. |
| `dropDuplicates` | Method | DataFrame operation dropDuplicates. See the implementation for supported arguments and edge-case behavior. |
| `sample` | Method | DataFrame operation sample. See the implementation for supported arguments and edge-case behavior. |
| `assign` | Method | DataFrame operation assign. See the implementation for supported arguments and edge-case behavior. |
| `resetIndex` | Method | DataFrame operation resetIndex. See the implementation for supported arguments and edge-case behavior. |
| `nunique` | Method | DataFrame operation nunique. See the implementation for supported arguments and edge-case behavior. |
| `valueCounts` | Method | DataFrame operation valueCounts. See the implementation for supported arguments and edge-case behavior. |
| `cumsum` | Method | DataFrame operation cumsum. See the implementation for supported arguments and edge-case behavior. |
| `corr` | Method | DataFrame operation corr. See the implementation for supported arguments and edge-case behavior. |
| `toRecords` | Method | DataFrame operation toRecords. See the implementation for supported arguments and edge-case behavior. |
| `toArray` | Method | DataFrame operation toArray. See the implementation for supported arguments and edge-case behavior. |
| `toJSON` | Method | DataFrame operation toJSON. See the implementation for supported arguments and edge-case behavior. |
| `toCSV` | Method | DataFrame operation toCSV. See the implementation for supported arguments and edge-case behavior. |
| `toCSVChunks` | Method | DataFrame operation toCSVChunks. See the implementation for supported arguments and edge-case behavior. |
| `toArrowTable` | Method | DataFrame operation toArrowTable. See the implementation for supported arguments and edge-case behavior. |
| `toJSONLines` | Method | DataFrame operation toJSONLines. See the implementation for supported arguments and edge-case behavior. |

## Supported behavior notes

- DataFrame construction accepts record arrays and column-oriented objects.
- Missing values include `null`, `undefined`, and numeric `NaN`.
- Grouping, joins, rolling calculations, resampling, CSV, JSON, and Arrow operations are available where exposed by the implementation.
- Date/time, aggregation, and join options are intentionally limited to the rules implemented in this package.
