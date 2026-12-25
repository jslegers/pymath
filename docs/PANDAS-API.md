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
| `length` | Getter | Series operation length. Arguments: `length()`. See implementation edge-case behavior. |
| `size` | Getter | Series operation size. Arguments: see source signature. See implementation edge-case behavior. |
| `dt` | Getter | Series operation dt. Arguments: see source signature. See implementation edge-case behavior. |
| `at` | Method | Series operation at. Arguments: see source signature. See implementation edge-case behavior. |
| `toArray` | Method | Series operation toArray. Arguments: `toArray()`. See implementation edge-case behavior. |
| `tolist` | Method | Series operation tolist. Arguments: see source signature. See implementation edge-case behavior. |
| `toJSON` | Method | Series operation toJSON. Arguments: see source signature. See implementation edge-case behavior. |
| `map` | Method | Series operation map. Arguments: `map(fn)`. See implementation edge-case behavior. |
| `filter` | Method | Series operation filter. Arguments: `filter(fn)`. See implementation edge-case behavior. |
| `sum` | Method | Series operation sum. Arguments: `sum()`. See implementation edge-case behavior. |
| `mean` | Method | Series operation mean. Arguments: `mean()`. See implementation edge-case behavior. |
| `min` | Method | Series operation min. Arguments: see source signature. See implementation edge-case behavior. |
| `max` | Method | Series operation max. Arguments: see source signature. See implementation edge-case behavior. |
| `count` | Method | Series operation count. Arguments: see source signature. See implementation edge-case behavior. |
| `isna` | Method | Series operation isna. Arguments: `isna()`. See implementation edge-case behavior. |
| `notna` | Method | Series operation notna. Arguments: see source signature. See implementation edge-case behavior. |
| `fillna` | Method | Series operation fillna. Arguments: see source signature. See implementation edge-case behavior. |
| `dropna` | Method | Series operation dropna. Arguments: `dropna({axis='rows',how='any',subset=this.columns}={})`. See implementation edge-case behavior. |
| `unique` | Method | Series operation unique. Arguments: `unique(x)`. See implementation edge-case behavior. |
| `valueCounts` | Method | Series operation valueCounts. Arguments: `valueCounts(col)`. See implementation edge-case behavior. |
| `sortValues` | Method | Series operation sortValues. Arguments: `sortValues(by,ascending=true)`. See implementation edge-case behavior. |
| `pctChange` | Method | Series operation pctChange. Arguments: see source signature. See implementation edge-case behavior. |
| `rolling` | Method | Series operation rolling. Arguments: see source signature. See implementation edge-case behavior. |

## DataFrame instance API

| API | Kind | Description |
|---|---|---|
| `shape` | Getter | DataFrame operation shape. Arguments: `shape()`. See implementation edge-case behavior. |
| `length` | Getter | DataFrame operation length. Arguments: `length()`. See implementation edge-case behavior. |
| `empty` | Getter | DataFrame operation empty. Arguments: see source signature. See implementation edge-case behavior. |
| `get` | Method | DataFrame operation get. Arguments: `get(...c)`. See implementation edge-case behavior. |
| `set` | Method | DataFrame operation set. Arguments: `set(column,values)`. See implementation edge-case behavior. |
| `select` | Method | DataFrame operation select. Arguments: `select(cols)`. See implementation edge-case behavior. |
| `drop` | Method | DataFrame operation drop. Arguments: see source signature. See implementation edge-case behavior. |
| `head` | Method | DataFrame operation head. Arguments: see source signature. See implementation edge-case behavior. |
| `tail` | Method | DataFrame operation tail. Arguments: see source signature. See implementation edge-case behavior. |
| `filter` | Method | DataFrame operation filter. Arguments: `filter(fn)`. See implementation edge-case behavior. |
| `sortValues` | Method | DataFrame operation sortValues. Arguments: `sortValues(by,ascending=true)`. See implementation edge-case behavior. |
| `isna` | Method | DataFrame operation isna. Arguments: `isna()`. See implementation edge-case behavior. |
| `notna` | Method | DataFrame operation notna. Arguments: see source signature. See implementation edge-case behavior. |
| `dropna` | Method | DataFrame operation dropna. Arguments: `dropna({axis='rows',how='any',subset=this.columns}={})`. See implementation edge-case behavior. |
| `fillna` | Method | DataFrame operation fillna. Arguments: see source signature. See implementation edge-case behavior. |
| `mean` | Method | DataFrame operation mean. Arguments: `mean()`. See implementation edge-case behavior. |
| `describe` | Method | DataFrame operation describe. Arguments: `describe()`. See implementation edge-case behavior. |
| `groupBy` | Method | DataFrame operation groupBy. Arguments: `groupBy(col)`. See implementation edge-case behavior. |
| `pivotTable` | Method | DataFrame operation pivotTable. Arguments: `pivotTable({index,columns,values,aggfunc='mean',fillValue=null})`. See implementation edge-case behavior. |
| `resample` | Method | DataFrame operation resample. Arguments: `resample(rule,{on,closed='left',label='left'}={})`. See implementation edge-case behavior. |
| `rename` | Method | DataFrame operation rename. Arguments: `rename(columns={})`. See implementation edge-case behavior. |
| `duplicated` | Method | DataFrame operation duplicated. Arguments: `duplicated(subset=this.columns,keep='first')`. See implementation edge-case behavior. |
| `dropDuplicates` | Method | DataFrame operation dropDuplicates. Arguments: `dropDuplicates(subset=this.columns,keep='first')`. See implementation edge-case behavior. |
| `sample` | Method | DataFrame operation sample. Arguments: `sample(n=1,{replace=false,seed=null}={})`. See implementation edge-case behavior. |
| `assign` | Method | DataFrame operation assign. Arguments: `assign(obj)`. See implementation edge-case behavior. |
| `resetIndex` | Method | DataFrame operation resetIndex. Arguments: `resetIndex({drop=false}={})`. See implementation edge-case behavior. |
| `nunique` | Method | DataFrame operation nunique. Arguments: `nunique()`. See implementation edge-case behavior. |
| `valueCounts` | Method | DataFrame operation valueCounts. Arguments: `valueCounts(col)`. See implementation edge-case behavior. |
| `cumsum` | Method | DataFrame operation cumsum. Arguments: `cumsum(cols=null)`. See implementation edge-case behavior. |
| `corr` | Method | DataFrame operation corr. Arguments: `corr()`. See implementation edge-case behavior. |
| `toRecords` | Method | DataFrame operation toRecords. Arguments: `toRecords()`. See implementation edge-case behavior. |
| `toArray` | Method | DataFrame operation toArray. Arguments: `toArray()`. See implementation edge-case behavior. |
| `toJSON` | Method | DataFrame operation toJSON. Arguments: see source signature. See implementation edge-case behavior. |
| `toCSV` | Method | DataFrame operation toCSV. Arguments: `toCSV({header=true,delimiter=','}={})`. See implementation edge-case behavior. |
| `toCSVChunks` | Method | DataFrame operation toCSVChunks. Arguments: see source signature. See implementation edge-case behavior. |
| `toArrowTable` | Method | DataFrame operation toArrowTable. Arguments: `toArrowTable()`. See implementation edge-case behavior. |
| `toJSONLines` | Method | DataFrame operation toJSONLines. Arguments: `toJSONLines()`. See implementation edge-case behavior. |

## Supported behavior notes

- DataFrame construction accepts record arrays and column-oriented objects.
- Missing values include `null`, `undefined`, and numeric `NaN`.
- Grouping, joins, rolling calculations, resampling, CSV, JSON, and Arrow operations are available where exposed by the implementation.
- Date/time, aggregation, and join options are intentionally limited to the rules implemented in this package.


## Inspection (v34+)

| Method | Notes |
|--------|-------|
| `DataFrame.info()` | Human-readable row/column/dtype summary string |
| `DataFrame.memory_usage()` | Per-column byte estimate + `__total__` |
| `DataFrame.pipe(fn, ...args)` | Method chaining helper |
| `Series.clip({ lower, upper })` | Clip values |
| `crosstab(index, columns)` | Simple contingency table |
