# PyMath v21: Polars-style queries and SciPy-style scientific computing

PyMath v21 adds dependency-free JavaScript APIs inspired by commonly used parts of
[Polars](https://pola.rs/) and [SciPy](https://scipy.org/). These are compatible,
focused APIs—not complete reimplementations of either Python project.

## Polars-inspired API

Import the lazy query API from the package root or `pymath/polars`:

```js
import { DataFrame, lazy, col } from 'pymath';

const df = new DataFrame({
  region: ['north', 'south', 'north'],
  sales: [10, 20, 30],
  units: [1, 2, 3]
});

const result = lazy(df)
  .filter(col('sales').gt(10))
  .withColumns(col('sales').mul(col('units')).alias('revenue'))
  .select('region', col('revenue'))
  .sort('revenue', { descending: true })
  .limit(10)
  .collect();

console.log(result.toRecords());
```

`lazy(frame)` creates a `LazyFrame`. `filter`, `select`, `withColumns`,
`withColumn`, `drop`, `sort`, `limit`, and `groupBy` build a chain. Execution
occurs at `collect()` (or `await collectAsync()`). `explain()` returns a compact
operation-plan summary. Expressions are created with `col(name)`, `lit(value)`,
and `when(condition).then(value).otherwise(value)`. Expressions support
arithmetic, comparisons, boolean operations, `cast`, `alias`, `abs`, `sqrt`,
and `log`.

```js
import { lazy, col, when } from 'pymath/polars';

const lf = lazy([{name:'Ada', score:91}, {name:'Lin', score:72}])
  .withColumn('passed',
    when(col('score').ge(80)).then(true).otherwise(false))
  .select('name', 'passed');

console.log(lf.collect().toRecords());
```

Group aggregation accepts an object mapping columns to operations:

```js
const totals = lazy(df).groupBy('region')
  .agg({ sales: ['sum', 'mean', 'max'], units: 'count' })
  .collect();
```

Supported group operations include `sum`, `mean`, `min`, `max`, `count`,
`median`, `variance` (`var`), `std`, `nunique`, `first`, and `last`, subject
to the underlying DataFrame GroupBy implementation.

## SciPy-inspired API

Import the namespace or individual modules:

```js
import { scipy } from 'pymath';

const summary = scipy.stats.describe([1, 2, 3, 4, 5]);
const correlation = scipy.stats.pearsonr([1, 2, 3], [2, 4, 5]);
const area = scipy.integrate.quad(x => Math.sin(x), 0, Math.PI);
const root = scipy.optimize.brentq(x => x * x - 2, 0, 2);
const line = scipy.interpolate.interp1d([0, 1, 2], [0, 2, 4]);
console.log(summary.mean, correlation.statistic, area, root, line(1.5));
```

Available modules and key functions:

- `scipy.stats`: `describe`, `zscore`, `pearsonr`, `spearmanr`, `ttest1samp`,
  and `norm.pdf`, `norm.cdf`, `norm.ppf`.
- `scipy.linalg`: `norm`, `solve`, `det`, `inv`, `lstsq`, and limited `eigvals`.
- `scipy.integrate`: `trapezoid`, `simpson`, and adaptive Simpson `quad`.
- `scipy.optimize`: finite-difference gradient `minimize`, bisection-based
  `brentq`, and scalar Newton `root`.
- `scipy.interpolate`: `interp1d` with linear or nearest interpolation.
- `scipy.special`: `erf`, `erfc`, and `gamma`.

Statistical test `pvalue` fields are currently `NaN`; this release reports
statistics but does not yet implement full probability-tail calculations.
`linalg.eigvals` currently supports 1x1 and 2x2 matrices. `lstsq` uses the
normal-equation formulation and is intended for small, well-conditioned
problems. The API is pure JavaScript and does not download Python packages.

## Architecture and performance

The lazy query interface records transformations and evaluates them on
`collect()`, allowing callers to compose work without materializing intermediate
DataFrames between each call. Expressions are immutable and row evaluation is
centralized. Existing typed-array NDArray, shared-storage, worker, WebAssembly,
and adaptive-backend paths remain available and unchanged. Prefer typed arrays
for large numeric workloads and benchmark representative data before selecting
a backend; lazy execution does not imply parallel execution or automatic
predicate pushdown in this release.

## Compatibility

This release adds focused Polars/SciPy-inspired functionality. It does not claim
full API parity, streaming execution, distributed query planning, sparse matrix
support, or SciPy's complete statistical distributions and solvers.


## SciPy stats (recent)

| Function | Notes |
|----------|-------|
| `stats.iqr(x)` | Interquartile range |
| `stats.sem` / `stats.variation` | Standard error / coefficient of variation |
| `stats.energy_distance` / `stats.wasserstein_distance` | Distribution distances |
| `stats.gaussian_kde` | 1-D Scott-bandwidth KDE |
| `stats.circmean` | Circular mean |
| `signal.windows.*` | `hann`, `hamming`, `blackman`, `boxcar` |

## Polars Expr (recent)

| Method | Notes |
|--------|-------|
| `round(decimals)` | Null-safe rounding |
| `abs`, `isNull`, `isNotNull` | Null-safe |
| `strSlice`, `strReplaceAll` | String helpers |
| `quantile`, `mode`, `isDuplicated`, `isUnique`, `nUnique` | Aggregations / flags |
