# PyMath v22 — pandas, Polars, SciPy and NumPy expansion

This release adds focused JavaScript APIs inspired by the named Python libraries. It does not claim complete API compatibility.

## pandas-inspired additions

`DataFrame.corr(method = 'pearson' | 'spearman')` computes pairwise numeric-column correlations while excluding missing pairs. `DataFrame.join(other, { on, leftOn, rightOn, how, suffixes })` provides a DataFrame-oriented join wrapper over the existing hash-join implementation.

```js
import { DataFrame } from 'pymath';
const df = new DataFrame({ id: [1, 2, 3], sales: [10, 20, 30], cost: [4, 8, 12] });
console.log(df.corr().toRecords());
const result = df.join(new DataFrame({ id: [2, 3], region: ['EU', 'US'] }), { on: 'id', how: 'left' });
```

## Polars-inspired additions

Expressions now include `isIn`, `between`, `fillNull`, `round`, `floor`, `ceil`, `lower`, `upper`, `contains` and `isFinite`. Lazy frames add `unique`, `join` and `reverse`.

```js
import { lazy, col } from 'pymath/polars';
const result = lazy([{ city: 'Ghent', value: 4 }, { city: 'Liège', value: 8 }])
  .filter(col('value').between(4, 8))
  .withColumn('city_upper', col('city').upper())
  .unique().collect();
```

## SciPy-inspired additions

`scipy.stats` adds median absolute deviation, percentile-of-score and simple linear regression. `scipy.integrate.cumulative_trapezoid` returns cumulative trapezoidal integrals. `scipy.optimize.minimize_scalar` performs bounded golden-section minimization.

```js
import { scipy } from 'pymath/scipy';
const fit = scipy.stats.linregress([1, 2, 3], [3, 5, 7]);
const area = scipy.integrate.cumulative_trapezoid([0, 1, 2]);
const minimum = scipy.optimize.minimize_scalar(x => (x - 3) ** 2, { bounds: [0, 6] });
```

## NumPy-inspired additions

`meshgrid`, `histogram`, `bincount` and one-dimensional `gradient` are available from the package root and the NumPy namespace.

```js
import { meshgrid, histogram, bincount, gradient } from 'pymath';
const [xx, yy] = meshgrid([1, 2], [10, 20]);
const [counts, edges] = histogram([0, 1, 2, 3], { bins: 3, range: [0, 3] });
const frequencies = bincount([0, 1, 1, 3], { minlength: 5 });
const slopes = gradient([0, 1, 4]);
```

### Scope and limitations

These are dependency-free, focused implementations. Correlation is pairwise-complete; the Polars lazy engine still evaluates in JavaScript at `collect()`; SciPy's regression does not calculate inferential p-values; scalar minimization is bounded golden-section search; and `gradient` currently supports one-dimensional arrays only. Numerical edge cases and API differences are not intended to match every behavior of the Python libraries.
