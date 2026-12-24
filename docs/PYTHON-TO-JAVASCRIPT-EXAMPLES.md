# Python-to-pymath examples

This guide shows common numerical and tabular workflows in Python and their
`pymath` equivalents in JavaScript. The Python snippets use familiar APIs from
the Python standard library, NumPy, pandas, and SciPy. The JavaScript snippets
use only APIs currently provided by `pymath`.

`pymath` is inspired by these libraries; it is **not** a drop-in replacement.
In particular, its NumPy- and pandas-inspired APIs implement focused subsets.
Check the [README](../README.md) for supported operations and limitations.

## 1. Scalar mathematics (`math`)

**Python**

```python
import math

length = math.hypot(3, 4)
angle_degrees = math.degrees(math.pi / 4)
print(length)          # 5.0
print(angle_degrees)   # 45.0
```

**JavaScript with pymath**

```js
import math from 'pymath';

const length = math.hypot(3, 4);
const angleDegrees = math.degrees(math.pi / 4);
console.log(length);        // 5
console.log(angleDegrees);  // 45
```

The default export provides a Python-`math`-inspired namespace. You can also
import named functions and constants:

```js
import { hypot, factorial, pi, tau } from 'pymath';

console.log(hypot(5, 12)); // 13
console.log(factorial(5)); // 120
console.log(pi, tau);
```

## 2. Arrays, broadcasting, and reductions (NumPy)

**Python**

```python
import numpy as np

a = np.array([[1, 2, 3], [4, 5, 6]])
b = a + np.array([10, 20, 30])  # row-wise broadcasting

print(b)
# [[11 22 33]
#  [14 25 36]]

print(np.sum(a))          # 21
print(np.mean(a, axis=0)) # [2.5 3.5 4.5]
```

**JavaScript with pymath**

```js
import np from 'pymath/numpy';

const a = np.array([[1, 2, 3], [4, 5, 6]]);
const b = np.add(a, [10, 20, 30]); // row-wise broadcasting

console.log(b.toArray());
// [[11, 22, 33], [14, 25, 36]]

console.log(np.sum(a));             // 21
console.log(np.mean(a, 0).toArray()); // [2.5, 3.5, 4.5]
```

For convenience, `pymath` also exports `np` from its package root:

```js
import { np, array, arange, zeros } from 'pymath';

const sequence = arange(0, 5);
const grid = zeros([2, 3]);
const values = array([1, 2, 3]);
```

Use `toArray()` (or `tolist()`) when you need ordinary JavaScript arrays.
`NDArray.data` exposes the underlying typed-array storage.

## 3. Shape changes, slicing, and matrix multiplication

**Python**

```python
import numpy as np

a = np.arange(1, 7).reshape(2, 3)
print(a.T)
# [[1 4]
#  [2 5]
#  [3 6]]

left = np.array([[1, 2], [3, 4]])
right = np.array([[2, 0], [1, 2]])
print(left @ right)
# [[ 4  4]
#  [10  8]]
```

**JavaScript with pymath**

```js
import np from 'pymath/numpy';

const a = np.arange(1, 7).reshape(2, 3);
console.log(a.transpose().toArray());
// [[1, 4], [2, 5], [3, 6]]

const left = np.array([[1, 2], [3, 4]]);
const right = np.array([[2, 0], [1, 2]]);
console.log(np.matmul(left, right).toArray());
// [[4, 4], [10, 8]]
```

Basic slices, transposes, and compatible reshapes share storage. Advanced
indexing returns a copy. The current advanced-indexing implementation supports
one indexed axis per operation.

## 4. Tabular data (pandas)

**Python**

```python
import pandas as pd

sales = pd.DataFrame([
    {"region": "north", "revenue": 120},
    {"region": "south", "revenue": 90},
    {"region": "north", "revenue": 80},
])

print(sales["revenue"].mean())                 # 96.666...
print(sales.groupby("region")["revenue"].sum())
print(sales.sort_values("revenue", ascending=False).head(2))
```

**JavaScript with pymath**

```js
import { DataFrame } from 'pymath/pandas';

const sales = new DataFrame([
  { region: 'north', revenue: 120 },
  { region: 'south', revenue: 90 },
  { region: 'north', revenue: 80 },
]);

console.log(sales.get('revenue').mean()); // 96.666...
console.log(sales.groupBy('region').sum().toRecords());
console.log(sales.sortValues('revenue', false).head(2).toRecords());
```

`DataFrame` accepts an array of row objects or a column-oriented object.
Use `toRecords()` for row objects, `toArray()` for row arrays, and `toCSV()`
for CSV text.

## 5. Reading CSV and handling missing values

**Python**

```python
import pandas as pd
from io import StringIO

csv_text = "name,value\\na,10\\nb,\\nc,30"
frame = pd.read_csv(StringIO(csv_text))
clean = frame.dropna()
filled = frame.fillna({"value": 0})
```

**JavaScript with pymath**

```js
import { readCSV } from 'pymath/pandas';

const csvText = 'name,value\\na,10\\nb,\\nc,30';
const frame = readCSV(csvText);
const clean = frame.dropna();
const filled = frame.fillna({ value: 0 });

console.log(clean.toRecords());
// [{ name: 'a', value: 10 }, { name: 'c', value: 30 }]
console.log(filled.toRecords());
// [{ name: 'a', value: 10 }, { name: 'b', value: 0 }, { name: 'c', value: 30 }]
```

Missing values are represented as `null` (and `undefined`/`NaN` are treated as
missing by relevant operations). `dropna()` currently supports row-wise
dropping; see the README for its supported options.

## 6. Descriptive statistics

**Python**

```python
import numpy as np
from statistics import median

values = [2, 4, 4, 8]
print(np.mean(values))   # 4.5
print(np.var(values))    # 5.0 (population variance)
print(median(values))    # 4.0
```

**JavaScript with pymath**

```js
import * as stats from 'pymath/statistics';

const values = [2, 4, 4, 8];
console.log(stats.mean(values));                 // 4.5
console.log(stats.variance(values, { sample: false })); // 5
console.log(stats.median(values));               // 4
```

The `statistics` module also exports `stdev`, `quantile`, `covariance`,
`correlation`, and `mode`. Its variance defaults to sample variance; pass
`{ sample: false }` for population variance, as in `numpy.var`.

## 7. Numerical integration (SciPy-style workflow)

**Python**

```python
from scipy.integrate import quad

area, estimated_error = quad(lambda x: x * x, 0, 1)
print(area)  # approximately 0.3333333333
```

**JavaScript with pymath**

```js
import { integrate, trapezoid } from 'pymath';

const area = integrate(x => x * x, 0, 1);
const sampledArea = trapezoid(x => x * x, 0, 1, 1000);

console.log(area);        // approximately 1/3
console.log(sampledArea); // approximately 1/3
```

`integrate` uses adaptive Simpson integration and returns the integral value
only; it does not return SciPy's estimated-error tuple. `trapezoid` uses a
fixed number of trapezoids.

## 8. Interpolation

**Python**

```python
import numpy as np

x = np.array([0, 1, 2])
y = np.array([0, 2, 4])
print(np.interp(1.5, x, y))  # 3.0
```

**JavaScript with pymath**

```js
import { linearTable } from 'pymath';

const x = [0, 1, 2];
const y = [0, 2, 4];
console.log(linearTable(x, y, 1.5)); // 3
```

`linearTable` expects matching arrays with at least two strictly increasing
x-coordinates. Values outside the table's domain throw unless
`{ extrapolate: true }` is passed.

## 9. Linear algebra

**Python**

```python
import numpy as np

a = np.array([[2.0, 1.0], [5.0, 3.0]])
print(np.linalg.det(a))       # 1.0
print(np.linalg.solve(a, [1, 2]))  # [1.0, -1.0]
```

**JavaScript with pymath**

```js
import { Matrix } from 'pymath';

const a = Matrix.from([[2, 1], [5, 3]]);
console.log(a.determinant()); // 1
console.log(a.solve([1, 2])); // [1, -1]
```

The `Matrix` class provides dense matrix construction, identity/zero
factories, indexing, transpose, multiplication, determinant, and linear
system solving.

## 10. Complex numbers and FFT

**Python**

```python
import numpy as np

z = 3 + 4j
print(abs(z))                 # 5.0

signal = np.array([1, 0, 0, 0])
spectrum = np.fft.fft(signal)
restored = np.fft.ifft(spectrum)
```

**JavaScript with pymath**

```js
import { Complex, fft, ifft } from 'pymath';

const z = new Complex(3, 4);
console.log(z.abs()); // 5

const signal = [1, 0, 0, 0].map(value => new Complex(value, 0));
const spectrum = fft(signal);
const restored = ifft(spectrum);
console.log(restored.map(value => [value.re, value.im]));
```

The current FFT implementation requires a non-empty power-of-two input length.
`Complex` instances expose `re` and `im` and provide arithmetic methods such
as `add`, `sub`, `mul`, `div`, `conj`, `abs`, and `arg`.

## 11. Reproducible random numbers

**Python**

```python
import numpy as np

rng = np.random.default_rng(42)
samples = rng.random(4)
```

**JavaScript with pymath**

```js
import np from 'pymath/numpy';

const rng = np.default_rng(42);
const samples = rng.random([4]);
console.log(samples.toArray());
```

Using the same seed makes repeated runs within `pymath` reproducible. Do not
expect the generated sequence to match NumPy's sequence: the generators are
independent implementations.

## Import paths at a glance

| Purpose | Import |
| --- | --- |
| Scalar math, Matrix, Complex, integration, FFT | `import ... from 'pymath'` |
| NumPy-inspired arrays | `import np from 'pymath/numpy'` |
| DataFrame and Series | `import { DataFrame } from 'pymath/pandas'` |
| Descriptive statistics | `import * as stats from 'pymath/statistics'` |
| Shared typed storage | `import { SharedStorage } from 'pymath/storage'` |
| Shared-storage/DataFrame helpers | `import { summarizeSharedColumn } from 'pymath/table-ops'` |

For browser applications, use the package's browser entry point and run the
examples in an environment that supports JavaScript ES modules.
