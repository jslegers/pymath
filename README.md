# pymath

**pymath** is a cross-platform JavaScript numerical library for Node.js and browsers. It combines a Python-`math`-inspired scalar API with scientific utilities, a NumPy-inspired multidimensional array layer, optional worker pools, and an optional Rust/WebAssembly backend.

> `pymath` is an independent JavaScript implementation. It does not embed Python or depend on the Python NumPy package. Its array API is a useful NumPy-inspired subset, not a drop-in implementation of all NumPy features.

## Requirements

- Node.js 20+ (Node.js 24+ is the recommended performance target)
- Modern browser with ES modules, `Float64Array`, and Web Workers
- Python 3 only for the optional CPython API audit/reference oracle
- Rust, `wasm32-unknown-unknown`, and `wasm-pack` only to build the optional WASM module

## Install and quick start

```sh
npm install pymath
```

```js
import math, { Matrix, Complex, integrate, fft, np } from 'pymath';

console.log(math.hypot(3, 4)); // 5
const A = Matrix.from([[2, 1], [5, 3]]);
console.log(A.determinant());

const x = np.arange(0, 6).reshape(2, 3);
console.log(x.toArray());
console.log(np.add(x, [10, 20, 30]).toArray());
console.log(np.mean(x, 0).toArray());
```

The `np` export is a convenient namespace; `numpy` is an alias. You can also import the array API directly:

```js
import { array, zeros, ones, arange, linspace, add, mean, matmul } from 'pymath/numpy';
```

## NumPy-inspired arrays

Arrays are dense, row-major, `Float64Array`-backed values. The initial API includes:

- Construction: `array`, `asarray`, `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`
- Shape operations: `shape`, `ndim`, `size`, `reshape`, `transpose`, `toArray`, `tolist`, `item`
- Broadcasting and elementwise operations: `add`, `subtract`, `multiply`, `divide`, `power`, `maximum`, `minimum`, `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `floor`, `ceil`, `round`, `negative`
- Reductions/statistics: `sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `argmin`, `argmax`, `quantile`, `percentile`, `all`, `any`
- Array transforms: `concatenate`, `stack`, `vstack`, `hstack`, `diag`, `trace`, `cumsum`, `diff`, `clip`, `where`, `zerosLike`, `onesLike`
- Finite-value helpers: `isfinite`, `isnan`
- Linear algebra: 2-D `dot` and `matmul`

Example:

```js
import np from 'pymath/numpy';

const a = np.array([[1, 2, 3], [4, 5, 6]]);
const b = np.add(a, [10, 20, 30]); // broadcasting
console.log(b.toArray());
console.log(np.sum(a));             // 21
console.log(np.mean(a, 0).toArray()); // [2.5, 3.5, 4.5]
```

This is not yet a full NumPy port: dtype promotion, integer/boolean/string arrays, views/strides, advanced indexing, masked arrays, random, FFT conventions, generalized N-D matmul, einsum, sparse arrays, and the broader NumPy ecosystem are not implemented. `NDArray` currently stores binary64 values only. Use `toArray()` / `tolist()` for plain JavaScript nested arrays and `data` for the underlying typed storage.

## Pandas-inspired tabular data

A small tabular-data module is available as `pandas` or from the `pymath/pandas` subpath. It provides `DataFrame`, `Series`, `readCSV`, `concat`, and `merge`. This is a lightweight JavaScript subset, not a pandas-compatible implementation.

```js
import { DataFrame, readCSV, merge } from 'pymath/pandas';

const sales = new DataFrame([
  { region: 'north', revenue: 120 },
  { region: 'south', revenue: 90 },
  { region: 'north', revenue: 80 }
]);
console.log(sales.get('revenue').mean());
console.log(sales.groupBy('region').sum().toRecords());
console.log(sales.sortValues('revenue', false).head(2).toRecords());

const imported = readCSV('name,value\na,10\nb,20');
console.log(imported.toCSV());
```

Supported DataFrame operations include column selection (`get`, `select`, `set`, `drop`), row filtering, `head`/`tail`, sorting, `describe`, basic `groupBy().sum()/mean()/agg()`, CSV parsing/serialization, concatenation and equi-joins with `merge`. Series includes mapping, filtering, basic reductions, uniqueness and value counts. Data is held as JavaScript arrays; this layer does not implement pandas' index alignment, nullable extension dtypes, MultiIndex, time series, categorical types, query engine, or full groupby/join semantics.

## Scalar and scientific functionality

- Python-inspired `math` names, constants, floating-point helpers and integer combinatorics.
- `BigInt`-aware factorial, gcd, lcm, integer square root, combinations, permutations and product helpers (with explicit mixed-type restrictions).
- Dense `Matrix`, complex arithmetic, adaptive Simpson integration, trapezoidal integration, linear/Hermite interpolation, descriptive statistics and radix-2 FFT/IFFT.
- Browser worker pool, Node.js `worker_threads` pool, workload-specific adaptive backend benchmarking, and optional Rust/WASM batch kernels.

## Node.js support

Node.js 20 remains supported. Node.js 24+ is the recommended performance target; newer runtime features are used only where available, with compatible behavior retained for Node 20. The package root resolves to the Node entry point in Node.js. The browser entry remains portable and does not import Node built-ins.

```js
import math, { WorkerPool } from 'pymath';
// Explicit alternative: import math, { WorkerPool } from 'pymath/node';

const pool = new WorkerPool({ size: 2 });
try {
  const norm = await pool.run('hypotBatch', { values: [3, 4] });
  console.log(norm);
} finally {
  await pool.close();
}
```

## Optional WebAssembly backend

Install Rust with the `wasm32-unknown-unknown` target and `wasm-pack`, then run:

```sh
npm run build:wasm
```

The JavaScript fallback remains available if the generated module is absent. Rust currently implements batch hypot and polynomial evaluation. Benchmark on the actual target device and workload before selecting a backend; WASM is not assumed to be faster.

## Tests, benchmarks and CI

```sh
npm install
npm test                 # Node tests, including Node worker tests and array tests
npm run test:browser     # Chromium browser and browser-worker tests
npm run check            # JavaScript syntax checks
npm run check:cpython    # exported-name audit against local CPython
npm run oracle           # print CPython reference values
npm run bench            # benchmark numerical kernels
npm run ci               # complete local CI sequence
```

GitHub Actions runs on every push and pull request. The workflow tests Node.js 20, 22 and 24, and runs Chromium browser tests on Node.js 20 and 24. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Numerical scope and limitations

`pymath` is not a bit-for-bit CPython replacement and the NumPy-inspired layer is not a full NumPy replacement. JavaScript uses binary64 `Number`; Python integers are arbitrary precision. Selected integer helpers accept `BigInt`. Exception classes/messages and some corner-case semantics differ from CPython. `gamma`/`lgamma` and `erf`/`erfc` use approximations; fallback `fma` is not truly fused on runtimes without a native fused operation. The compact scientific modules are baseline implementations, not replacements for NumPy/SciPy/BLAS/LAPACK. FFT currently requires power-of-two input lengths. The CPython audit checks exported names, not numerical equivalence.
