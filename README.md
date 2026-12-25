# pymath

**pymath** is a cross-platform JavaScript numerical library for Node.js and browsers. It combines a Python-`math`-inspired scalar API with scientific utilities, a NumPy-inspired multidimensional array layer, optional worker pools, and an optional Rust/WebAssembly backend.

> `pymath` is an independent JavaScript implementation. It does not embed Python or depend on the Python NumPy package. Its array API is a useful NumPy-inspired subset, not a drop-in implementation of all NumPy features.

**v31** adds KDE, energy distance, vectorize, crosstab, polars isDuplicated. **Benchmarks & upstream parity** — see [UPSTREAM-COMPATIBILITY.md](docs/UPSTREAM-COMPATIBILITY.md). **v29** adds set ops, nan_to_num, Wasserstein, DF pct_change. **v28** adds pandas value_counts/ewm/nlargest, Polars sample/dropNulls, entropy. **v27** adds polyfit/polyval, cov, cdist, paired t-test. **v26** adds searchsorted/digitize, Welch PSD, Mann–Whitney, pinv. **v25** adds logspace/geomspace/trapz, KS test, Polars cumsum/diff, faster histogram. **v24** adds NumPy `unique` counts / `convolve` / `moving_average`, FFT `periodogram`, SciPy bootstrap & Gaussian smooth, Polars rolling/lag. **v23** expanded SciPy-inspired stats (t-tests, rank correlations, distributions), signal (`convolve`/`correlate`), spatial distances, optimization (`curve_fit`, Nelder–Mead), integration (`simpson`/`quad`), and Polars expression helpers. See [V23-EXPANSION.md](docs/expansions/V23-EXPANSION.md) and `examples/scipy-v23.mjs`.

## Usage examples


For side-by-side Python equivalents and runnable JavaScript examples covering scalar math, NumPy-style arrays, pandas-style tables, statistics, integration, interpolation, linear algebra, complex numbers, FFT, and random numbers, see [Python-to-pymath examples](docs/PYTHON-TO-JAVASCRIPT-EXAMPLES.md).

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

Arrays are dense, row-major typed-array values. `float64` is the default; `float32`, signed/unsigned 8/16/32-bit integers and `bool` are supported. The expanded API includes:

- Construction: `array`, `asarray`, `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`
- Shape operations: `shape`, `ndim`, `size`, `reshape`, `transpose`/`T`, `toArray`, `tolist`, `item`, `copy`, `astype`
- Indexing: `get`/`set`, `slice` with `{ start, stop, step }` selectors, plus `getitem()` for mixed integer-array indexing, broadcasted advanced indices, one-dimensional boolean masks, ellipsis and newaxis; basic slices share storage while advanced indexing copies
- Broadcasting and elementwise operations: `add`, `subtract`, `multiply`, `divide`, `power`, `maximum`, `minimum`, `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `floor`, `ceil`, `round`, `negative`
- Reductions/statistics: `sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `argmin`, `argmax`, `quantile`, `percentile`, `all`, `any`
- Array transforms: `concatenate`, `stack`, `vstack`, `hstack`, `diag`, `trace`, `cumsum`, `diff`, `clip`, `where`, `zerosLike`, `onesLike`
- Finite-value helpers: `isfinite`, `isnan`
- Linear algebra: vector, matrix and broadcasted N-D `dot`/`matmul`, plus explicit-label `einsum` (one or two operands, no ellipsis)
- Random: seeded `default_rng(seed)` with `random`, `uniform`, `normal`, `integers`, `choice` and `permutation`
- Interchange: NumPy `.npy` v1 C-order `encodeNPY` / `decodeNPY`, plus typed JSON array serialization

Example:

```js
import np from 'pymath/numpy';

const a = np.array([[1, 2, 3], [4, 5, 6]]);
const b = np.add(a, [10, 20, 30]); // broadcasting
console.log(b.toArray());
console.log(np.sum(a));             // 21
console.log(np.mean(a, 0).toArray()); // [2.5, 3.5, 4.5]
```

This is not a full NumPy port. Dtype promotion rules, string/object arrays, the complete NumPy indexing grammar (including arbitrary multidimensional boolean masks and all assignment corner cases), `einsum` ellipses and three-or-more operands, Fortran-order `.npy` writing, sparse arrays and many NumPy edge cases remain outside the current subset. The reader accepts C- and Fortran-order NPY v1/v2/v3 headers for supported primitive dtypes. `getitem()` supports a substantial mixed-indexing subset; basic slicing returns shared-buffer views and advanced indexing returns copies. Use `toArray()` / `tolist()` for plain JavaScript nested arrays and `data` for the backing typed storage.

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

DataFrame columns are stored column-wise (one vector per column), rather than as an array of row objects. Supported operations include selection, filtering, sorting, `describe`, `groupBy`, missing-value checks/fill/drop, `pivotTable`, fixed-duration `resample(...).mean()/sum()/min()/max()/count()`, CSV parsing and chunked CSV output, JSON Lines, and multi-key inner/left/right/outer/cross joins. Series adds `.dt` date components and rolling-window reductions. The `toArrowTable()`/`fromArrowTable()` methods exchange a dependency-free columnar table descriptor. This remains a focused subset: MultiIndex and categorical helpers are available, but full pandas index alignment, nullable extension dtypes, calendar-aware month/quarter resampling, complete pivot semantics and full pandas join/groupby behavior are not claimed.

### Interoperability and acceleration

```js
import np from 'pymath/numpy';
import { DataFrame } from 'pymath/pandas';
import { encodeArrayJSON, decodeArrayJSON } from 'pymath/serialization';
import { registerAccelerationBackend, getAccelerationInfo } from 'pymath/performance';

const a = np.array([[1, 2], [3, 4]], { dtype: 'float32' });
const bytes = np.encodeNPY(a);             // NumPy .npy v1 byte buffer
const restored = np.decodeNPY(bytes);
const json = encodeArrayJSON(restored);
const roundTrip = decodeArrayJSON(json);

const frame = new DataFrame([{ day: new Date(), value: 3 }]);
const arrowDescriptor = frame.toArrowTable(); // columnar interchange object
const csv = [...frame.toCSVChunks({ chunkSize: 500 })].join('');

// Optional synchronous BLAS/SIMD adapter. The adapter receives packed row-major
// Float64Array inputs and { m, n, k, alpha, beta }; return m*n values.
registerAccelerationBackend({ blas: ({ a, b, m, n, k }) => myBlasGemm(a, b, m, n, k) });
console.log(getAccelerationInfo());
```

For Apache Arrow IPC bytes, install the optional `apache-arrow` package and use `toArrowIPC()` / `fromArrowIPC()` or the bounded-batch `toArrowIPCChunks()` / `fromArrowIPCChunks()` APIs from `pymath/arrow`. The built-in Arrow descriptor is not itself an Arrow IPC stream. The optional Rust/WASM backend exposes `backend.matmulBatch()`; when built with a SIMD-capable WebAssembly target it selects the `simd128` kernel, otherwise it falls back to the Rust scalar kernel and then JavaScript. A registered BLAS/SIMD adapter is used by synchronous 2-D `matmul`; absent an adapter, the portable JS kernel is used. No native BLAS library is bundled.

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

The JavaScript fallback remains available if the generated module is absent. Rust implements batch hypot, polynomial evaluation and matrix multiplication, including an optional WebAssembly `simd128` kernel. `backend.matmulBatch()` is asynchronous because it may need to load the WASM module. The build was not exercised in every environment; the JavaScript fallback remains available. Benchmark on the actual target device and workload before selecting a backend; WASM is not assumed to be faster.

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

`pymath` is not a bit-for-bit CPython replacement and the NumPy-inspired layer is not a full NumPy replacement. JavaScript uses binary64 `Number`; Python integers are arbitrary precision. Selected integer helpers accept `BigInt`. Exception classes/messages and some corner-case semantics differ from CPython. `gamma`/`lgamma` and `erf`/`erfc` use approximations; fallback `fma` is not truly fused on runtimes without a native fused operation. The compact scientific modules are baseline implementations, not replacements for NumPy/SciPy/BLAS/LAPACK. BLAS acceleration requires an application-supplied adapter; no BLAS dependency is bundled. The pure-JavaScript matrix kernel is the default. FFT currently requires power-of-two input lengths. The CPython audit checks exported names, not numerical equivalence.

## SharedStorage Transfer & Null-Mask Examples

### Transferring `SharedStorage` and Column Views to a Worker

```js
import {
  SharedStorage,
  createSharedColumnView,
  serializeSharedStorageForTransfer,
  hydrateSharedStorageFromTransfer,
  serializeColumnViewForTransfer,
  hydrateColumnViewFromTransfer,
} from "pymath";

const storage = SharedStorage.fromValues([10, 20, 30, 40], "float64");
const { payload, transferList } = serializeSharedStorageForTransfer(storage);
worker.postMessage({ type: "compute", storage: payload }, transferList);

// Inside worker:
const hydrated = hydrateSharedStorageFromTransfer(event.data.storage);

// Column view with null mask:
const view = createSharedColumnView(storage, { offset: 1, length: 3, nullMask: [0, 1, 0] });
const viewTransfer = serializeColumnViewForTransfer(view);
const hydratedView = hydrateColumnViewFromTransfer(viewTransfer.payload);
```

### DataFrame `mean()` and `dropna()` with `nullMasks`

```js
import { DataFrame, dataFrameFromSharedColumns, SharedStorage } from "pymath";

const df = dataFrameFromSharedColumns(
  {
    a: SharedStorage.fromValues([10, 20, 30], "float64"),
    b: SharedStorage.fromValues([1, 2, 3], "float64"),
  },
  { nullMasks: { b: [0, 1, 0] } }
);

console.log(df.mean()); // { a: 20, b: 2 }
console.log(df.dropna().toRecords()); // [{ a: 10, b: 1 }, { a: 30, b: 3 }]
```

## Cross-Browser Testing & CI Troubleshooting

- **Playwright browsers:** Cross-browser specs (`tests/browser/browser.spec.js` and `tests/browser/cross-browser.spec.js`) run against Chromium, Firefox, and (where installed) Microsoft Edge via `npm run test:browser:all`.
- **GitHub Actions YAML:** `.github/workflows/ci.yml` installs Chromium and Firefox with `--with-deps` inside a multiline `run: |` block, and attempts `msedge` without failing the job if Edge is unavailable on `ubuntu-latest`.
- **Local debugging:** Run `npm run test:browser:firefox` to isolate Firefox/Gecko issues, or `PWDEBUG=1 npx playwright test --project=firefox` for step-by-step inspection.
- **COOP/COEP headers:** `scripts/serve-browser-tests.js` serves files on `http://127.0.0.1:4173` with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` so `SharedArrayBuffer` behaves consistently across origins.

## Core Features Documentation

See the linked reference suite starting at [docs/CORE-FEATURES.md](docs/CORE-FEATURES.md).


## API reference documentation

The public Math, NumPy-inspired, and pandas-inspired APIs are documented in
[`docs/MATH-API.md`](docs/MATH-API.md), [`docs/NUMPY-API.md`](docs/NUMPY-API.md),
and [`docs/PANDAS-API.md`](docs/PANDAS-API.md). Source-level JSDoc is included
on the exported Math, NDArray, Series, and DataFrame declarations.

Regenerate the Markdown references at any time:

```sh
npm run docs:api
```

After `npm install` (or `npm run prepare`) configures the repository's
`.githooks` directory, the pre-commit hook regenerates and stages the API
Markdown files automatically. To configure hooks manually, run
`git config core.hooksPath .githooks`.

## Advanced numerical and tabular APIs

See [Next-generation APIs](docs/NEXT-GENERATION-APIS.md) for masked arrays, advanced gather/scatter, linear algebra, arbitrary-length FFT helpers, multi-key groupby, DataFrame rolling windows, as-of joins, MultiIndex metadata, runtime memory pooling, lazy evaluation, optional WASM kernels, and comparable benchmark commands.

## v12 advanced execution paths

- **WASM SIMD:** `npm run build:wasm:simd` builds the optional Rust `simd128` GEMM kernel. Runtime falls back to JavaScript when the generated module is absent.
- **WebGPU:** import `webgpuMatmul` from `pymath/webgpu`. It is asynchronous, uses an f32 WGSL kernel, and rejects when WebGPU/device access is unavailable; pass `{ device }` to reuse a device.
- **Advanced indexing:** `NDArray.advancedIndex(indexArrays)` and `setAdvanced(indexArrays, values)` implement paired coordinate-vector gather/scatter with one-dimensional broadcasting. This is a useful advanced-indexing subset, not full NumPy indexing semantics.
- **Categoricals and hierarchical indexes:** `DataFrame.categorical`, `DataFrame.setIndex`, and `MultiIndex` level/prefix/sort operations provide dictionary encoding and common hierarchical-index workflows.
- **Out-of-core CSV:** `readCSVChunks(asyncIterableOrReadableStream, { chunkSize })` and `writeCSVChunks` stream bounded batches. The CSV chunk reader intentionally does not support quoted fields containing embedded newlines.
- **Distributed work:** `distributedMap(operation, chunks, { workerPool, payloadForChunk })` dispatches serializable operations to the existing browser or Node worker pools. It does not serialize arbitrary JavaScript callbacks.
- **Large GEMM:** contiguous 2-D Float64 matrix multiplication uses a cache-blocked fallback when no registered acceleration backend handles the operation.

### Differential validation

Run `npm run test:differential` with Python, NumPy, and pandas installed. The script compares a small shared fixture against the actual installed libraries. This is a focused oracle, not a claim of complete API parity. `npm test` runs the JavaScript unit suite; WebGPU execution and Rust/WASM compilation require their respective runtime/toolchain and hardware support.

## Production runtime foundations (v13)

See [production runtime notes](docs/PRODUCTION-RUNTIME.md) for mixed advanced indexing, GPU-resident buffers, WebGPU transforms, Arrow IPC batches, distributed groupby, backend selection, and differential-test scope. WebGPU matrix multiplication and a direct GPU DFT are implemented; the GPU DFT is O(n²), not a radix-2 GPU FFT. Reusable GPU buffers avoid repeated GPU readback/re-upload, but ordinary JS typed arrays are not generally zero-copy mapped to device-local memory. `chooseExecutionBackend()` is a capability/size heuristic; use `selectBackend()` for measured tuning. Hardware paths require validation on target devices.

## v17 deep engineering

See [Production v17 engineering notes](docs/PRODUCTION-V17.md) for multi-host HTTP partition workers, adaptive partition planning, memory profiling and differential testing. Run `npm run test:v17`, `npm run test:differential:fuzz` (20,000 NumPy cases by default), and `npm run test:pandas:fuzz` (5,000 pandas cases by default).

## v18 engineering APIs

See [docs-PRODUCTION-V18.md](./docs-PRODUCTION-V18.md) for cluster discovery, retry/checkpoint execution, heap snapshot analysis, memory-growth detection and WebGPU GEMM tuning. The document also lists the GPU factorization, multi-host deployment and pandas compatibility limitations explicitly.


## Release history

Release changelogs are maintained in [`changelogs/`](./changelogs/), with the latest release in [`changelogs/CHANGELOG-v19.md`](./changelogs/CHANGELOG-v19.md).

### NumPy and pandas API additions (v20.4)

- NumPy-style `nanquantile` and `nanmedian` operate on logical array elements, including non-contiguous views; ordinary `quantile` propagates NaN.
- pandas-style `Series.shift`, `Series.diff`, `Series.quantile`, `Series.median`, and `Series.rank` support common time-series and statistical workflows.
- `DataFrame.melt` converts wide tables to long form.
- `GroupBy.agg` supports `median`, `std`, `var`, `nunique`, `first`, and `last` in addition to the existing aggregations.
- GitHub Actions uses the committed lockfile with `npm ci` for reproducible installs.
