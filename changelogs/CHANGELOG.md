# Changelog

Notable changes to pymath are documented here.

## Unreleased

- Added Playwright-based Chromium tests for the browser entry point and module-worker pool.
- Added GitHub Actions CI for Node.js 20, 22, and 24, plus Chromium browser tests.
- Added contributor, security, and project setup documentation.
- Added `npm run ci` for the complete local validation sequence.
- Fixed Node worker startup under test runners and CI by preventing invalid parent-process CLI flags from being inherited by worker threads.
- Made the browser matrix determinant assertion tolerant of normal IEEE-754 rounding error.

## Unreleased

- Retained Node.js 20+ support; Node.js 24+ is the recommended and primary optimization target.
- Improved Node worker scheduling with least-pending-task dispatch.
- Added optional transferable-object support to `NodeWorkerPool.run()` to reduce structured-clone overhead for large buffers.
- Added optional worker resource limits and protected worker protocol fields from payload overrides.
- Updated CI to exercise Node.js 20, 22, and 24, and to run browser tests on Node.js 20 and 24.
- Renamed the public package and project documentation from `pymath-hybrid` to `pymath`.
- Added a NumPy-inspired `NDArray` API with Float64Array storage, broadcasting, common elementwise operations, reductions, shape operations, and 2-D matrix multiplication.
- Added `pymath/numpy` subpath exports and root-level `np` / `numpy` namespaces.


## Unreleased

- Expanded the NumPy-inspired array API with variance, product, cumulative sums, differences, clipping, conditional selection, stacking/concatenation, diagonal/trace, quantiles, finite checks, and boolean reductions.
- Added a lightweight pandas-inspired `Series` and `DataFrame` module with selection, filtering, sorting, descriptive summaries, group-by aggregations, CSV import/export, concatenation, and equi-joins.
- Added `pymath/pandas` and `pymath/dataframe` package subpath exports and expanded automated tests.

### Expanded scientific and tabular APIs

- Added typed `NDArray` storage (`float64`, `float32`, integer widths and boolean), shared-buffer basic slices/transpose/compatible reshape, one-axis advanced indexing, N-D broadcasted `matmul`, explicit-label `einsum`, seeded random generators and NumPy `.npy` v1 serialization.
- Reworked DataFrame storage to column vectors and added missing-value operations, date accessors, fixed-duration resampling, rolling windows, pivot tables, multi-key joins and streaming CSV/JSON/Arrow-columnar interchange helpers.
- Added optional BLAS/SIMD adapter hooks, a Rust/WASM matrix kernel with a `simd128` implementation, JSON serialization helpers and an optional Apache Arrow IPC bridge.

## Unreleased (Docs & CI)

- Restored and fixed YAML syntax in `.github/workflows/ci.yml` for Chromium and Firefox Playwright installation.
- Expanded `README.md`, `CONTRIBUTING.md`, and `changelogs/CHANGELOG.md` with cross-browser CI notes and commenting guidelines.
- Added inline comments and docstrings across core source, worker, script, and Rust files.
## Unreleased (Browser Performance)

- Added optional `transferList` support to browser `WorkerPool.run()` for zero-copy `ArrayBuffer` transfers.
- Updated `src/workers/compute-worker.js` to optionally transfer returned `ArrayBufferView` buffers back to the main thread.
- Added `Float64Array` fast-path reuse (`toF64`) in `src/wasm/backend.js` to avoid redundant copies.
## Unreleased (Browser Zero-Copy & Adaptive Selection)

- Fixed per-column `nullMasks` lookup in `dataFrameFromSharedColumns()` (`src/science/table_ops.js`) so unmasked columns with `offset === 0` keep zero-copy paths active.
- Forwarded `transferResult` from `WorkerPool.run()` (`src/runtime/worker-pool.js`) to the browser compute worker.
- Preallocated timing arrays and tightened median selection in `selectBackend()` (`src/runtime/adaptive.js`).
## Unreleased (Linked Core Feature Docs)

- Added GitHub-linked Markdown reference docs under `docs/` (`CORE-FEATURES.md`, `MATH-API.md`, `NUMPY-API.md`, `PANDAS-API.md`, `STORAGE-AND-RUNTIME.md`) and linked them from `README.md`.

## Unreleased (File I/O Utilities)

- Added Python-style file I/O utilities for browser/universal (`src/io/files.js`, exported as `pymath/io` and `files`) and Node.js (`src/node/io.js`, exported as `pymath/node/io` and `nodeIO`).
- Added round-trip tests in `tests/io.test.js`.

## Unreleased (NumPy & pandas Completeness)

- Added NumPy helpers (`sort`, `argsort`, `unique`, `squeeze`, `expandDims`, `flatten`, `ravel`, `repeat`, `tile`, `flip`, `roll`, `nonzero`, `countNonzero`, `cumprod`, `median`, `isclose`, `allclose`, `arrayEqual`, `outer`, `inner`, `cross`) in `src/science/ndarray.js` and re-exported from `src/index.js`.
- Added pandas DataFrame methods (`rename`, `dropDuplicates`, `sample`, `assign`, `resetIndex`, `nunique`, `valueCounts`, `cumsum`, `corr`) in `src/science/dataframe.js`.
- Added `tests/completeness.test.js`.

## Unreleased

- Optimized contiguous NDArray traversal and elementwise broadcasting to avoid repeated stride-array allocation in hot loops.
- Added flattened NaN-aware NumPy reductions: `nansum`, `nanmean`, `nanmin`, `nanmax`, and `nanstd`.
- Added `Series.pctChange()` and `DataFrame.duplicated()` with first/last retention semantics.
- Added regression tests and regenerated the NumPy/pandas API references.

## Next-generation numerical and tabular APIs

- Added gather/scatter indexing helpers, masked arrays, and matrix linear algebra utilities.
- Expanded FFT coverage with arbitrary-length transforms, real transforms, frequency bins, and 2-D transforms.
- Added multi-key groupby, DataFrame rolling reductions, hierarchical MultiIndex metadata, and binary-search as-of joins.
- Added a reusable typed-array memory pool, optional WASM-kernel registration, worker-pool-aware parallel mapping, and deferred LazyArray evaluation.
- Added equivalent JavaScript and Python NumPy/pandas benchmark harnesses and focused regression tests.

## v0.7.0 / PyMath v17

Focused engineering release: multi-host HTTP partition workers, adaptive partition planning and pull scheduling, memory telemetry, 20,000-case NumPy differential fuzzing, pandas multi-key groupby differential fuzzing, and configurable benchmark regression gates. GPU factorization limitations and hardware-validation requirements are documented in `docs/PRODUCTION-V17.md`.

## v0.9.0 / PyMath v19

- Added quorum-backed cluster membership adapter with replica read/write quorum checks and revision-based merge.
- Added blocked CPU LU, Householder QR and Cholesky reference kernels for GPU correctness validation.
- Moved release changelogs into `changelogs/` and updated documentation references.
- Documented remaining consensus and multi-workgroup GPU requirements explicitly.

## v20
- Added a Raft consensus core with caller-provided durable storage and peer transport adapters.
- Added three-peer election and majority-commit protocol tests.
- Documented outstanding multi-host operational work and the physical-GPU validation blocker; GPU factorization is not represented as production-ready.

## v20.4 — NumPy/pandas expansion and reproducible installs

See [CHANGELOG-v20.4.md](CHANGELOG-v20.4.md) for the full feature and validation notes.


# PyMath v21 — Polars-style queries, SciPy-style science, and performance architecture

## Added: Polars-inspired data processing
- Added `LazyFrame` with deferred `filter`, `select`, `withColumns`, `withColumn`,
  `drop`, `sort`, `limit`, `groupBy`, `collect`, `collectAsync`, and `explain`.
- Added immutable expression builders: `col`, `lit`, `when`, arithmetic,
  comparisons, boolean operators, casts, aliases, and common math transforms.
- Added group aggregation through the lazy query API.
- Added `pymath/polars` package subpath.

## Added: SciPy-inspired scientific computing
- Added `scipy.stats`: descriptive statistics, z-scores, Pearson/Spearman
  correlation, one-sample t statistic, and normal PDF/CDF/quantile.
- Added `scipy.linalg`: norm, solve, determinant, inverse, least-squares, and
  1x1/2x2 eigenvalue support.
- Added `scipy.integrate`: trapezoidal, Simpson, and adaptive Simpson quadrature.
- Added `scipy.optimize`: finite-difference gradient minimization, bracketed
  root finding, and scalar Newton root finding.
- Added `scipy.interpolate.interp1d` and `scipy.special` erf/erfc/gamma.
- Added `pymath/scipy` package subpath and root namespace exports.

## Architecture and performance
- Centralized lazy expression evaluation and immutable query-plan construction.
- Kept the existing typed-array, shared-storage, worker, WebAssembly, and
  adaptive execution backends available without adding runtime dependencies.
- Added syntax checks and focused v21 regression tests.

## Documentation
- Added `docs/POLARs-SCIPY-API.md` with API reference, runnable examples,
  performance guidance, and explicit compatibility limitations.

## Compatibility notes
- PyMath v21 APIs are focused JavaScript-inspired interfaces, not complete
  Python Polars or SciPy ports.
- Statistical test p-values are placeholders (`NaN`); 1x1/2x2 eigenvalues are
  supported; least-squares uses normal equations and is best suited to small,
  well-conditioned inputs.
