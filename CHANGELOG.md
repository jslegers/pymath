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
