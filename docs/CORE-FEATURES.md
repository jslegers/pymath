# pymath Core Features Reference

This index documents the core numerical, tabular, storage, and runtime modules of **pymath**, organized for GitHub navigation and compared against Python's `math`, NumPy (`numpy`), and pandas (`pandas`) ecosystems.

## Documentation Index

- [Scalar Math & Scientific API](MATH-API.md) — Python `math`-compatible functions, `BigInt` combinatorics, `Matrix`, `Complex`, quadrature, interpolation, statistics, and FFT.
- [NumPy-Style Arrays (`NDArray`)](NUMPY-API.md) — Dense typed arrays, broadcasting, reductions, views vs. copies, `einsum`, RNG, and `.npy` serialization.
- [pandas-Style Tabular Data (`DataFrame` & `Series`)](PANDAS-API.md) — Columnar tables, missing values, `.dt` accessors, resampling, rolling windows, pivots, joins, CSV/JSON, and Arrow interchange.
- [Storage, Zero-Copy Adoption & Runtime Backends](STORAGE-AND-RUNTIME.md) — `SharedStorage`, column views, null masks, transfer helpers, browser/Node worker pools, `selectBackend()`, and optional Rust/WASM.

## Scope & Parity Notes

- **Independent JavaScript subset:** `pymath` targets IEEE-754 binary64 `Number` semantics and provides focused subsets of Python's `math`, NumPy, and pandas APIs rather than bit-for-bit CPython or full SciPy/pandas parity.
- **Entry points:** Universal/browser exports live in `src/index.js`; Node.js overrides `WorkerPool` via `src/node/index.js`.

## File I/O Utilities

- Browser/universal: `pymath/io` (`src/io/files.js`) — `readText`, `readBytes`, `downloadBlob`, `loadJSON`/`dumpJSON`, `loadNPY`/`saveNPY`, `loadCSV`/`saveCSV`, `loadArrayJSON`/`saveArrayJSON`, `loadDataFrameJSON`/`saveDataFrameJSON`.
- Node.js filesystem: `pymath/node/io` (`src/node/io.js`) — `readTextFile`/`writeTextFile`, `readBytesFile`/`writeBytesFile`, `loadJSONFile`/`saveJSONFile`, `loadNPYFile`/`saveNPYFile`, `loadCSVFile`/`saveCSVFile`, `loadArrayJSONFile`/`saveArrayJSONFile`, `loadDataFrameJSONFile`/`saveDataFrameJSONFile`.
