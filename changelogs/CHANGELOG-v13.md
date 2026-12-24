# PyMath v13 — production runtime foundations

- Added `NDArray.getitem()` / `getItem()` with mixed integer-array indexing, broadcasted advanced index arrays, basic slices, ellipsis and newaxis support.
- Added a reusable GPU-resident buffer abstraction and a WebGPU direct-DFT transform; existing WebGPU matrix multiplication remains available.
- Added chunked Apache Arrow IPC encode/decode generators (optional `apache-arrow` dependency).
- Added worker-side partial groupby aggregation with coordinator merge and local fallback.
- Added capability/size-based `chooseExecutionBackend()` alongside empirical `selectBackend()`.
- Extended Python NumPy/pandas oracle fixtures and added production-runtime tests.
- Clarified boundaries: no general zero-copy JS-to-device memory, no claim of complete NumPy/pandas conformance, and GPU hardware paths require device validation.
