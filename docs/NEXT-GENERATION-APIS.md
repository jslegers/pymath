# Next-generation NumPy/pandas and runtime APIs

## NumPy-inspired additions

- `take(array, indices, axis?)` gathers arbitrary flat positions or one axis; negative indices are normalized.
- `put(array, indices, values)` writes flat positions in-place.
- `maskedArray(data, mask)` creates a `MaskedArray`; true mask entries are excluded from `sum`, `mean`, and `compressed`.
- `linalg.norm`, `linalg.solve`, `linalg.det`, and `linalg.inv` provide vector/matrix operations. `solve` uses pivoted Gaussian elimination.
- `fft`, `ifft`, `rfft`, `irfft`, `fftfreq`, and `fft2` are exported. Radix-2 inputs use the fast iterative implementation; arbitrary lengths use a direct DFT fallback (quadratic complexity).

## pandas-inspired additions

- `DataFrame.groupBy(['region', 'year'])` and its `groupby` alias accept multiple keys.
- `DataFrame.rolling(window, options)` exposes `sum`, `mean`, `min`, `max`, and `std` for numeric columns.
- `mergeAsOf(left, right, {on, direction, tolerance, by})` performs a sorted as-of lookup (`backward`, `forward`, or `nearest`).
- `MultiIndex(tuples, names)` provides hierarchical tuple metadata, `levels`, and prefix `getLoc` lookup.
- `DataFrame.pivot(...)` aliases `pivotTable(...)`.

## Runtime and performance

- `memoryPool.acquire(TypedArray, length)`, `release(view)`, `stats()`, and `clear()` implement a bounded reusable buffer pool.
- `registerWasmKernels({matmul, add, multiply, sum})` registers optional synchronous kernels. `runKernel` falls back to a supplied JS implementation. No precompiled SIMD kernel is bundled; applications must provide a compatible WASM/SIMD module.
- `parallelMap(values, mapper, {workerPool, chunkSize})` delegates to a supplied worker pool or executes deterministic chunked work locally.
- `LazyArray` defers a computation until `evaluate()` and caches the result.

## Compatibility boundaries

PyMath is a JavaScript implementation inspired by NumPy and pandas, not a complete replacement for either Python package. Dtypes, missing-value rules, indexing, groupby semantics, datetime behavior, and the long tail of NumPy/pandas APIs still differ. The APIs above are intentionally scoped and should be expanded against the CPython/NumPy/pandas oracle before claiming full compatibility.

## Benchmarks

- `npm run bench:compare` compares PyMath matrix multiplication/grouping/as-of workloads with an equivalent JavaScript reference and reports median/min timings.
- `npm run bench:python` runs equivalent NumPy/pandas workloads when those Python packages are installed.

Run both on the same machine and record runtime versions, input sizes, warm-up policy, and repeat count. The two benchmark programs are independent processes; compare equivalent workload rows, not their absolute timing from different machines.
