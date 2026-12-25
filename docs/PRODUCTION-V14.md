> **Historical note:** This page describes a past production milestone. For current behavior see [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) and the [documentation index](README.md).

# PyMath v14 — production engineering milestone

This release advances four areas while keeping optional runtime dependencies explicit.

## GPU numerical kernels

- `webgpuMatmul()` now uses an 8×8 workgroup-tiled WGSL GEMM kernel.
- `webgpuGemm()` is the explicit linear-algebra entry point for GPU matrix multiplication.
- `webgpuFFTOptimized()` implements an O(n log n) radix-2 FFT using a bit-reversal pass and iterative butterfly stages. Input length must be a power of two.
- `webgpuFFT()` remains the general-length direct DFT reference path.
- WebGPU paths require a browser/runtime with WebGPU and were not hardware-validated in the Node-only test environment. GPU memory is device-resident between GPU kernels; transfers from ordinary JS typed arrays are still explicit and are not described as zero-copy.

## Arrow and Parquet

- `toArrowRecordBatches(source, { chunkSize })` yields Apache Arrow `RecordBatch` values when `apache-arrow` is installed.
- `fromArrowRecordBatches(iterable)` converts RecordBatch streams to bounded DataFrame batches.
- `registerParquetAdapter(adapter)` provides an engine boundary for streaming Parquet readers/writers.
- `createParquetJsAdapter()` loads the optional Node package `parquetjs-lite` and returns an adapter; install it with `npm install parquetjs-lite`. The adapter reads a Parquet buffer and writes batches to a Parquet buffer.
- Arrow/Parquet packages are optional and are not bundled into the core package.

## NumPy-style assignment

- `NDArray.setitem(...selectors, value)` and `setItem()` assign into basic and mixed advanced-index selections.
- The final argument is broadcast to the selected shape. `NDArray.indexTuple(...selectors)` creates an explicit tuple selector.
- Advanced selection remains copy-on-read; assignment writes through to the original array.
- This improves NumPy-style behavior but is not a claim of complete NumPy conformance.

## Distributed DataFrames

- `distributedMerge(left, right, options)` hash-shuffles both sides by join keys and joins corresponding partitions.
- Supports `inner`, `left`, `right`, and `outer` semantics through the DataFrame merge implementation; supports differently named left/right keys.
- With a worker pool, partition joins are dispatched to workers. Failed worker tasks retry and then fall back to local execution.
- `runWithRecovery(tasks, execute, options)` exposes a generic retry/fallback primitive.
- The current implementation is a single-process partitioned execution layer, not a cluster scheduler: network shuffle, durable checkpoints, speculative execution, and cross-machine fault tolerance remain future work.

## Validation

Run:

```sh
npm test
npm run check
npm run test:differential
```

The release test suite covers mixed indexing assignment, partitioned joins on local and Node worker paths, retry fallback, the Parquet adapter contract, and explicit optional-dependency / GPU capability errors. Actual WebGPU shader execution and optional third-party Parquet/Arrow integration require their respective runtime dependencies and hardware.
