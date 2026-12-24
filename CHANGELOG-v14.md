# PyMath v14

## Added
- Tiled WebGPU GEMM kernel and radix-2 GPU FFT (`webgpuFFTOptimized`).
- NumPy-style mixed-index assignment with broadcasted values (`NDArray.setitem` / `setItem`).
- Apache Arrow RecordBatch streaming helpers.
- Optional `parquetjs-lite` adapter factory and a generic Parquet engine adapter contract.
- Partition-aware DataFrame hash joins with worker dispatch, retries, and local fallback.
- Generic task retry/fallback helper (`runWithRecovery`).

## Validation notes
- Node test suite, syntax checks, and existing differential checks against installed NumPy/pandas are run for this release.
- Actual WebGPU shader execution requires WebGPU-capable hardware/runtime and was not exercised in the Node test environment.
- Arrow and Parquet engine integrations are optional; install `apache-arrow` and/or `parquetjs-lite` to activate them.
- The distributed API is partitioned single-process execution with worker support, not a multi-host cluster runtime.
