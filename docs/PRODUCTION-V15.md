> **Historical note:** This page describes a past production milestone. For current behavior see [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) and the [documentation index](README.md).

# PyMath v15 — Production runtime milestone

PyMath v15 adds explicit production-runtime building blocks while keeping optional hardware and storage engines opt-in.

## GPU factorization prototype

`webgpuFactorize(matrix, { method, device })` supports `method: 'lu' | 'qr' | 'cholesky'` and returns factors with `backend: 'webgpu'`. LU uses partial pivoting and returns the pivot vector; QR uses modified Gram-Schmidt; Cholesky computes a lower-triangular factor. This is a correctness-first WGSL prototype with a single GPU invocation, not a tuned high-throughput solver. It requires a real WebGPU device and has not been hardware-validated in this environment.

## Multi-device scheduling

`multiDeviceMap(chunks, devices, execute)` assigns independent chunks round-robin across caller-supplied device handles. It does not discover devices or automatically partition a single matrix operation; the supplied callback owns kernel dispatch and result semantics.

## Parquet pushdown

`scanParquetBatches(source, { columns, filters, batchSize })` requires a registered adapter implementing `scanBatches`. Projection and predicates are forwarded to that engine. The API intentionally throws when an adapter lacks scan support rather than pretending that client-side filtering is predicate pushdown. The bundled `parquetjs-lite` adapter does not implement `scanBatches`.

## Distributed shuffle and recovery

`distributedShuffle(rows, keys, { partitions, transport, checkpoint, jobId })` hashes rows and calls `transport.exchange` for each destination partition. For multi-machine use, the transport must route data to the remote partition owner. `runCheckpointedTasks` supports retry, fallback and checkpoint reuse. `createFileCheckpointStore(directory)` is Node-only, JSON-based and atomically replaces checkpoint files; use a durable shared filesystem or custom store for cluster-wide recovery.

## Workload profiling

`profileWorkload(candidates, workload, { warmup, rounds })` measures supplied CPU/GPU/WASM/worker candidate functions and selects the lowest median. Candidates must be pre-validated for the workload and should include transfer/setup costs when those costs occur in production.

## Differential testing and benchmarks

- `npm run test:differential:fuzz` runs 2,500 deterministic NumPy broadcasting comparisons by default (`PYMATH_FUZZ_CASES` overrides the count).
- `npm run bench:production` measures installed NumPy GEMM, pandas groupby and SciPy LU baselines. Polars is reported as unavailable when not installed.
- `npm run test` runs the JavaScript test suite.

These benchmarks are local baselines, not cross-language speedup claims. Install Polars to include its baseline. GPU kernels, multi-GPU scheduling, real Parquet predicate pushdown, multi-host networking and crash-recovery under process termination still require integration testing in their target environments.
