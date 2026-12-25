> **Historical note:** This page describes a past production milestone. For current behavior see [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) and the [documentation index](README.md).

# PyMath v17 — Production engineering notes

## Multi-machine execution

`createHttpPartitionTransport({ workers, fetchImpl, headers, timeoutMs, retries })` creates a transport that posts JSON tasks to remote worker endpoints. Each request carries an idempotency/task ID in both the body and `x-pymath-task-id` header. Retries rotate across configured endpoints. Use TLS and an `authorize` callback on the server; do not expose an unauthenticated worker endpoint to an untrusted network.

`createPartitionWorkerHandler(execute, { maxBodyBytes, authorize })` returns a Node HTTP handler for `/execute`. It is framework-neutral and can be mounted in an existing `http.createServer`. The task callback is application code; PyMath does not serialize closures or ship arbitrary executable code to remote hosts.

## Adaptive partition sizing

`planAdaptivePartitions` estimates partition count from target task duration, measured/estimated row throughput, row footprint, worker count and a memory budget. `executeAdaptivePartitions` uses pull scheduling: each worker requests another partition only after completing its current one. EWMA timing is emitted through `onEvent`. Feed it calibrated estimates from representative workloads; estimates are not universal hardware truths.

## GPU status

The existing tiled WebGPU GEMM remains a 16×16 workgroup kernel. It is not yet a family of architecture-tuned kernels, and no benchmark-based automatic tile selection is claimed in this release. The v16 LU/QR/Cholesky WGSL implementation still executes its factorization loop in one invocation. It is useful for small correctness checks, not large matrix workloads. Parallel blocked factorizations (panel factorization plus trailing matrix updates) remain a required milestone.

## Differential compatibility

- `npm run test:differential:fuzz` runs 20,000 deterministic NumPy cases by default; set `PYMATH_FUZZ_CASES` to change the count.
- `npm run test:pandas:fuzz` runs 5,000 randomized multi-key groupby comparisons against installed pandas; set `PYMATH_PANDAS_FUZZ_CASES` to change the count.
- These suites cover selected operations, not the complete NumPy or pandas public APIs.

## Memory profiling

`captureMemorySnapshot`, `compareMemorySnapshots` and `profileMemory` expose heap/RSS/external/ArrayBuffer telemetry where available. Run Node with `--expose-gc` to optionally collect between samples. A positive retained-memory trend is a signal for investigation, not proof of a leak. For robust leak work, repeat workloads, compare post-GC baselines, and inspect heap snapshots.

## Benchmarks

`npm run bench:production` records local versions and medians for available NumPy, pandas, SciPy and Polars installations. Install Polars separately to include it. Results are environment-specific and should be compared only on the same host, versions, thread settings and data sizes. PyMath's JavaScript kernels are not directly timed by this Python-only reference harness; use the Node benchmark suite for PyMath and record both environments separately.

## Performance regression gates

`npm run bench:compare` runs the PyMath JavaScript workloads. Save its JSON output as a baseline, then set `PYMATH_BENCH_BASELINE=/path/to/baseline.json` and optionally `PYMATH_MAX_SLOWDOWN=1.15` before rerunning to fail on regressions above the chosen ratio. Keep Node version, CPU power mode, workload sizes and repeat count fixed. `npm run bench:production` separately records NumPy/pandas/SciPy/Polars reference timings; it does not pretend those Python timings are directly comparable to the JavaScript runtime. Polars was not installed in the validation environment.
