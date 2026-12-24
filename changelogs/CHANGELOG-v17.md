# PyMath v0.7.0 / v17 — Deep Engineering

## Distributed execution
- Added HTTP(S) partition transport with request IDs, bounded request timeouts, retries, cancellation and response validation.
- Added a Node HTTP worker handler with request-size limits and optional authorization hook.
- Added adaptive partition planning from estimated row size, worker count, throughput, target latency and memory budget.
- Added pull-based least-loaded partition execution with per-worker EWMA telemetry.

## GPU and numerical execution
- Preserved the v16 tiled WebGPU GEMM and explicit GPU FFT/factorization APIs.
- Added a hardware capability/benchmark protocol to guide the next tuned-kernel work; no hardware speedup is claimed without device measurements.
- The current LU/QR/Cholesky WGSL factorization remains a correctness prototype (single invocation), not a parallel production solver. This limitation is documented explicitly.

## Compatibility and reliability
- Increased default deterministic NumPy differential fuzzing from 2,500 to 20,000 cases.
- Added a separate pandas multi-key groupby differential suite (5,000 randomized cases by default; configurable to 20,000).
- Added process/browser memory snapshots, snapshot deltas and repeated workload memory profiling. Reports trends; does not assert leaks based on one run.

## Validation
- Added local HTTP integration tests that cross a real Node HTTP boundary.
- Added adaptive partition coverage, scheduling order and memory telemetry tests.
- Benchmark script records installed NumPy, pandas, SciPy and Polars availability; Polars is reported unavailable when not installed.
