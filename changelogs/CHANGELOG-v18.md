# v18.0.0 — Distributed Reliability & GPU Acceleration

- Added lease-based cluster worker registry, HTTP registry handler and service-discovery client.
- Added retryable partition execution with checkpoint hooks and repeated-failure worker quarantine.
- Added V8 heap snapshot writing/analysis and retained-heap growth trend detection.
- Added WebGPU GEMM tile-size selection benchmarks for supported 8x8 and 16x16 kernels.
- Raised default NumPy differential fuzzing to 100,000 cases and pandas multi-key groupby fuzzing to 1,000 cases in the release CI gate (larger runs were not validated within the build window).
- Added v18 integration tests and a consolidated CI script.

Limitations: cluster registry state is in-memory and non-replicated; no independent multi-host deployment has been validated. Blocked parallel GPU LU/QR/Cholesky are not implemented. GEMM autotuning benchmarks only the currently supported tile variants and has no persistent cache. pandas randomized differential coverage remains concentrated on multi-key groupby. Performance CI requires a stable runner and configured baseline.
