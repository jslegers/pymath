# PyMath v18 — Distributed Reliability & GPU Acceleration

Version 0.8.0. This release adds cluster membership/discovery primitives, retryable partition execution, heap snapshot tooling, memory-growth trend detection, and a device-local WebGPU GEMM tile benchmark.

## Cluster APIs

- `createClusterRegistry({ leaseMs, now })`: in-process lease-based worker registry.
- `createClusterRegistryHandler(registry, { authorize })`: HTTP endpoints `POST /cluster/register`, `GET /cluster/workers`, `POST /cluster/workers/:id/heartbeat`, and `DELETE /cluster/workers/:id`.
- `createHttpServiceDiscovery({ registryUrl, fetchImpl, headers })`: client for the HTTP registry.
- `executeFaultTolerantPartitions(partitions, workers, execute, options)`: retry execution, checkpoint hooks, and worker quarantine after repeated failures.

The registry is a single service process and does not replicate its state. Run it behind TLS/authentication and a durable or replicated store for production high availability. This package supplies the registry handler and client, not a consensus protocol, Kubernetes operator, or multi-region control plane. The HTTP integration tests use loopback only; a separately provisioned multi-host cluster has not been validated in this release.

## GPU GEMM tuning

`webgpuMatmul(..., { device, tileSize })` supports 8x8 and 16x16 tile variants. `tuneWebGPUGemm(a,b,m,k,n,{device,candidates,warmup,repeats})` benchmarks these supported variants on a supplied WebGPU device and reports the fastest measured configuration. It includes dispatch and readback overhead and does not yet persist a per-device tuning cache. Hardware testing requires an actual WebGPU adapter; no GPU performance claim is made from CPU-only CI.

## GPU factorization status

`webgpuFactorize` remains a correctness-oriented prototype with a single-invocation WGSL kernel. Blocked, multi-workgroup GPU LU, QR and Cholesky are **not implemented in v18**. The API must not be treated as a production-scale GPU factorization backend. This is a key follow-up milestone rather than a claimed completion.

## Compatibility and quality gates

- `npm run test:differential:fuzz:large`: 100,000 deterministic NumPy cases (broadcasting, advanced gather and assignment).
- `npm run test:pandas:fuzz:large`: 1,000 deterministic pandas multi-key groupby cases in the release CI gate. A 5,000-case and 20,000-case run did not complete reliably within the available build window, so neither is claimed as passed.
- Existing API tests cover additional dataframe operations, but the randomized pandas oracle is not yet comprehensive across merge, pivot, rolling, missing values and indexing. Full pandas API parity is not claimed.
- `writeHeapSnapshot()` writes a Node/V8 heap snapshot; `analyzeHeapSnapshot(path)` summarizes node counts and self-size by V8 node type.
- `detectMemoryLeak(samples, options)` estimates retained-heap growth using a least-squares slope. It is a signal for investigation, not proof of a leak.
- `npm run ci:v18` runs the main tests, v18 integration tests, syntax checks and the large differential suites.

## Performance regression testing

Use `npm run bench:regression` with a saved baseline and `PYMATH_BENCH_BASELINE` / `PYMATH_MAX_SLOWDOWN` as documented in the benchmark script. Run on stable, like-for-like runners; noisy shared CI timing is not a reliable performance gate. This release wires the regression command into a CI-friendly script but does not configure an external hosted CI service or publish historical results automatically.
