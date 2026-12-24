# v0.5.0 — PyMath v15

- Added correctness-first WebGPU LU (partial pivoting), QR (modified Gram-Schmidt) and Cholesky factorization prototype.
- Added caller-driven multi-device chunk scheduling.
- Added Parquet scan contract for column projection and predicate pushdown; adapters must implement `scanBatches`.
- Added transport-backed distributed hash shuffle.
- Added retryable checkpointed tasks, in-memory checkpoint store and Node file checkpoint store.
- Added runtime backend profiling based on warmups and median timings.
- Added 2,500-case deterministic NumPy broadcasting differential fuzz test.
- Added optional local baselines for NumPy, pandas, SciPy and Polars.

Hardware- and cluster-dependent features remain explicitly experimental pending target-environment integration tests.
