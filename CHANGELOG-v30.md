# Changelog — v30 (benchmarks & compatibility)

## Added
- `benchmarks/suite-pymath.mjs` — NumPy/pandas/Polars/SciPy-style workload suite with memory snapshots
- `benchmarks/suite-python.py` — upstream NumPy/pandas/SciPy/(optional) Polars mirrors
- `benchmarks/compare-report.mjs` — side-by-side ratio report
- `benchmarks/suite-backends.mjs` — CPU size sweep, WebGPU probe, scalability, chunked vs single-thread
- `tests/differential-parity.test.js` — structural API parity + optional Python numerical oracle
- `docs/UPSTREAM-COMPATIBILITY.md` — compatibility matrix and how-to

## Notes
- Polars upstream benchmarks appear only when `polars` is installed in Python
- WebGPU benchmarks are best-effort and often unavailable under headless Node CI
