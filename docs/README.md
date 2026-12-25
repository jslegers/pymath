# pymath documentation

Guide to the library as of **v1.19**. Start from the sections below; prefer **API surface** docs over old per-version production notes.

---

## Start here

| Doc | Purpose |
|-----|---------|
| [../README.md](../README.md) | Install, quick start, import map |
| [UPSTREAM-COMPATIBILITY.md](UPSTREAM-COMPATIBILITY.md) | What matches NumPy/pandas/SciPy and what does not |
| [PYTHON-TO-JAVASCRIPT-EXAMPLES.md](PYTHON-TO-JAVASCRIPT-EXAMPLES.md) | Side-by-side Python → pymath snippets |

---

## API surfaces

| Library | Doc |
|---------|-----|
| Scalar / Python-math | [MATH-API.md](MATH-API.md) |
| NumPy-inspired arrays | [NUMPY-API.md](NUMPY-API.md) |
| pandas-inspired frames | [PANDAS-API.md](PANDAS-API.md) |
| Polars-inspired lazy API | [POLARS-API.md](POLARS-API.md) |
| SciPy-inspired | [SCIPY-API.md](SCIPY-API.md) |
| Combined Polars + SciPy notes | [POLARs-SCIPY-API.md](POLARs-SCIPY-API.md) |
| Core feature checklist | [CORE-FEATURES.md](CORE-FEATURES.md) |

---

## Acceleration & systems

| Doc | Contents |
|-----|----------|
| [ACCEL-WEBGPU-WASM.md](ACCEL-WEBGPU-WASM.md) | Unified accel facade, WebGPU, WASM fallbacks |
| [NUMERIC-TRICKS.md](NUMERIC-TRICKS.md) | Bit ops, approx math, PRNGs, hashing, SoA, ring buffer |
| [XLA-CUDA-ZARR-DASK-CAS.md](XLA-CUDA-ZARR-DASK-CAS.md) | Tracing JIT, CUDA registry, Zarr codecs, distributed Dask, CAS limits |
| [ECOSYSTEM-JAX-XARRAY-DASK-SYMPY.md](ECOSYSTEM-JAX-XARRAY-DASK-SYMPY.md) | Device arrays, labeled arrays, Zarr, Dask, SymPy-style verify |
| [STORAGE-AND-RUNTIME.md](STORAGE-AND-RUNTIME.md) | Shared storage, workers, runtime layout |
| [SHARED-STORAGE-AND-WORKERS.md](SHARED-STORAGE-AND-WORKERS.md) | Transfer / worker patterns |
| [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) | Production execution, partitions, checkpoints |

---

## Engineering & CI

| Doc | Contents |
|-----|----------|
| [TESTING-CI.md](TESTING-CI.md) | Test layout and CI expectations |
| [PERFORMANCE-CI.md](PERFORMANCE-CI.md) | Benchmarks and performance gates |
| [NEXT-GENERATION-APIS.md](NEXT-GENERATION-APIS.md) | Forward-looking API notes |

---

## Package subpaths (quick reference)

```
pymath              main entry (math, np, pandas, polars, scipy, …)
pymath/numpy        NDArray namespace
pymath/pandas       DataFrame / Series
pymath/polars       LazyFrame / Expr
pymath/scipy        stats, linalg, signal, …
pymath/webgpu       GPU kernels
pymath/accel        acceleratedMatmul, probeAccelerators
pymath/wasm         WASM loader + batch kernels
pymath/numeric-tricks
pymath/jax · cupy   device arrays
pymath/xarray · zarr · dask · sympy
pymath/jit · cuda · zarr-codecs · dask-distributed
```

---

## Historical notes

Version-by-version expansion write-ups (feature deltas, not the primary API reference):

- [expansions/](expansions/) — `V22` … `V43` notes  
- [../changelogs/](../changelogs/) — `CHANGELOG-v*.md`  
- Older production snapshots: `PRODUCTION-V14.md` … `PRODUCTION-V20.md` (kept for history; prefer [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) for current behavior)

---

## Naming collisions (intentional)

| Name | Module |
|------|--------|
| `diff` | ndarray (numeric) |
| `symbolicDiff` | sympy CAS |
| `integrate` | numeric quadrature |
| `symbolicIntegrate` | sympy CAS |
| `trace` | ndarray |
| `jitTrace` | JIT tracer |
| `Expr` | Polars |
| `SymbolicExpr` | sympy |
