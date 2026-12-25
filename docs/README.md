# pymath documentation

Guide to the library as of **v44**.

---

## Start here

| Doc | Purpose |
|-----|---------|
| [../README.md](../README.md) | Install, quick start, import map |
| [api/README.md](api/README.md) | **API reference** (JSDoc-based) |
| [UPSTREAM-COMPATIBILITY.md](UPSTREAM-COMPATIBILITY.md) | Parity vs NumPy/pandas/SciPy |
| [PYTHON-TO-JAVASCRIPT-EXAMPLES.md](PYTHON-TO-JAVASCRIPT-EXAMPLES.md) | Python → pymath snippets |

---

## API reference

**Canonical location:** [api/README.md](api/README.md)

| Surface | Page |
|---------|------|
| Scalar math | [api/math.md](api/math.md) |
| NumPy-inspired | [api/numpy.md](api/numpy.md) |
| pandas-inspired | [api/pandas.md](api/pandas.md) |
| Polars-inspired | [api/polars.md](api/polars.md) |
| SciPy-inspired | [api/scipy.md](api/scipy.md) |
| Acceleration (CPU/WASM/WebGPU) | [api/accel.md](api/accel.md) |
| Numeric tricks | [api/numeric-tricks.md](api/numeric-tricks.md) |
| Ecosystem (JAX/xarray/Zarr/Dask/CAS/JIT/CUDA) | [api/ecosystem.md](api/ecosystem.md) |
| Computational geometry | [expansions/V44-EXPANSION.md](expansions/V44-EXPANSION.md) |
| Runtime / storage / distributed | [api/runtime.md](api/runtime.md) |

Pages are generated from module JSDoc and export lists. Guides below cover behavior, limits, and ops.

---

## Guides (behavior & ops)

| Doc | Contents |
|-----|----------|
| [CORE-FEATURES.md](CORE-FEATURES.md) | Feature checklist |
| [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) | Partitions, checkpoints, production execution |
| [STORAGE-AND-RUNTIME.md](STORAGE-AND-RUNTIME.md) | Shared storage and runtime layout |
| [SHARED-STORAGE-AND-WORKERS.md](SHARED-STORAGE-AND-WORKERS.md) | Worker transfer patterns |
| [TESTING-CI.md](TESTING-CI.md) | Tests and CI |
| [PERFORMANCE-CI.md](PERFORMANCE-CI.md) | Benchmarks |
| [NEXT-GENERATION-APIS.md](NEXT-GENERATION-APIS.md) | Forward-looking notes |

Legacy flat API filenames (`NUMPY-API.md`, …) redirect into [api/](api/).

---

## Historical

- [expansions/](expansions/) — version expansion notes (`V22`–`V44`)
- [../changelogs/](../changelogs/) — per-version changelogs
- `PRODUCTION-V14.md` … `PRODUCTION-V20.md` — historical milestones (prefer [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md))

---

## Naming collisions

| Binding | Meaning |
|---------|---------|
| `diff` | ndarray numeric |
| `symbolicDiff` | CAS |
| `integrate` | numeric quadrature |
| `symbolicIntegrate` | CAS |
| `trace` | ndarray |
| `jitTrace` | JIT |
| `Expr` | Polars |
| `SymbolicExpr` | CAS |


## Geometry releases

- [v45 shape-oriented geometry expansion](expansions/V45-EXPANSION.md)
- [Geometry API reference](api/geometry.md)
