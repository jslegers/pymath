# pymath

**pymath** is a pure-JavaScript numerical and data library for **Node.js** and **browsers**.  
It offers Python-inspired APIs (math, NumPy, pandas, Polars, SciPy) plus optional acceleration (WebGPU, WASM) and ecosystem-style layers (JAX/CuPy placement, xarray, Zarr, Dask, SymPy-style CAS).

> Independent JS implementation — **not** an embed of CPython or a drop-in for every upstream edge case.  
> Current package version: **1.19.0** · Library milestone: **v44**

---

## Table of contents

1. [Install & quick start](#install--quick-start)
2. [What you get](#what-you-get)
3. [Import map](#import-map)
4. [Examples](#examples)
5. [Acceleration](#acceleration)
6. [Worker runtime](#worker-runtime)
7. [Documentation](#documentation)
7. [Tests & CI](#tests--ci)
8. [Scope & limitations](#scope--limitations)
9. [Changelog](#changelog)

---

## Install & quick start

```sh
npm install pymath
```

```js
import math, { np, DataFrame, scipy } from 'pymath';

console.log(math.hypot(3, 4));           // 5

const x = np.arange(0, 6).reshape(2, 3);
console.log(np.mean(x, 0).toArray());    // column means

const df = new DataFrame({ a: [1, 2], b: [3, 4] });
console.log(df.mean().toObject?.() ?? df);

console.log(scipy.stats.describe([1, 2, 3, 4, 5]));
```

**Requirements:** Node.js 20+ (24+ recommended) or a modern browser with ES modules and `Float64Array`.  
Optional: Rust + `wasm-pack` for the WASM backend; a WebGPU-capable environment for GPU kernels.

---

## What you get

| Area | Highlights |
|------|------------|
| **Scalar math** | Python-`math`-style helpers (`hypot`, `gcd`, `comb`, …) |
| **NumPy-inspired** | `NDArray`, broadcasting, ufuncs, linalg, RNG, `.npy` |
| **pandas-inspired** | `DataFrame` / `Series`, groupby, merge, CSV, rolling/ewm |
| **Polars-inspired** | `LazyFrame`, `Expr`, lazy collect |
| **SciPy-inspired** | stats, integrate, optimize, signal, spatial, interpolate, special |
| **Acceleration** | WebGPU kernels, WASM loader, shared CPU kernels, adaptive backend |
| **Ecosystem-style** | Device arrays (JAX/CuPy-like), xarray, Zarr, Dask, tracing JIT, CAS |
| **Runtime** | Workers, distributed partitions, checkpoints, Raft/cluster helpers |
| **Geometry (v44)** | Planar topology, polygons, offsets, geodesics, 3D meshes, signed distance functions |

---

## Import map

Primary entry and useful subpaths (see `package.json` `exports`):

```js
import math, { np, numpy, pandas, polars, scipy } from 'pymath';

import { DataFrame, Series } from 'pymath/pandas';
import { Expr, LazyFrame } from 'pymath/polars';
import { webgpuMatmul } from 'pymath/webgpu';
import { acceleratedMatmul, probeAccelerators } from 'pymath/accel';
import * as wasm from 'pymath/wasm';
import { popcount, approxExp, pcg32 } from 'pymath/numeric-tricks';
import { jax, cupy, device_put } from 'pymath/jax';
import { DataArray } from 'pymath/xarray';
import { zarr } from 'pymath/zarr';
import { from_array as daskArray } from 'pymath/dask';
import { symbols, verifyFloat, symbolicDiff } from 'pymath/sympy';  // CAS helpers also as symbolic*
import { jit } from 'pymath/jit';
import { getCudaInfo, registerCudaBackend } from 'pymath/cuda';
import { Polygon, haversineDistance } from 'pymath/geometry';
```

Aliases worth knowing:

| Binding | Meaning |
|---------|---------|
| `np` / `numpy` | NumPy-inspired namespace |
| `integrate` | Numeric quadrature (`science/integration`) |
| `symbolicIntegrate` / `symbolicDiff` | CAS (`sympy` module) |
| `Expr` | Polars expression |
| `SymbolicExpr` | CAS expression |
| `jitTrace` | JIT graph tracer (distinct from ndarray `trace`) |

---

## Examples

### Arrays

```js
import np from 'pymath/numpy';

const a = np.array([[1, 2], [3, 4]]);
np.matmul(a, a);
np.linalg.inv?.(a); // when exposed via numpy.linalg surface
```

### Tables

```js
import { DataFrame, readCSV } from 'pymath/pandas';
import { col, lazy } from 'pymath/polars';

const df = new DataFrame({ x: [1, 2, 3], y: [4, 5, 6] });
df.groupby('x').mean();
```

### SciPy-style

```js
import { scipy } from 'pymath';
scipy.stats.ttest_ind([1, 2, 3], [2, 3, 4]);
scipy.integrate.quad(Math.sin, 0, Math.PI);
```

### GPU / WASM (optional)

```js
import { probeAccelerators, acceleratedMatmul } from 'pymath/accel';
console.log(await probeAccelerators());
await acceleratedMatmul(A, B, m, k, n, { backend: 'auto' });
```

### Computational geometry (v44)

```js
import { Polygon, offsetPolygon, haversineDistance, SDF } from 'pymath/geometry';

const region = new Polygon([[0, 0], [4, 0], [4, 3], [0, 3]]);
console.log(region.area);                  // 12
console.log(offsetPolygon(region, 1).area);
console.log(haversineDistance([4.35, 50.85], [4.90, 52.37]));
console.log(SDF.circle([0, 0], 2)([1, 0])); // -1
```

See [v44 computational geometry guide](docs/expansions/V44-EXPANSION.md) for API scope and limitations.

More copy-paste samples: [Python → JavaScript examples](docs/PYTHON-TO-JAVASCRIPT-EXAMPLES.md).

---

## Acceleration

| Backend | Module | Notes |
|---------|--------|--------|
| CPU | always on | Shared `matmulCpu`, blocked GEMM, typed-array pool |
| WASM | `pymath/wasm` | Loads optional `pkg/`; pure-JS fallbacks otherwise |
| WebGPU | `pymath/webgpu` | Matmul, axpy/add/mul, factorization helpers |
| CUDA | `pymath/cuda` | **Registry only** in pure JS — plug an N-API addon |
| XLA/JIT | `pymath/jit` | Tracing JIT + `registerXLABackend()` for natives |

Details: [Acceleration: WebGPU & WASM](docs/ACCEL-WEBGPU-WASM.md) · [XLA / CUDA / Zarr / Dask / CAS](docs/XLA-CUDA-ZARR-DASK-CAS.md)

---

## Worker runtime

Browser and Node.js workers share one operation implementation and message protocol. See [Worker runtime and operation protocol](docs/WORKERS.md) before adding worker operations or transferring large buffers.

## Documentation

**Start here:** [docs/README.md](docs/README.md)

| Topic | Doc |
|-------|-----|
| Docs home | [docs/README.md](docs/README.md) |
| **API reference** | [docs/api/README.md](docs/api/README.md) |
| NumPy API | [docs/api/numpy.md](docs/api/numpy.md) |
| pandas API | [docs/api/pandas.md](docs/api/pandas.md) |
| Polars API | [docs/api/polars.md](docs/api/polars.md) |
| SciPy API | [docs/api/scipy.md](docs/api/scipy.md) |
| Acceleration | [docs/api/accel.md](docs/api/accel.md) |
| Upstream parity | [docs/UPSTREAM-COMPATIBILITY.md](docs/UPSTREAM-COMPATIBILITY.md) |
| Production runtime | [docs/PRODUCTION-RUNTIME.md](docs/PRODUCTION-RUNTIME.md) |
| Testing & CI | [docs/TESTING-CI.md](docs/TESTING-CI.md) |

Historical notes: [`docs/expansions/`](docs/expansions/), [`changelogs/`](changelogs/).

---

## Tests & CI

```sh
npm run test:core          # node --test tests/*.test.js
```

Benchmarks and differential checks against CPython (optional) are described in [PERFORMANCE-CI](docs/PERFORMANCE-CI.md) and [UPSTREAM-COMPATIBILITY](docs/UPSTREAM-COMPATIBILITY.md).

---

## Scope & limitations

- **Not** a full NumPy / pandas / Polars / SciPy / SymPy / CUDA / XLA port.
- Indexing, dtypes, and distributed execution cover practical subsets; see surface docs for gaps.
- GPU and WASM never silently claim success when hardware or modules are missing.
- Symbolic `integrate` / `diff` are exported as `symbolicIntegrate` / `symbolicDiff` so they do not clash with numeric APIs.

---

## Changelog

- Aggregate index: [CHANGELOG.md](CHANGELOG.md)
- Per-version files: [changelogs/](changelogs/)
- Expansion write-ups: [docs/expansions/](docs/expansions/)


### Geometry (v45)

See [the geometry API guide](docs/api/geometry.md) and [v45 expansion notes](docs/expansions/V45-EXPANSION.md) for shape bounds, circles, ellipses, arcs, polylines and polygons with holes.
