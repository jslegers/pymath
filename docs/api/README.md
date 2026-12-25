# API reference

Harmonized API documentation generated from **module JSDoc** and **export lists**.
Guides and tutorials remain in the parent [docs/](../README.md) folder.

## Surfaces

| Surface | Page | Primary sources |
|---------|------|-----------------|
| Scalar math | [math.md](math.md) | `src/core/*` |
| NumPy-inspired | [numpy.md](numpy.md) | `src/science/ndarray.js` |
| pandas-inspired | [pandas.md](pandas.md) | `src/science/dataframe.js` |
| Polars-inspired | [polars.md](polars.md) | `src/science/polars.js` |
| SciPy-inspired | [scipy.md](scipy.md) | `src/science/scipy.js` + fft/integration |
| Acceleration | [accel.md](accel.md) | `accel/`, `webgpu.js`, `wasm/` |
| Numeric tricks | [numeric-tricks.md](numeric-tricks.md) | `numeric_tricks.js` |
| Ecosystem layers | [ecosystem.md](ecosystem.md) | jax/xarray/zarr/dask/sympy/jit/cuda |
| Runtime / storage | [runtime.md](runtime.md) | storage, arrow, distributed, production |
| Computational geometry | [geometry.md](geometry.md) | `src/geometry/*` (v44) |

## Conventions

- Each page lists **exports** and any symbols that carry a JSDoc block directly above `export`.
- Upstream parity and intentional gaps: [UPSTREAM-COMPATIBILITY.md](../UPSTREAM-COMPATIBILITY.md).
- Name collisions (`integrate` vs `symbolicIntegrate`, etc.): see the main [README](../../README.md#import-map).

## Legacy paths

Older flat files (`docs/NUMPY-API.md`, …) redirect here.
