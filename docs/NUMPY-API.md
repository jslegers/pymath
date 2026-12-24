# NumPy-Style Arrays (`NDArray`)

Back to [Core Features Reference](CORE-FEATURES.md).

## Dtypes & Construction

- Supported dtypes: `float64` (default), `float32`, `int32`, `uint32`, `int16`, `uint16`, `int8`, `uint8`, and `bool`.
- Factories: `array`, `asarray`, `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`, `zerosLike`, `onesLike`.

## Views, Copies & Indexing

- Basic `slice` with `{ start, stop, step }`, `transpose`/`T`, and compatible `reshape` share backing storage when contiguous.
- Advanced integer/boolean indexing (one indexed axis per operation) and `copy()` return new buffers.

## Operations, Reductions & Linear Algebra

- **Elementwise & broadcasting:** `add`, `subtract`, `multiply`, `divide`, `power`, `maximum`, `minimum`, `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `floor`, `ceil`, `round`, `negative`, `clip`, `where`, `isfinite`, `isnan`.
- **Reductions:** `sum`, `prod`, `mean`, `var_` / `var`, `std`, `min`, `max`, `argmin`, `argmax`, `quantile`, `percentile`, `all`, `any`.
- **Transforms & linalg:** `concatenate`, `stack`, `vstack`, `hstack`, `diag`, `trace`, `cumsum`, `diff`, `dot`, `matmul` (with optional `registerAccelerationBackend` BLAS/SIMD hook), and explicit-label `einsum`.
- **Random & I/O:** `default_rng(seed)` (`random`, `uniform`, `normal`, `integers`, `choice`, `permutation`), `encodeNPY` / `decodeNPY`, and `encodeArrayJSON` / `decodeArrayJSON`.
