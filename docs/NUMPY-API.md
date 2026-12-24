# NumPy API reference

This is the public API exported by `pymath/numpy` and the package's `np` namespace. The implementation is NumPy-inspired; it does not claim complete NumPy compatibility.

| API | Kind | Description |
|---|---|---|
| `NDArray` | Function / class | N-dimensional typed-array container with shape-aware operations and shared-buffer views. |
| `Random` | Function / class | Seedable pseudo-random number generator. |
| `abs` | Function / class | NumPy operation abs. See the implementation for supported arguments and edge-case behavior. |
| `add` | Function / class | NumPy operation add. See the implementation for supported arguments and edge-case behavior. |
| `all` | Function / class | NumPy operation all. See the implementation for supported arguments and edge-case behavior. |
| `allclose` | Function / class | NumPy operation allclose. See the implementation for supported arguments and edge-case behavior. |
| `any` | Function / class | NumPy operation any. See the implementation for supported arguments and edge-case behavior. |
| `arange` | Function / class | Create evenly spaced values over a half-open interval. |
| `argmax` | Function / class | NumPy operation argmax. See the implementation for supported arguments and edge-case behavior. |
| `argmin` | Function / class | NumPy operation argmin. See the implementation for supported arguments and edge-case behavior. |
| `argsort` | Function / class | NumPy operation argsort. See the implementation for supported arguments and edge-case behavior. |
| `array` | Function / class | Construct an NDArray from nested array-like input. |
| `arrayEqual` | Function / class | NumPy operation arrayEqual. See the implementation for supported arguments and edge-case behavior. |
| `asarray` | Function / class | Convert input to an NDArray, avoiding a copy when possible. |
| `ceil` | Function / class | NumPy operation ceil. See the implementation for supported arguments and edge-case behavior. |
| `clip` | Function / class | NumPy operation clip. See the implementation for supported arguments and edge-case behavior. |
| `concatenate` | Function / class | NumPy operation concatenate. See the implementation for supported arguments and edge-case behavior. |
| `cos` | Function / class | NumPy operation cos. See the implementation for supported arguments and edge-case behavior. |
| `countNonzero` | Function / class | NumPy operation countNonzero. See the implementation for supported arguments and edge-case behavior. |
| `cross` | Function / class | NumPy operation cross. See the implementation for supported arguments and edge-case behavior. |
| `cumprod` | Function / class | NumPy operation cumprod. See the implementation for supported arguments and edge-case behavior. |
| `cumsum` | Function / class | NumPy operation cumsum. See the implementation for supported arguments and edge-case behavior. |
| `decodeNPY` | Function / class | Decode a NumPy .npy byte sequence into an NDArray. |
| `default_rng` | Function / class | Create a seeded random-number generator. |
| `diag` | Function / class | NumPy operation diag. See the implementation for supported arguments and edge-case behavior. |
| `diff` | Function / class | NumPy operation diff. See the implementation for supported arguments and edge-case behavior. |
| `divide` | Function / class | NumPy operation divide. See the implementation for supported arguments and edge-case behavior. |
| `dot` | Function / class | NumPy operation dot. See the implementation for supported arguments and edge-case behavior. |
| `einsum` | Function / class | NumPy operation einsum. See the implementation for supported arguments and edge-case behavior. |
| `encodeNPY` | Function / class | Encode an NDArray as a NumPy .npy byte sequence. |
| `exp` | Function / class | NumPy operation exp. See the implementation for supported arguments and edge-case behavior. |
| `expandDims` | Function / class | NumPy operation expandDims. See the implementation for supported arguments and edge-case behavior. |
| `eye` | Function / class | Create a two-dimensional identity matrix. |
| `flatten` | Function / class | NumPy operation flatten. See the implementation for supported arguments and edge-case behavior. |
| `flip` | Function / class | NumPy operation flip. See the implementation for supported arguments and edge-case behavior. |
| `floor` | Function / class | NumPy operation floor. See the implementation for supported arguments and edge-case behavior. |
| `full` | Function / class | Create an array filled with a scalar value. |
| `hstack` | Function / class | NumPy operation hstack. See the implementation for supported arguments and edge-case behavior. |
| `inner` | Function / class | NumPy operation inner. See the implementation for supported arguments and edge-case behavior. |
| `isclose` | Function / class | NumPy operation isclose. See the implementation for supported arguments and edge-case behavior. |
| `isfinite` | Function / class | NumPy operation isfinite. See the implementation for supported arguments and edge-case behavior. |
| `isnan` | Function / class | NumPy operation isnan. See the implementation for supported arguments and edge-case behavior. |
| `linspace` | Function / class | Create evenly spaced values over a closed interval. |
| `log` | Function / class | NumPy operation log. See the implementation for supported arguments and edge-case behavior. |
| `matmul` | Function / class | NumPy operation matmul. See the implementation for supported arguments and edge-case behavior. |
| `max` | Function / class | NumPy operation max. See the implementation for supported arguments and edge-case behavior. |
| `maximum` | Function / class | NumPy operation maximum. See the implementation for supported arguments and edge-case behavior. |
| `mean` | Function / class | NumPy operation mean. See the implementation for supported arguments and edge-case behavior. |
| `median` | Function / class | NumPy operation median. See the implementation for supported arguments and edge-case behavior. |
| `min` | Function / class | NumPy operation min. See the implementation for supported arguments and edge-case behavior. |
| `minimum` | Function / class | NumPy operation minimum. See the implementation for supported arguments and edge-case behavior. |
| `multiply` | Function / class | NumPy operation multiply. See the implementation for supported arguments and edge-case behavior. |
| `negative` | Function / class | NumPy operation negative. See the implementation for supported arguments and edge-case behavior. |
| `nonzero` | Function / class | NumPy operation nonzero. See the implementation for supported arguments and edge-case behavior. |
| `numpy` | Namespace / object | NumPy operation numpy. See the implementation for supported arguments and edge-case behavior. |
| `ones` | Function / class | Create an array filled with ones. |
| `onesLike` | Function / class | NumPy operation onesLike. See the implementation for supported arguments and edge-case behavior. |
| `outer` | Function / class | NumPy operation outer. See the implementation for supported arguments and edge-case behavior. |
| `percentile` | Function / class | NumPy operation percentile. See the implementation for supported arguments and edge-case behavior. |
| `power` | Function / class | NumPy operation power. See the implementation for supported arguments and edge-case behavior. |
| `prod` | Function / class | NumPy operation prod. See the implementation for supported arguments and edge-case behavior. |
| `quantile` | Function / class | NumPy operation quantile. See the implementation for supported arguments and edge-case behavior. |
| `random` | Namespace / object | Default random-number generator instance. |
| `ravel` | Function / class | NumPy operation ravel. See the implementation for supported arguments and edge-case behavior. |
| `repeat` | Function / class | NumPy operation repeat. See the implementation for supported arguments and edge-case behavior. |
| `roll` | Function / class | NumPy operation roll. See the implementation for supported arguments and edge-case behavior. |
| `round` | Function / class | NumPy operation round. See the implementation for supported arguments and edge-case behavior. |
| `sin` | Function / class | NumPy operation sin. See the implementation for supported arguments and edge-case behavior. |
| `sort` | Function / class | NumPy operation sort. See the implementation for supported arguments and edge-case behavior. |
| `sqrt` | Function / class | NumPy operation sqrt. See the implementation for supported arguments and edge-case behavior. |
| `squeeze` | Function / class | NumPy operation squeeze. See the implementation for supported arguments and edge-case behavior. |
| `stack` | Function / class | NumPy operation stack. See the implementation for supported arguments and edge-case behavior. |
| `std` | Function / class | NumPy operation std. See the implementation for supported arguments and edge-case behavior. |
| `subtract` | Function / class | NumPy operation subtract. See the implementation for supported arguments and edge-case behavior. |
| `sum` | Function / class | NumPy operation sum. See the implementation for supported arguments and edge-case behavior. |
| `tan` | Function / class | NumPy operation tan. See the implementation for supported arguments and edge-case behavior. |
| `tile` | Function / class | NumPy operation tile. See the implementation for supported arguments and edge-case behavior. |
| `trace` | Function / class | NumPy operation trace. See the implementation for supported arguments and edge-case behavior. |
| `unique` | Function / class | NumPy operation unique. See the implementation for supported arguments and edge-case behavior. |
| `var_` | Function / class | NumPy operation var_. See the implementation for supported arguments and edge-case behavior. |
| `vstack` | Function / class | NumPy operation vstack. See the implementation for supported arguments and edge-case behavior. |
| `where` | Function / class | NumPy operation where. See the implementation for supported arguments and edge-case behavior. |
| `zeros` | Function / class | Create an array filled with zeros. |
| `zerosLike` | Function / class | NumPy operation zerosLike. See the implementation for supported arguments and edge-case behavior. |

## NDArray instance API

| API | Kind | Description |
|---|---|---|
| `get` | Method | NDArray operation get. See the implementation for supported arguments and edge-case behavior. |
| `set` | Method | NDArray operation set. See the implementation for supported arguments and edge-case behavior. |
| `toArray` | Method | NDArray operation toArray. See the implementation for supported arguments and edge-case behavior. |
| `tolist` | Method | NDArray operation tolist. See the implementation for supported arguments and edge-case behavior. |
| `item` | Method | NDArray operation item. See the implementation for supported arguments and edge-case behavior. |
| `copy` | Method | NDArray operation copy. See the implementation for supported arguments and edge-case behavior. |
| `reshape` | Method | NDArray operation reshape. See the implementation for supported arguments and edge-case behavior. |
| `transpose` | Method | NDArray operation transpose. See the implementation for supported arguments and edge-case behavior. |
| `T` | Method | NDArray operation T. See the implementation for supported arguments and edge-case behavior. |
| `slice` | Method | NDArray operation slice. See the implementation for supported arguments and edge-case behavior. |
| `take` | Method | NDArray operation take. See the implementation for supported arguments and edge-case behavior. |
| `astype` | Method | NDArray operation astype. See the implementation for supported arguments and edge-case behavior. |
| `map` | Method | NDArray operation map. See the implementation for supported arguments and edge-case behavior. |
| `sum` | Method | NDArray operation sum. See the implementation for supported arguments and edge-case behavior. |
| `mean` | Method | NDArray operation mean. See the implementation for supported arguments and edge-case behavior. |
| `min` | Method | NDArray operation min. See the implementation for supported arguments and edge-case behavior. |
| `max` | Method | NDArray operation max. See the implementation for supported arguments and edge-case behavior. |
| `std` | Method | NDArray operation std. See the implementation for supported arguments and edge-case behavior. |
| `toNpy` | Method | NDArray operation toNpy. See the implementation for supported arguments and edge-case behavior. |

## Compatibility notes

- Arrays use typed-array storage and expose shape/dtype metadata.
- Basic indexing, reshape, and transpose can return shared-buffer views.
- Broadcasting and supported dtypes are defined by the implementation; unsupported dtype names and incompatible shapes throw.
- `diff` currently supports one-dimensional input. Some convenience operations intentionally have narrower behavior than NumPy.
