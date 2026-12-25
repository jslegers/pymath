# NumPy API reference

This is the public API exported by `pymath/numpy` and the package's `np` namespace. The implementation is NumPy-inspired; it does not claim complete NumPy compatibility.

| API | Kind | Description |
|---|---|---|
| `NDArray` | Function / class | N-dimensional typed-array container with shape-aware operations and shared-buffer views. |
| `Random` | Function / class | Seedable pseudo-random number generator. |
| `abs` | Function / class | NumPy operation abs. Arguments: see source signature. See implementation edge-case behavior. |
| `add` | Function / class | NumPy operation add. Arguments: `add(a,b)`. See implementation edge-case behavior. |
| `all` | Function / class | NumPy operation all. Arguments: see source signature. See implementation edge-case behavior. |
| `allclose` | Function / class | NumPy operation allclose. Arguments: `allclose(a, b, opts = {})`. See implementation edge-case behavior. |
| `any` | Function / class | NumPy operation any. Arguments: see source signature. See implementation edge-case behavior. |
| `arange` | Function / class | Create evenly spaced values over a half-open interval. |
| `argmax` | Function / class | NumPy operation argmax. Arguments: see source signature. See implementation edge-case behavior. |
| `argmin` | Function / class | NumPy operation argmin. Arguments: see source signature. See implementation edge-case behavior. |
| `argsort` | Function / class | NumPy operation argsort. Arguments: `argsort(x)`. See implementation edge-case behavior. |
| `array` | Function / class | Construct an NDArray from nested array-like input. |
| `arrayEqual` | Function / class | NumPy operation arrayEqual. Arguments: `arrayEqual(a, b)`. See implementation edge-case behavior. |
| `asarray` | Function / class | Convert input to an NDArray, avoiding a copy when possible. |
| `ceil` | Function / class | NumPy operation ceil. Arguments: see source signature. See implementation edge-case behavior. |
| `clip` | Function / class | NumPy operation clip. Arguments: `clip(x,l,h)`. See implementation edge-case behavior. |
| `concatenate` | Function / class | NumPy operation concatenate. Arguments: `concatenate(arrays,axis=0)`. See implementation edge-case behavior. |
| `cos` | Function / class | NumPy operation cos. Arguments: see source signature. See implementation edge-case behavior. |
| `countNonzero` | Function / class | NumPy operation countNonzero. Arguments: `countNonzero(x)`. See implementation edge-case behavior. |
| `cross` | Function / class | NumPy operation cross. Arguments: `cross(a, b)`. See implementation edge-case behavior. |
| `cumprod` | Function / class | NumPy operation cumprod. Arguments: `cumprod(x)`. See implementation edge-case behavior. |
| `cumsum` | Function / class | NumPy operation cumsum. Arguments: `cumsum(cols=null)`. See implementation edge-case behavior. |
| `decodeNPY` | Function / class | Decode a NumPy .npy byte sequence into an NDArray. |
| `default_rng` | Function / class | Create a seeded random-number generator. |
| `diag` | Function / class | NumPy operation diag. Arguments: `diag(x,k=0)`. See implementation edge-case behavior. |
| `diff` | Function / class | NumPy operation diff. Arguments: `diff(x,n=1)`. See implementation edge-case behavior. |
| `divide` | Function / class | NumPy operation divide. Arguments: see source signature. See implementation edge-case behavior. |
| `dot` | Function / class | NumPy operation dot. Arguments: see source signature. See implementation edge-case behavior. |
| `einsum` | Function / class | NumPy operation einsum. Arguments: `einsum(spec,...operands)`. See implementation edge-case behavior. |
| `encodeNPY` | Function / class | Encode an NDArray as a NumPy .npy byte sequence. |
| `exp` | Function / class | NumPy operation exp. Arguments: see source signature. See implementation edge-case behavior. |
| `expandDims` | Function / class | NumPy operation expandDims. Arguments: `expandDims(x, axis = 0)`. See implementation edge-case behavior. |
| `eye` | Function / class | Create a two-dimensional identity matrix. |
| `flatten` | Function / class | NumPy operation flatten. Arguments: `flatten(x)`. See implementation edge-case behavior. |
| `flip` | Function / class | NumPy operation flip. Arguments: `flip(x)`. See implementation edge-case behavior. |
| `floor` | Function / class | NumPy operation floor. Arguments: see source signature. See implementation edge-case behavior. |
| `full` | Function / class | Create an array filled with a scalar value. |
| `hstack` | Function / class | NumPy operation hstack. Arguments: see source signature. See implementation edge-case behavior. |
| `inner` | Function / class | NumPy operation inner. Arguments: `inner(a, b)`. See implementation edge-case behavior. |
| `isclose` | Function / class | NumPy operation isclose. Arguments: `isclose(a, b, { rtol = 1e-5, atol = 1e-8 } = {})`. See implementation edge-case behavior. |
| `isfinite` | Function / class | NumPy operation isfinite. Arguments: see source signature. See implementation edge-case behavior. |
| `isnan` | Function / class | NumPy operation isnan. Arguments: see source signature. See implementation edge-case behavior. |
| `linspace` | Function / class | Create evenly spaced values over a closed interval. |
| `log` | Function / class | NumPy operation log. Arguments: see source signature. See implementation edge-case behavior. |
| `matmul` | Function / class | NumPy operation matmul. Arguments: `matmul(aa,bb)`. See implementation edge-case behavior. |
| `max` | Function / class | NumPy operation max. Arguments: see source signature. See implementation edge-case behavior. |
| `maximum` | Function / class | NumPy operation maximum. Arguments: see source signature. See implementation edge-case behavior. |
| `mean` | Function / class | NumPy operation mean. Arguments: `mean()`. See implementation edge-case behavior. |
| `median` | Function / class | NumPy operation median. Arguments: `median(x)`. See implementation edge-case behavior. |
| `min` | Function / class | NumPy operation min. Arguments: see source signature. See implementation edge-case behavior. |
| `minimum` | Function / class | NumPy operation minimum. Arguments: see source signature. See implementation edge-case behavior. |
| `multiply` | Function / class | NumPy operation multiply. Arguments: see source signature. See implementation edge-case behavior. |
| `nanmax` | Function / class | NumPy operation nanmax. Arguments: `nanmax(x)`. See implementation edge-case behavior. |
| `nanmean` | Function / class | NumPy operation nanmean. Arguments: `nanmean(x)`. See implementation edge-case behavior. |
| `nanmin` | Function / class | NumPy operation nanmin. Arguments: `nanmin(x)`. See implementation edge-case behavior. |
| `nanstd` | Function / class | NumPy operation nanstd. Arguments: `nanstd(x,ddof=0)`. See implementation edge-case behavior. |
| `nansum` | Function / class | NumPy operation nansum. Arguments: `nansum(x)`. See implementation edge-case behavior. |
| `negative` | Function / class | NumPy operation negative. Arguments: see source signature. See implementation edge-case behavior. |
| `nonzero` | Function / class | NumPy operation nonzero. Arguments: `nonzero(x)`. See implementation edge-case behavior. |
| `numpy` | Namespace / object | NumPy operation numpy. Arguments: see source signature. See implementation edge-case behavior. |
| `ones` | Function / class | Create an array filled with ones. |
| `onesLike` | Function / class | NumPy operation onesLike. Arguments: see source signature. See implementation edge-case behavior. |
| `outer` | Function / class | NumPy operation outer. Arguments: `outer(a, b)`. See implementation edge-case behavior. |
| `percentile` | Function / class | NumPy operation percentile. Arguments: see source signature. See implementation edge-case behavior. |
| `power` | Function / class | NumPy operation power. Arguments: see source signature. See implementation edge-case behavior. |
| `prod` | Function / class | NumPy operation prod. Arguments: see source signature. See implementation edge-case behavior. |
| `quantile` | Function / class | NumPy operation quantile. Arguments: `quantile(x,q)`. See implementation edge-case behavior. |
| `random` | Namespace / object | Default random-number generator instance. |
| `ravel` | Function / class | NumPy operation ravel. Arguments: `ravel(x)`. See implementation edge-case behavior. |
| `repeat` | Function / class | NumPy operation repeat. Arguments: `repeat(x, repeats)`. See implementation edge-case behavior. |
| `roll` | Function / class | NumPy operation roll. Arguments: `roll(x, shift)`. See implementation edge-case behavior. |
| `round` | Function / class | NumPy operation round. Arguments: see source signature. See implementation edge-case behavior. |
| `sin` | Function / class | NumPy operation sin. Arguments: see source signature. See implementation edge-case behavior. |
| `sort` | Function / class | NumPy operation sort. Arguments: `sort(x, { axis = -1 } = {})`. See implementation edge-case behavior. |
| `sqrt` | Function / class | NumPy operation sqrt. Arguments: see source signature. See implementation edge-case behavior. |
| `squeeze` | Function / class | NumPy operation squeeze. Arguments: `squeeze(x)`. See implementation edge-case behavior. |
| `stack` | Function / class | NumPy operation stack. Arguments: `stack(xs,axis=0)`. See implementation edge-case behavior. |
| `std` | Function / class | NumPy operation std. Arguments: see source signature. See implementation edge-case behavior. |
| `subtract` | Function / class | NumPy operation subtract. Arguments: see source signature. See implementation edge-case behavior. |
| `sum` | Function / class | NumPy operation sum. Arguments: `sum(x,a)`. See implementation edge-case behavior. |
| `tan` | Function / class | NumPy operation tan. Arguments: see source signature. See implementation edge-case behavior. |
| `tile` | Function / class | NumPy operation tile. Arguments: `tile(x, reps)`. See implementation edge-case behavior. |
| `trace` | Function / class | NumPy operation trace. Arguments: see source signature. See implementation edge-case behavior. |
| `unique` | Function / class | NumPy operation unique. Arguments: `unique(x)`. See implementation edge-case behavior. |
| `var_` | Function / class | NumPy operation var_. Arguments: `var_(x,axis,ddof=0)`. See implementation edge-case behavior. |
| `vstack` | Function / class | NumPy operation vstack. Arguments: see source signature. See implementation edge-case behavior. |
| `where` | Function / class | NumPy operation where. Arguments: `where(c,x,y)`. See implementation edge-case behavior. |
| `zeros` | Function / class | Create an array filled with zeros. |
| `zerosLike` | Function / class | NumPy operation zerosLike. Arguments: see source signature. See implementation edge-case behavior. |

## NDArray instance API

| API | Kind | Description |
|---|---|---|
| `get` | Method | NDArray operation get. Arguments: `get(...c)`. See implementation edge-case behavior. |
| `set` | Method | NDArray operation set. Arguments: `set(column,values)`. See implementation edge-case behavior. |
| `toArray` | Method | NDArray operation toArray. Arguments: `toArray()`. See implementation edge-case behavior. |
| `tolist` | Method | NDArray operation tolist. Arguments: see source signature. See implementation edge-case behavior. |
| `item` | Method | NDArray operation item. Arguments: see source signature. See implementation edge-case behavior. |
| `copy` | Method | NDArray operation copy. Arguments: `copy()`. See implementation edge-case behavior. |
| `reshape` | Method | NDArray operation reshape. Arguments: `reshape(...r)`. See implementation edge-case behavior. |
| `transpose` | Method | NDArray operation transpose. Arguments: `transpose(...axes)`. See implementation edge-case behavior. |
| `T` | Method | NDArray operation T. Arguments: `T()`. See implementation edge-case behavior. |
| `slice` | Method | NDArray operation slice. Arguments: `slice(...selectors)`. See implementation edge-case behavior. |
| `take` | Method | NDArray operation take. Arguments: `take(indices,axis=0)`. See implementation edge-case behavior. |
| `astype` | Method | NDArray operation astype. Arguments: `astype(dtype)`. See implementation edge-case behavior. |
| `map` | Method | NDArray operation map. Arguments: `map(fn)`. See implementation edge-case behavior. |
| `sum` | Method | NDArray operation sum. Arguments: `sum(axis)`. See implementation edge-case behavior. |
| `mean` | Method | NDArray operation mean. Arguments: `mean()`. See implementation edge-case behavior. |
| `min` | Method | NDArray operation min. Arguments: see source signature. See implementation edge-case behavior. |
| `max` | Method | NDArray operation max. Arguments: see source signature. See implementation edge-case behavior. |
| `std` | Method | NDArray operation std. Arguments: see source signature. See implementation edge-case behavior. |
| `toNpy` | Method | NDArray operation toNpy. Arguments: `toNpy()`. See implementation edge-case behavior. |

## Compatibility notes

- Arrays use typed-array storage and expose shape/dtype metadata.
- Basic indexing, reshape, and transpose can return shared-buffer views.
- Broadcasting and supported dtypes are defined by the implementation; unsupported dtype names and incompatible shapes throw.
- `diff` currently supports one-dimensional input. Some convenience operations intentionally have narrower behavior than NumPy.


## Reductions & sorting (v34+)

| Function | Notes |
|----------|-------|
| `ptp(a)` | Peak-to-peak range (max − min), ignoring non-finite |
| `count_nonzero(a)` | Count of non-zero, non-null entries |
| `lexsort(keys)` | Lexicographic argsort; **last** key is primary (NumPy convention) |
| `corrcoef(x, y?)` | Pearson correlation matrix |
| `average(a, { weights })` | Weighted mean |
| `nanargmax` / `nanargmin` | Argmax/min ignoring NaN |
| `vectorize(fn)` | Elementwise scalar→array wrapper |
