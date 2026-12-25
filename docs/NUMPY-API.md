# NumPy-compatible API (`src/science/ndarray.js`)

Import as:

```js
import np, { asarray, matmul, linalg } from 'pymath/numpy';
// or
import { np } from 'pymath';
```

This is a **portable JavaScript subset** of NumPy — not a full BLAS/LAPACK stack. Shapes, dtypes, and edge cases may differ.

## Array creation
`array`, `asarray`, `zeros`, `ones`, `full`, `empty`, `empty_like`, `zeros_like`, `ones_like`, `full_like`, `eye`, `identity`, `arange`, `linspace`, `logspace`, `geomspace`, `tri`, `diag`, `meshgrid`

## Shape & manipulation
`reshape` (method), `ravel`, `flatten`, `squeeze`, `expandDims`, `transpose` / `swapaxes` / `moveaxis`, `roll`, `flip` / `flipud` / `fliplr`, `rot90`, `repeat`, `tile`, `broadcast_to`, `atleast_1d`, `atleast_2d`

## Joining & splitting
`concatenate`, `stack`, `vstack`, `hstack`, `dstack`, `column_stack`, `row_stack`, `append`, `array_split`, `hsplit`, `vsplit`

## Indexing helpers
`nonzero`, `argwhere`, `take`, `compress`, `extract`, `delete`, `where`, `searchsorted`, `digitize`, `isin` / `in1d`

## Sorting & set ops
`sort`, `argsort`, `lexsort`, `unique`, `union1d`, `intersect1d`, `setdiff1d`, `setxor1d`

## Math ufuncs
`add`, `subtract`, `multiply`, `divide`, `power`, `floor_divide`, `mod` / `remainder` / `fmod`, `negative`, `abs`, `sign`, `sqrt`, `cbrt`, `square`, `reciprocal`, `exp`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`, `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`, `degrees`, `radians`, `hypot`, `heaviside`, `clip`, `floor`, `ceil`, `round`

## Comparisons & logic
`equal`, `not_equal`, `greater`, `greater_equal`, `less`, `less_equal`, `logical_and`, `logical_or`, `logical_xor`, `logical_not`, `isnan`, `isfinite`, `isclose`, `allclose`, `arrayequal`

## Reductions
`sum`, `prod`, `mean`, `median`, `std`, `var`, `min`, `max`, `ptp`, `argmin`, `argmax`, `all`, `any`, `count_nonzero`, `cumsum`, `cumprod`, `average` (weights), `trapz` / `trapezoid`, `gradient`

## NaN-aware
`nansum`, `nanprod`, `nanmean`, `nanstd`, `nanvar`, `nanmin`, `nanmax`, `nanmedian`, `nanpercentile`, `nanquantile`, `nanargmax`, `nanargmin`, `nan_to_num`

## Linear algebra
- Top-level: `dot`, `matmul`, `inner`, `outer`, `cross`, `trace`, `einsum`, `cov`, `corrcoef`
- `np.linalg`: `norm`, `det`, `inv`, `solve`, `matrix_power`

## Polynomials & signal-ish
`polyfit`, `polyval`, `convolve`, `moving_average`, `histogram`, `bincount`

## Random
`random`, `default_rng` (PCG-like)

## IO
`encodeNPY`, `decodeNPY`

## Utilities
`vectorize`, `percentile` / `quantile`

## Not implemented / limited
Advanced indexing (`a[a>0]=…`), full broadcasting for all ops, object/string dtypes, masked arrays, `einsum` optimization paths, LAPACK SVD/eigh, memory-mapped arrays, ufunc `out=` / `where=` kwargs.


## Recent additions (v39)

`ediff1d`, `flatnonzero`, `trim_zeros`, `unravel_index`, `ravel_multi_index`, `vdot`, `kron`, `tensordot`, `angle`/`real`/`imag`/`conj`, `fromfunction`, `diagflat`, `vander`, `broadcast_arrays`, `apply_along_axis`

`linalg.svd`, `linalg.null_space` (small-matrix Jacobi-style)
