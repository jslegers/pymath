# pymath v35 — NumPy feature completeness

Large expansion of `ndarray.js` toward a practical NumPy subset.

## Highlights
- Creation: `empty`, `identity`, `tri` / `tril` / `triu`
- Manipulation: `swapaxes`, `moveaxis`, `rot90`, `flipud`/`fliplr`, `append`, `delete`, `compress`/`extract`, stacking/splitting helpers
- Ufuncs: logs, trig/hyperbolic, `arctan2`, `floor_divide`, comparisons, logical ops, `heaviside`, angle conversions
- Reductions: `nanprod`, `nanvar`
- `numpy.linalg`: `norm`, `det`, `inv`, `solve`, `matrix_power`

See [NUMPY-API.md](../NUMPY-API.md).
