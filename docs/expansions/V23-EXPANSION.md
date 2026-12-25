# pymath v23 Expansion

Focused, dependency-free extensions across SciPy-inspired numerics, Polars expressions, examples, and regression tests.

## SciPy-inspired additions

### `scipy.stats`
- `spearmanr`, `kendalltau` rank correlations
- `ttest_1samp`, `ttest_ind` (Student / Welch)
- `chisquare`, `rankdata`
- `norm.cdf` / `pdf` / `ppf` / `sf` / `isf`
- `trim_mean`, `gmean`, `hmean`, `mode`, `iqr`
- Improved `linregress` / `pearsonr` with approximate p-values
- Allocation-light helpers for typed-array inputs

### `scipy.integrate`
- `simpson` composite rule
- `quad` adaptive Simpson-style quadrature

### `scipy.optimize`
- Nelder–Mead `minimize` (default) and gradient descent option
- `curve_fit` (finite-difference Levenberg–Marquardt lite)

### `scipy.signal`
- `convolve`, `correlate` (`full` / `same` / `valid`)
- `detrend` (constant / linear)

### `scipy.spatial.distance`
- `euclidean`, `cosine`, `cityblock`, `chebyshev`, `hamming`, `pdist`

### `scipy.special`
- `gammaln`, `beta`, `factorial`, `comb`, `logsumexp`

### `scipy.interpolate`
- `lagrange` polynomial interpolator
- `interp1d` kinds: `linear`, `nearest`, `previous`, `next`

## Polars-inspired expression methods

`Expr` now also supports:
- `exp`, `pow`, `clip`
- `startsWith`, `endsWith`, `replace`, `length`
- `isNan`

## Examples

- `examples/scipy-v23.mjs` — stats, integrate, optimize, signal, spatial, special
- `examples/polars-v23.mjs` — lazy filter / withColumns / string & numeric expr

## Tests

- `tests/v23-expansion.test.js` — regression coverage for the new APIs

## Scope and limitations

These remain portable JavaScript subsets. Hypothesis-test p-values use a normal approximation (no full t / χ² CDFs). `curve_fit` is intended for small parameter counts. Polars `LazyFrame` still materializes at `collect()`. Numerical edge cases and API surface are not intended to match CPython SciPy / Polars bit-for-bit.
