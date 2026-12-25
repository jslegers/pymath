# pymath v27 Expansion

## NumPy
- `polyfit(x, y, deg)` / `polyval(p, x)` — least-squares polynomial fit & evaluation
- `argwhere(x)` — coordinates of nonzero entries
- `full_like` / `zeros_like` / `ones_like`
- `cov(m, { rowvar, ddof })` — sample covariance matrix

## SciPy
- `stats.ttest_rel(a, b)` — paired t-test
- `spatial.distance.cdist(XA, XB, metric)` — pairwise distances between two sets

## Examples
- `examples/poly-and-distance-v27.mjs`

## Tests
- `tests/v27-expansion.test.js`
