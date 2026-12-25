# pymath v36 — SciPy feature completeness

Audit-driven expansion of `src/science/scipy.js`.

## Added
- **stats**: `moment`, `skew`, `kurtosis`, `f_oneway`, `jarque_bera` / `normaltest` / `shapiro` (approx), `chi2_contingency`, `friedmanchisquare`
- **linalg**: `pinv`, `matrix_rank`, `cholesky`
- **signal**: `find_peaks`, `medfilt`, `resample`, `periodogram`
- **special**: `expit`, `logit`, `softmax`, `digamma`, `rel_entr` / `kl_div`, `binom`
- **integrate**: `fixed_quad`
- **spatial.distance**: `minkowski`, `sqeuclidean`
- **fft**: namespace re-export on `scipy.fft`

See [SCIPY-API.md](../SCIPY-API.md).
