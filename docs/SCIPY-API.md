# SciPy-compatible API (`src/science/scipy.js`)

```js
import { scipy } from 'pymath/scipy';
// or import { scipy } from 'pymath';
```

Portable JavaScript subset — p-values and special functions are **approximations**.

## `scipy.stats`
Descriptive: `describe`, `gmean`, `hmean`, `mode`, `moment`, `skew`, `kurtosis`, `sem`, `variation`, `iqr`, `median_abs_deviation`, `zscore`, `trim_mean`, `ewma`, `rankdata`, `percentileofscore`

Correlation / regression: `pearsonr`, `spearmanr`, `kendalltau`, `linregress`

Tests: `ttest_1samp`, `ttest_ind`, `ttest_rel`, `mannwhitneyu`, `ks_2samp`, `chisquare`, `chi2_contingency`, `f_oneway`, `friedmanchisquare`, `jarque_bera`, `normaltest`, `shapiro` (JB approx)

Distributions / distances: `entropy`, `gaussian_kde`, `wasserstein_distance`, `energy_distance`, `circmean`, `bootstrap`

## `scipy.linalg`
`norm`, `det`, `inv`, `solve`, `lstsq`, `eigvals`, `pinv`, `matrix_rank`, `cholesky`

## `scipy.integrate`
`quad`, `trapezoid`, `simpson`, `cumulative_trapezoid`, `fixed_quad`

## `scipy.optimize`
`minimize`, `minimize_scalar`, `brentq`, `root`, `curve_fit`

## `scipy.interpolate`
`interp1d`, `lagrange`

## `scipy.signal`
`convolve`, `correlate`, `detrend`, `smooth`, `gaussian_filter1d`, `welch`, `periodogram`, `find_peaks`, `medfilt`, `resample`, `windows.{hann,hamming,blackman,boxcar}`

## `scipy.spatial.distance`
`euclidean`, `sqeuclidean`, `cosine`, `cityblock`, `chebyshev`, `hamming`, `minkowski`, `pdist`, `cdist`

## `scipy.special`
`erf`, `erfc`, `gamma`, `gammaln`, `digamma`, `beta`, `factorial`, `comb` / `binom`, `logsumexp`, `softmax`, `expit`, `logit`, `rel_entr`, `kl_div`

## `scipy.fft`
Re-exports `fft`, `ifft`, `rfft`, `irfft`, `fftfreq` from the core FFT module.

## Limits
No full continuous/discrete distribution objects, sparse matrices, ODE solvers (`solve_ivp`), or LAPACK-quality eigensolvers. Hypothesis-test p-values often use normal/chi-square approximations.


## Recent additions (v39)

**stats:** `wilcoxon`, `kruskal`, `theilslopes`

**optimize:** `root_scalar`, `nnls`

**integrate:** `dblquad`

**interpolate:** `CubicSpline`

**signal:** `hilbert`, `windows.tukey`

**special:** `zeta`

**spatial.distance:** `jaccard`

**linalg:** `svd`, `null_space` (via ndarray backend)
