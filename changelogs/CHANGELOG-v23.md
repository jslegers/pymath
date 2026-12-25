# Changelog — v23

## Added
- SciPy-inspired expansions:
  - Rank correlations (`spearmanr`, `kendalltau`), t-tests, chi-square, rankdata
  - Normal distribution helpers (`norm.cdf/pdf/ppf/sf/isf`)
  - Summary stats: `trim_mean`, `gmean`, `hmean`, `mode`, `iqr`
  - `integrate.simpson`, adaptive `quad`
  - Nelder–Mead `minimize`, `curve_fit`
  - `signal.convolve` / `correlate` / `detrend`
  - `spatial.distance` metrics and `pdist`
  - `special.gammaln`, `beta`, `factorial`, `comb`, `logsumexp`
  - `interpolate.lagrange` and additional `interp1d` kinds
- Polars expression methods: `exp`, `pow`, `clip`, `startsWith`, `endsWith`, `replace`, `length`, `isNan`
- Runnable examples: `examples/scipy-v23.mjs`, `examples/polars-v23.mjs`
- Regression tests: `tests/v23-expansion.test.js`
- API guide: `docs/expansions/V23-EXPANSION.md`

## Performance
- SciPy helpers prefer single-pass loops and typed intermediate buffers where practical
- Reduced intermediate `Array.from` / map chains on hot statistical paths

## Compatibility
- Existing APIs remain available; additions are dependency-free
- New functions are focused JavaScript implementations, not full Python-library replacements
- See `docs/expansions/V23-EXPANSION.md` for scope and limitations
