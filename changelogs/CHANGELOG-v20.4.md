# PyMath v20.4 — NumPy and pandas expansion

## Added
- NumPy-style `nanquantile` and `nanmedian`, including correct traversal of non-contiguous views and NaN propagation in ordinary `quantile`.
- pandas-style `Series.shift`, `Series.diff`, `Series.quantile`, `Series.median`, and average/min/max/first/dense ranking.
- `DataFrame.melt` for wide-to-long reshaping.
- GroupBy aggregations for median, variance, standard deviation, nunique, first and last, alongside existing sum/mean/min/max/count.

## CI and dependency installation
- Restored deterministic `npm ci` installation in every GitHub Actions workflow using the supplied committed lockfile.
- Added focused numerical and pandas feature tests.

## Notes
- The package lockfile is retained and updated with the package version.
- Browser tests still require their Playwright browser binaries to be installed by their respective CI jobs.
