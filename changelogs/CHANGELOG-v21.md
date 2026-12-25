# PyMath v21 — Polars-style queries, SciPy-style science, and performance architecture

## Added: Polars-inspired data processing
- Added `LazyFrame` with deferred `filter`, `select`, `withColumns`, `withColumn`,
  `drop`, `sort`, `limit`, `groupBy`, `collect`, `collectAsync`, and `explain`.
- Added immutable expression builders: `col`, `lit`, `when`, arithmetic,
  comparisons, boolean operators, casts, aliases, and common math transforms.
- Added group aggregation through the lazy query API.
- Added `pymath/polars` package subpath.

## Added: SciPy-inspired scientific computing
- Added `scipy.stats`: descriptive statistics, z-scores, Pearson/Spearman
  correlation, one-sample t statistic, and normal PDF/CDF/quantile.
- Added `scipy.linalg`: norm, solve, determinant, inverse, least-squares, and
  1x1/2x2 eigenvalue support.
- Added `scipy.integrate`: trapezoidal, Simpson, and adaptive Simpson quadrature.
- Added `scipy.optimize`: finite-difference gradient minimization, bracketed
  root finding, and scalar Newton root finding.
- Added `scipy.interpolate.interp1d` and `scipy.special` erf/erfc/gamma.
- Added `pymath/scipy` package subpath and root namespace exports.

## Architecture and performance
- Centralized lazy expression evaluation and immutable query-plan construction.
- Kept the existing typed-array, shared-storage, worker, WebAssembly, and
  adaptive execution backends available without adding runtime dependencies.
- Added syntax checks and focused v21 regression tests.

## Documentation
- Added `docs/POLARs-SCIPY-API.md` with API reference, runnable examples,
  performance guidance, and explicit compatibility limitations.

## Compatibility notes
- PyMath v21 APIs are focused JavaScript-inspired interfaces, not complete
  Python Polars or SciPy ports.
- Statistical test p-values are placeholders (`NaN`); 1x1/2x2 eigenvalues are
  supported; least-squares uses normal equations and is best suited to small,
  well-conditioned inputs.
