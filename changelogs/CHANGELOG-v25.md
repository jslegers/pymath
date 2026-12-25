# Changelog — v25

## Added
- NumPy: `logspace`, `geomspace`, `trapz`/`trapezoid`, `nanpercentile`, `atleast_1d`/`atleast_2d`, `broadcast_to`
- SciPy: `stats.ks_2samp`
- Polars: `cumsum`, `diff` expressions
- Examples and regression tests

## Performance
- Typed-buffer `histogram` and `bincount`
- Avoid `Math.min(...array)` / `Math.max(...array)` on large inputs in histogram

## Compatibility
- Existing APIs preserved; new functions are additive
