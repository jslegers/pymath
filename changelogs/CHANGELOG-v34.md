# Changelog — v34

## Added
- NumPy: `ptp`, `count_nonzero`, `lexsort`
- SciPy: `stats.iqr`
- pandas: `DataFrame.info`, `memory_usage`
- Polars: null-safe `round`/`abs`, `isNull`/`isNotNull`
- API documentation updates and example

## Fixed
- Polars `round` no longer turns `null` into `0`
