# Changelog — v26

## Added
- NumPy: `searchsorted`, `digitize`
- SciPy: `stats.mannwhitneyu`, `signal.welch`
- `linalg.pinv` (advanced)
- Examples and tests

## Performance
- Binary search for `searchsorted` / `digitize` (O(log n) per query)
- Welch uses typed segment buffers and shared window energy

## Compatibility
- Additive API surface; no intentional breaks in this release
