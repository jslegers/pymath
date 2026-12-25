# pymath v26 Expansion

## NumPy
- `searchsorted(a, v, side='left'|'right')` — binary search insertion indices
- `digitize(x, bins, right=false)` — assign values to bins

## SciPy
- `stats.mannwhitneyu(x, y, { alternative })` — rank-sum test with normal approx p-value
- `signal.welch(x, { fs, nperseg, noverlap, window })` — Welch PSD (`{ f, Pxx }`)

## Linear algebra
- `linalg.pinv(A)` — Moore–Penrose pseudoinverse via normal equations (full column/row rank)

## Examples
- `examples/dsp-stats-v26.mjs`

## Tests
- `tests/v26-expansion.test.js`
