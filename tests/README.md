# Tests

```sh
# full suite
npm test

# expansion suite (v22+)
npm run test:expansion

# upstream differential parity (uses python3 if NumPy/SciPy available)
npm run test:diff
```

## Layout

| Pattern | Purpose |
|---------|---------|
| `vNN-expansion.test.js` | Feature expansions (v22+) |
| `differential-parity.test.js` | Structural + optional CPython oracle |
| `numpy*.test.js` / `pandas*.test.js` | Core API coverage |
| `production-*.test.js` / `v1*.test.js` | Runtime / storage / cluster |

## Writing new tests

Prefer `node:test` + `node:assert/strict`. Keep numerical tolerances explicit (`1e-7`, `1e-10`).
