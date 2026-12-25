# PyMath v20.3

## CI test matrix restoration

- Split core Node tests from dedicated Node worker tests.
- Added independent GitHub Actions jobs for Chromium, Firefox, and Microsoft Edge.
- Added a syntax and compatibility job covering syntax checks, CPython API audit, CPython oracle, and NumPy/pandas differential checks.
- Kept performance benchmarks in a separate informational job with artifact upload.
- Retained `npm install` because this source archive has no committed `package-lock.json`; switch to `npm ci` after committing one.
