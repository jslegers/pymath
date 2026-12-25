# CI test matrix

The `Test matrix` workflow runs seven independent jobs on pushes to `main`/`master`, pull requests, and manual dispatch:

1. **Core Node tests** — `npm run test:core` (`tests/*.test.js` only).
2. **Dedicated Node worker tests** — `npm run test:node` (`tests/node/*.test.js`).
3. **Chromium browser tests** — Playwright `chromium` project.
4. **Firefox browser tests** — Playwright `firefox` project.
5. **Microsoft Edge browser tests** — Playwright `edge` project using the `msedge` channel.
6. **Syntax and compatibility** — `npm run check`, CPython API audit, CPython oracle, and NumPy/pandas differential checks.
7. **Performance benchmarks** — separate informational job that uploads `benchmark-current.json`; it does not gate correctness on noisy hosted-runner timings.

Each browser job installs and runs its own engine, so a failure is reported independently. The core test command intentionally excludes `tests/node` to avoid silently combining or duplicating the dedicated worker suite.

There is no committed `package-lock.json` in this source archive, so workflows use `npm install --no-audit --no-fund`. Once a lockfile is committed, switch these install steps to `npm ci` for reproducible dependency resolution.
