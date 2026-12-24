# Changelog

Notable changes to pymath-hybrid are documented here.

## Unreleased

- Added Playwright-based Chromium tests for the browser entry point and module-worker pool.
- Added GitHub Actions CI for Node.js 20, 22, and 24, plus Chromium browser tests.
- Added contributor, security, and project setup documentation.
- Added `npm run ci` for the complete local validation sequence.
- Fixed Node worker startup under test runners and CI by preventing invalid parent-process CLI flags from being inherited by worker threads.
- Made the browser matrix determinant assertion tolerant of normal IEEE-754 rounding error.

## Unreleased — Node.js 24+ focus

- Set Node.js 24 as the minimum supported runtime.
- Updated CI to test Node.js 24 and 25, with Chromium browser tests on Node.js 24.
- Modernized the Node worker pool with URL-based worker construction, named workers, optional resource limits, least-loaded scheduling, transferable payload support, and message-deserialization error handling.
- Switched CI dependency installation to `npm ci` for lockfile-reproducible builds.
