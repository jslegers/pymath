# Changelog

Notable changes to pymath-hybrid are documented here.

## Unreleased

- Added Playwright-based Chromium tests for the browser entry point and module-worker pool.
- Added GitHub Actions CI for Node.js 20, 22, and 24, plus Chromium browser tests.
- Added contributor, security, and project setup documentation.
- Added `npm run ci` for the complete local validation sequence.
- Fixed Node worker startup under test runners and CI by preventing invalid parent-process CLI flags from being inherited by worker threads.
- Made the browser matrix determinant assertion tolerant of normal IEEE-754 rounding error.
