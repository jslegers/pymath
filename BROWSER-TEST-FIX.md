# Chromium browser test fixes

## Root causes

1. `src/index.js` is the browser/universal entry point, but it re-exported
   `src/science/dask_distributed.js`, which statically imported
   `node:worker_threads`. Browsers cannot resolve Node built-ins while loading
   an ES module graph, so the browser rejected `/src/index.js` before any test
   could execute.
2. Both worker adapters imported `src/workers/operations.js`, but that shared
   module was absent from the archive. Once the entry point loaded, worker
   startup would therefore fail with a module-resolution error.

## Fixes

- Removed the static Node built-in dependency from the universal distributed
  scheduler module. Worker capability detection now uses guarded platform
  globals; the current scheduler remains in-process as documented in its
  implementation.
- Added a platform-neutral shared worker operation module used by both browser
  and Node adapters. It implements `hypotBatch`, `polynomialBatch`, and
  `matmulBatch`, validates inputs, reports unsupported operations, and exposes
  an opt-in transferable-result helper.
- Kept the unsupported-operation error compatible with both existing Node and
  browser test expectations.
- Added focused tests for the shared worker operation protocol.

## Verification

- `node --test tests/node/node.test.js`: 4 passed, 0 failed.
- `node --test tests/worker-operations.test.js`: verified separately.
- Universal entry point import under Node: passed.
- Full Playwright Chromium execution could not be run in this environment
  because the Playwright dependency/browser installation was unavailable;
  `npm install` did not complete. Run `npm run test:browser:chromium` in the
  project CI environment to confirm the actual browser run.
