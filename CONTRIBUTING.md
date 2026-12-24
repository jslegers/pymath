# Contributing to pymath

Thanks for helping improve pymath. Contributions should preserve the browser and Node.js entry points and include regression tests for changed behavior.

## Requirements

- Node.js 20 or newer (CI also tests Node 22 and 24).
- npm.
- Python 3 for the CPython API-name audit and reference oracle.
- Chromium is installed automatically by Playwright for browser tests.
- Rust and `wasm-pack` are only needed when changing or rebuilding the optional WebAssembly backend.

## Set up locally

```sh
git clone https://github.com/<owner>/pymath.git
cd pymath
npm install
npx playwright install chromium
```

## Run checks before submitting

```sh
npm test                 # Node's built-in test runner: core, science, and Node worker tests
npm run test:browser     # real Chromium tests, including browser module workers
npm run check            # JavaScript syntax checks
npm run check:cpython    # compare exported math names with the local CPython runtime
npm run oracle           # print reference values from CPython
```

`npm run ci` runs the full local validation sequence (including browser tests). `npm run bench` runs informational benchmarks; benchmark results are not pass/fail performance guarantees.

## Pull requests

1. Keep changes focused and explain the numerical or API behavior being changed.
2. Add tests for normal cases, boundaries, invalid inputs, and relevant floating-point edge cases.
3. Run the checks above and include relevant results in the pull-request description.
4. Do not commit generated `node_modules`, Rust `target`, or generated `src/wasm/pkg` files.
5. Document known precision limits and avoid claiming CPython equivalence unless behavior has been tested against CPython.

GitHub Actions runs the Node.js suite on Node 20, 22, and 24, and runs the browser suite in Chromium on every push and pull request.


## Runtime compatibility

The supported minimum is Node.js 20. Node.js 24 is the recommended performance target, but contributions must retain Node.js 20 compatibility. Avoid APIs introduced after Node.js 20 unless guarded by feature detection with a tested fallback. Browser code must remain free of static imports from `node:` modules; Node-specific functionality belongs under `src/node/`.

## Code Style & Commenting Conventions

- **JSDoc & inline comments:** Document public classes, exported helpers, non-obvious invariants (such as zero-copy `SharedStorage` adoption vs. null-mask copies), and numerical caveats (such as IEEE-754 binary64 rounding or Lanczos/Neumaier approximations).
- **Cross-browser parity:** When editing `src/index.js`, `src/science/storage.js`, or `src/science/dataframe.js`, verify both Node tests (`npm test`) and Playwright cross-browser tests (`npm run test:browser:all`).
- **YAML hygiene:** Keep GitHub Actions `run:` blocks using `|` when chaining multiple shell commands.
