# pymath-hybrid

A JavaScript numerical toolkit with a Python-`math`-inspired scalar API, scientific helpers, and optional Rust/WebAssembly batch kernels.

## Requirements

- Node.js 20+ (ES modules); Node.js 24+ is the recommended runtime
- Python 3 for the CPython API audit and oracle script
- Rust + `wasm-pack` only if you want to build the optional WASM module

## Quick start

```sh
npm test
npm run check
npm run check:cpython
npm run oracle
npm run bench
```

Import the default scalar API and named scientific utilities:

```js
import math, { Matrix, Complex, integrate, fft } from "pymath-hybrid";
console.log(math.hypot(3, 4)); // 5
const A = Matrix.from([[2, 1], [5, 3]]);
console.log(A.determinant());
```

## Included functionality

- Python-inspired `math` names, including constants, floating-point helpers, integer combinatorics, gamma and error functions.
- `BigInt`-aware factorial, gcd, lcm, integer square root, combinations, permutations, and product helpers (with explicit mixed-type restrictions).
- Dense `Float64Array` matrices: multiplication, transpose, determinant, and linear solve.
- Complex arithmetic, adaptive Simpson integration, trapezoidal integration, linear/Hermite interpolation, descriptive statistics, radix-2 FFT/IFFT.
- Browser worker pool, workload-specific adaptive backend benchmarking, and optional Rust/WASM batch kernels.

## Optional WebAssembly backend

Install Rust with the `wasm32-unknown-unknown` target and `wasm-pack`, then run:

```sh
npm run build:wasm
```

The JavaScript fallback remains available if the generated module is absent. Rust currently implements numerically scaled batch hypot and polynomial evaluation. The included benchmark compares the same batch-hypot operation for both candidates; it does not claim that WASM is faster. Benchmark on the actual target browser/device and workload before selecting a backend.

## Compatibility and numerical limitations

This is not a drop-in, bit-for-bit CPython replacement. JavaScript uses binary64 `Number`; Python integers are arbitrary precision. Integer helpers accept `BigInt` for larger exact values, but their return type is selected based on the inputs. Exception classes/messages and corner-case semantics are not fully identical to CPython. `gamma`/`lgamma` use a Lanczos approximation; `erf`/`erfc` are approximations; the fallback `fma` is not a truly fused operation on runtimes without `Math.fma`. `nextafter`'s optional step count is an extension beyond the basic CPython call. Scientific modules are compact baseline implementations, not replacements for NumPy/SciPy/BLAS/LAPACK. FFT currently requires power-of-two input lengths.

`npm run check:cpython` checks exported *names* against the local Python runtime only. Passing it does not establish semantic or numerical equivalence. Rust/WASM compilation and browser-specific performance must be verified in an environment with the required toolchain; they are not claimed as tested by this archive.

## Node.js support

The package supports Node.js 20+ without browser globals. Node.js 24+ is the recommended runtime for current deployments; the implementation retains a Node 20-compatible code path and does not require Node 24-only APIs. The package root resolves to the Node entry point in Node.js and to the browser entry point in browser-aware bundlers. You can also import the Node entry explicitly:

```js
import math, { Matrix, WorkerPool } from "pymath-hybrid";
// or: import math, { Matrix, WorkerPool } from "pymath-hybrid/node";

const pool = new WorkerPool({ size: 2 });
try {
  const norm = await pool.run("hypotBatch", { values: [3, 4] });
  console.log(norm); // 5
} finally {
  await pool.close();
}
```

The Node worker pool uses `node:worker_threads`, least-loaded task dispatch, and optional transferable objects via the third `run()` options argument (`{ transferList }`). These APIs are supported on Node 20+, while Node 24 is the primary performance target. The browser pool remains exported from the browser entry point. The pool supports `hypotBatch` and `polynomialBatch`, uses structured cloning for task data, rejects tasks assigned to workers that fail, and should be closed when no longer needed. Run its tests with `npm run test:node` (or all tests with `npm test`).

## Browser testing and continuous integration

The project tests browser behavior in a real Chromium instance with Playwright, including module loading and Web Worker execution. Install the development dependency and browser once:

```sh
npm install
npx playwright install chromium
```

Then run:

```sh
npm test                 # Node.js unit and worker-thread tests
npm run test:browser     # Chromium browser and browser-worker tests
npm run check            # syntax checks
npm run check:cpython    # exported-name audit against local CPython
npm run oracle           # print CPython reference values
npm run ci               # run all of the above in sequence
```

GitHub Actions is configured in `.github/workflows/ci.yml`. It runs on every push and pull request. The Node.js job tests Node 20, 22, and 24; the browser job runs on Node 24 and installs Chromium and runs the Playwright suite. A failing check fails the workflow and blocks a green CI result. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and contribution guidance, and [SECURITY.md](SECURITY.md) for vulnerability reporting guidance.
