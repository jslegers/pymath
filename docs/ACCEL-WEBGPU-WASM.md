# Acceleration: WebGPU, WebAssembly, and CPU

pymath keeps a pure-JavaScript core and layers optional accelerators behind a single facade.

## Import

```js
import {
  accel,
  acceleratedMatmul,
  probeAccelerators,
  isWebGPUAvailable,
} from 'pymath/accel';

import * as wasm from 'pymath/wasm';
import { webgpuMatmul, webgpuAxpy, createWebGPUDevice } from 'pymath/webgpu';
```

## Layout

| Module | Role |
|--------|------|
| `src/science/accel/buffers.js` | Shared `toF64`/`toF32`, `stableHypot`, `dotF64`, `sumF64`, `saxpyF64`, shape asserts |
| `src/science/performance.js` | `blockedGemm`, **`matmulCpu`**, memory pool, BLAS registration |
| `src/wasm/backend.js` | WASM loader + kernels with CPU fallback via shared helpers |
| `src/science/webgpu.js` | Device/pipeline cache, matmul, axpy/add/mul, LU/QR/Cholesky, tune |
| `src/science/accel/index.js` | **Unified router** (`acceleratedMatmul`, `probeAccelerators`, …) |
| `src/runtime/adaptive.js` | Size-based backend policy + benchmark selector |

## Behavior

- **WebGPU** is never claimed if `navigator.gpu` is missing; elementwise kernels fall back to CPU when `{ fallback: true }` (default for axpy/add/mul).
- **WASM** loads `src/wasm/pkg/pymath_rust.js` if present; otherwise every kernel uses the shared JS implementation.
- **Device & pipeline caches** avoid re-requesting adapters and recompiling WGSL on every call.
- **One CPU matmul** (`matmulCpu` / `blockedGemm`) is shared by WASM and WebGPU failure paths — no duplicated triple loops.

## Backend selection

```js
const info = await probeAccelerators();
const C = await acceleratedMatmul(A, B, m, k, n, { backend: 'auto' }); // auto | cpu | wasm | gpu
```

`chooseExecutionBackend({ size, gpuAvailable, wasmAvailable })` applies amortization thresholds (GPU only for large GEMM).

## Building WASM (optional)

Requires Rust + `wasm-pack`. The loader tolerates a missing `pkg/` directory.
