# PyMath v12 Advanced Runtime

## Added
- Optional WebGPU f32 matrix multiplication via `webgpuMatmul` and device creation via `createWebGPUDevice`.
- Rust wasm32 `simd128` build command (`npm run build:wasm:simd`) for the existing SIMD GEMM kernel.
- Paired advanced gather/scatter indexing with one-dimensional broadcasting on `NDArray`.
- Dictionary-encoded `Categorical` values and DataFrame categorical construction.
- MultiIndex level access, prefix slicing, level dropping, sorting, and DataFrame `setIndex`.
- Async-iterable/ReadableStream CSV chunk reader and chunked CSV writer.
- `distributedMap` dispatch to the existing browser/Node worker-pool protocol.
- Cache-blocked 2-D Float64 GEMM fallback.
- Focused differential oracle comparing PyMath operations with installed NumPy and pandas.

## Explicit limitations
- WebGPU requires a compatible browser/device and has not been exercised on physical GPU hardware in this build environment.
- SIMD source and build configuration are included; the compiled WASM artifact is not bundled. Build it with Rust, wasm32 target, and wasm-pack.
- Advanced indexing covers paired coordinate vectors; full NumPy mixed advanced/basic indexing, boolean broadcasting, and assignment semantics remain incomplete.
- Out-of-core CSV is chunk-bounded but does not support quoted fields spanning multiple physical lines. It is not a general Parquet/Arrow disk query engine.
- Worker distribution supports the operations registered by the worker protocol, not arbitrary remote JavaScript closures.
- Differential tests cover selected operations, not the complete NumPy/pandas API surface.
