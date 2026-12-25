# Acceleration API (CPU / WASM / WebGPU)

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/accel/index.js` (+ 4 related modules).

Unified accel facade, shared kernels, WebGPU device/pipeline cache, WASM loader.

## Module `src/science/accel/index.js`

Unified acceleration facade: routes work to WebGPU, WASM, or CPU. Never silently claims GPU/WASM success — errors surface unless fallback:true.

### Exports

- `accel`
- `acceleratedAdd`
- `acceleratedDot`
- `acceleratedHypot`
- `acceleratedMatmul`
- `acceleratedMul`
- `acceleratedSaxpy`
- `acceleratedSum`
- `blockedGemm`
- `chooseExecutionBackend`
- `clearWebGPUCache`
- `dotF64`
- `getAccelerationInfo`
- `isWebGPUAvailable`
- `matmulCpu`
- `memoryPool`
- `probeAccelerators`
- `registerAccelerationBackend`
- `selectBackend`
- `stableHypot`
- `sumF64`

### Documented symbols (from JSDoc)

#### `acceleratedMatmul`

Unified acceleration facade: routes work to WebGPU, WASM, or CPU. Never silently claims GPU/WASM success — errors surface unless fallback:true. / import { chooseExecutionBackend, selectBackend } from '../../runtime/adaptive.js'; import { asContiguousF64, assertMatmulBuffers, stableHypot, dotF64, sumF64, saxpyF64, addF64, mulF64 } from './buffers.js'; import { matmulCpu, blockedGemm, getAccelerationInfo, registerAccelerationBackend, memoryPool } from '../performance.js'; import * as wasm from '../../wasm/backend.js'; import { isWebGPUAvailable, createWebGPUDevice, webgpuMatmul, webgpuAxpy, webgpuAdd, webgpuMul, clearWebGPUCache } from '../webgpu.js'; export { chooseExecutionBackend, selectBackend, matmulCpu, blockedGemm, getAccelerationInfo, registerAccelerationBackend, memoryPool, stableHypot, dotF64, sumF64, isWebGPUAvailable, clearWebGPUCache, }; export async function probeAccelerators() { const wasmInfo = await wasm.probeWasm(); return { webgpu: isWebGPUAvailable(), wasm: wasmInfo.available, wasmExports: wasmInfo.exports, cpu: true, acceleration: getAccelerationInfo(), }; } /** Adaptive matmul: prefer explicit backend, else size-based policy, else CPU.

**Parameters**

- `@param {'auto'|'cpu'|'wasm'|'gpu'} backend`

## Module `src/science/accel/buffers.js`

Shared typed-array helpers for WebGPU / WASM / CPU paths. Keeps conversion and shape checks in one place to avoid duplicated copies.

### Exports

- `addF64`
- `asContiguousF32`
- `asContiguousF64`
- `assertDims`
- `assertMatmulBuffers`
- `dotF64`
- `mulF64`
- `saxpyF64`
- `stableHypot`
- `sumF64`
- `toF32`
- `toF64`

### Documented symbols (from JSDoc)

#### `toF64`

Shared typed-array helpers for WebGPU / WASM / CPU paths. Keeps conversion and shape checks in one place to avoid duplicated copies.

#### `asContiguousF64`

Prefer zero-copy when already the right typed array; otherwise copy once.

#### `stableHypot`

Stable hypot over a 1-D numeric view (shared by WASM fallback and CPU).

## Module `src/science/webgpu.js`

Optional WebGPU compute backend. Uses WGSL f32 kernels and never silently claims GPU execution.

### Exports

- `clearWebGPUCache`
- `createGPUResidentBuffer`
- `createWebGPUDevice`
- `isWebGPUAvailable`
- `tuneWebGPUGemm`
- `webgpuAdd`
- `webgpuAxpy`
- `webgpuFFT`
- `webgpuFFTOptimized`
- `webgpuFactorize`
- `webgpuGemm`
- `webgpuMatmul`
- `webgpuMul`

### Documented symbols (from JSDoc)

#### `webgpuAxpy`

Optional WebGPU compute backend. Uses WGSL f32 kernels and never silently claims GPU execution. */ import { toF32, asContiguousF32, assertMatmulBuffers } from './accel/buffers.js'; import { matmulCpu } from './performance.js'; // WebGPU enums are not defined in Node without the GPU runtime — use numeric constants. const GPUShaderStage = globalThis.GPUShaderStage ?? { COMPUTE: 0x4 }; const GPUBufferUsage = globalThis.GPUBufferUsage ?? { MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008, INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080, INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200 }; const GPUMapMode = globalThis.GPUMapMode ?? { READ: 0x0001, WRITE: 0x0002 }; // ---- Device & pipeline cache (avoids re-requesting adapters / recompiling shaders) ---- let _cachedDeviceBundle = null; const _pipelineCache = new Map(); // key -> { pipeline, bindGroupLayout, ... } export async function createWebGPUDevice({ powerPreference = 'high-performance', forceNew = false } = {}) { if (!forceNew && _cachedDeviceBundle?.device) return _cachedDeviceBundle; if (!globalThis.navigator?.gpu) throw new Error('WebGPU is not available in this environment'); const adapter = await navigator.gpu.requestAdapter({ powerPreference }); if (!adapter) throw new Error('No compatible WebGPU adapter found'); const device = await adapter.requestDevice(); device.lost.then(() => { if (_cachedDeviceBundle?.device === device) _cachedDeviceBundle = null; _pipelineCache.clear(); }); _cachedDeviceBundle = Object.freeze({ adapter, device, destroy: () => { device.destroy(); _cachedDeviceBundle = null; _pipelineCache.clear(); } }); return _cachedDeviceBundle; } export function clearWebGPUCache() { if (_cachedDeviceBundle?.device) { try { _cachedDeviceBundle.device.destroy(); } catch { /* ignore */ } } _cachedDeviceBundle = null; _pipelineCache.clear(); } export function isWebGPUAvailable() { return Boolean(globalThis.navigator?.gpu); } async function getPipeline(device, key, wgsl, layoutEntries) { const cacheKey = key; if (_pipelineCache.has(cacheKey)) return _pipelineCache.get(cacheKey); const module = device.createShaderModule({ code: wgsl }); const bindGroupLayout = device.createBindGroupLayout({ entries: layoutEntries }); const pipeline = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }), compute: { module, entryPoint: 'main' }, }); const entry = { pipeline, bindGroupLayout, module }; _pipelineCache.set(cacheKey, entry); return entry; } function storageBuffer(device, dataF32, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) { const buf = device.createBuffer({ size: Math.max(4, dataF32.byteLength), usage }); device.queue.writeBuffer(buf, 0, dataF32); return buf; } function emptyStorage(device, bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC) { return device.createBuffer({ size: Math.max(4, bytes), usage }); } async function readbackF32(device, src, bytes) { const staging = device.createBuffer({ size: Math.max(4, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(src, 0, staging, 0, bytes); device.queue.submit([encoder.finish()]); await staging.mapAsync(GPUMapMode.READ); const out = new Float32Array(staging.getMappedRange().slice(0)); staging.unmap(); staging.destroy(); return out; } const WGSL_AXPY = ` fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let i = gid.x; if (i >= arrayLength(&Out)) { return; } Out[i] = alpha * X[i] + Y[i]; }`; const WGSL_ADD = ` fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let i = gid.x; if (i >= arrayLength(&Out)) { return; } Out[i] = X[i] + Y[i]; }`; const WGSL_MUL = ` fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let i = gid.x; if (i >= arrayLength(&Out)) { return; } Out[i] = X[i] * Y[i]; }`; const layout2in1out = [ { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }, ]; const layout2in1outAlpha = [ ...layout2in1out, { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, ]; /** Element-wise alpha*x + y on GPU (f32). Falls back to CPU Float64 if WebGPU unavailable when fallback:true.

#### `createGPUResidentBuffer`

Allocate a reusable GPU-resident buffer. Reusing this handle between kernels avoids repeated CPU readback/re-upload; WebGPU does not expose a generally zero-copy mapping from ordinary JavaScript typed arrays into device-local memory.

#### `webgpuFFT`

GPU DFT/FFT-compatible transform (O(n^2) direct DFT; useful as a correctness/reference GPU path).

#### `webgpuFFTOptimized`

O(n log n) radix-2 GPU FFT. Requires a power-of-two input length.

#### `webgpuGemm`

Explicit GPU GEMM entry point; currently uses the WebGPU compute matrix kernel.

#### `webgpuFactorize`

Correctness-first GPU factorization prototype. LU uses partial pivoting (P*A=L*U), QR uses modified Gram-Schmidt, and Cholesky requires symmetric positive-definite input. The current WGSL kernel is single-invocation and is not a high-throughput solver yet.

#### `tuneWebGPUGemm`

Benchmark supported GEMM tile configurations on the supplied WebGPU device. Returns measurements and the fastest valid configuration; it does not persist a cache.

## Module `src/wasm/backend.js`

Optional Rust/WASM loader with typed-array fast paths and JS fallbacks. CPU fallbacks share implementations from science/accel and performance.

### Exports

- `addBatch`
- `dotBatch`
- `hypotBatch`
- `isWasmAvailable`
- `loadWasm`
- `matmulBatch`
- `mulBatch`
- `polynomialBatch`
- `probeWasm`
- `saxpyBatch`
- `sumBatch`
- `wasmBackend`

## Module `src/science/performance.js`

Optional acceleration hooks. Core remains dependency-free and always has a JS fallback.

### Exports

- `LazyArray`
- `acceleratedGemm`
- `blockedGemm`
- `clearAccelerationBackends`
- `distributedGroupBy`
- `distributedMap`
- `getAccelerationInfo`
- `matmulCpu`
- `memoryPool`
- `parallelMap`
- `registerAccelerationBackend`
- `registerWasmKernels`
- `runKernel`

### Documented symbols (from JSDoc)

#### `blockedGemm`

Optional acceleration hooks. Core remains dependency-free and always has a JS fallback. */ let blasBackend=null,simdBackend=null; export function registerAccelerationBackend({blas=null,simd=null}={}){if(blas!==null&&typeof blas!=='function')throw new TypeError('blas must be a function');if(simd!==null&&typeof simd!=='function')throw new TypeError('simd must be a function');blasBackend=blas;simdBackend=simd;return getAccelerationInfo();} export function clearAccelerationBackends(){blasBackend=null;simdBackend=null;} export function acceleratedGemm(args){const backend=blasBackend??simdBackend;if(!backend)return null;const result=backend({...args,a:args.a,b:args.b});if(result&&typeof result.then==='function')throw new TypeError('acceleration backend must be synchronous');if(result==null)return null;return result instanceof Float64Array?result:Float64Array.from(result);} /** Cache-blocked Float64 GEMM fallback for large row-major matrices.

#### `registerWasmKernels`

Reusable typed-array pool. Call release(buffer) when ownership ends. */ const pools = new Map(); export const memoryPool = Object.freeze({ acquire(Type, length) { if(typeof Type!=='function'||!Number.isInteger(length)||length<0)throw new TypeError('acquire expects a typed-array constructor and non-negative length');const key=`${Type.name}:${length}`,bucket=pools.get(key);return bucket?.pop()??new Type(length); }, release(view) { if(!ArrayBuffer.isView(view)||view instanceof DataView)throw new TypeError('release expects a typed array');const key=`${view.constructor.name}:${view.length}`;if(!pools.has(key))pools.set(key,[]);const bucket=pools.get(key);if(bucket.length<16){view.fill(0);bucket.push(view);} }, clear(){pools.clear();}, stats(){let buffers=0,bytes=0;for(const bucket of pools.values())for(const view of bucket){buffers++;bytes+=view.byteLength;}return Object.freeze({buffers,bytes,buckets:pools.size});} }); /** Register optional WASM/SIMD kernels; unsupported kernels transparently fall back to JS.

#### `parallelMap`

Chunked parallel map using workers when supplied, with deterministic local fallback.

#### `distributedMap`

Dispatch serializable operations to a browser WorkerPool or NodeWorkerPool.

#### `LazyArray`

Small deferred computation graph. Operations run once, on evaluate().

#### `distributedGroupBy`

Distributed groupby using worker-side partial aggregation and deterministic coordinator merge.

#### `matmulCpu`

Shared CPU matmul used by WASM/WebGPU fallbacks (row-major, Float64).

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
