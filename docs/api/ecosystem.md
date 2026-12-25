# Ecosystem layers (JAX/CuPy, xarray, Zarr, Dask, SymPy)

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/device_array.js` (+ 8 related modules).

Device placement, labeled arrays, chunk stores, lazy graphs, tracing JIT, CUDA registry, CAS helpers. See also XLA-CUDA-ZARR-DASK-CAS guide.

## Module `src/science/device_array.js`

JAX / CuPy–inspired device array semantics for pymath. Arrays carry an explicit device ('cpu' | 'gpu') and optionally stay resident on WebGPU buffers. Operations prefer the array's device; GPU paths use the existing WebGPU backend and fall back to CPU with a clear device change. This is not a full JAX tracer or CuPy CUDA binding — it models placement, device_put/get, and a subset of array ops with the same mental model.

### Exports

- `DeviceArray`
- `asarray_device`
- `cupy`
- `deviceAdd`
- `deviceDiv`
- `deviceMatmul`
- `deviceMul`
- `deviceSub`
- `device_get`
- `device_put`
- `devices`
- `grad`
- `jax`
- `ones_device`
- `vmap`
- `zeros_device`

### Documented symbols (from JSDoc)

#### `DeviceArray`

JAX / CuPy–inspired device array semantics for pymath. Arrays carry an explicit device ('cpu' | 'gpu') and optionally stay resident on WebGPU buffers. Operations prefer the array's device; GPU paths use the existing WebGPU backend and fall back to CPU with a clear device change. This is not a full JAX tracer or CuPy CUDA binding — it models placement, device_put/get, and a subset of array ops with the same mental model. / import { NDArray, array as npArray, asarray, zeros, ones, add, subtract, multiply, divide, matmul as npMatmul, sum as npSum, mean as npMean } from './ndarray.js'; import { isWebGPUAvailable, createWebGPUDevice, webgpuMatmul, webgpuAdd, webgpuMul, webgpuAxpy } from './webgpu.js'; import { asContiguousF32, asContiguousF64 } from './accel/buffers.js'; const DEVICES = new Set(['cpu', 'gpu']); function normalizeDevice(d) { if (d == null || d === 'cpu') return 'cpu'; if (d === 'gpu' || d === 'cuda' || d === 'cuda:0' || d === 'gpu:0') return 'gpu'; if (typeof d === 'string' && d.startsWith('gpu')) return 'gpu'; throw new TypeError(`unsupported device: ${d}`); } export function devices() { return Object.freeze({ cpu: true, gpu: isWebGPUAvailable(), list: isWebGPUAvailable() ? ['cpu', 'gpu'] : ['cpu'], }); } /** Device-aware array wrapper. data: NDArray | TypedArray | nested array

#### `asarray_device`

Copy to host (CPU) NDArray / plain data. */ async device_get() { if (this.device === 'cpu' || !this._gpuBuffer) { return this.toNDArray(); } // Resident GPU buffer path is best-effort; without a real mapping API we return CPU copy return this.toNDArray(); } /** Place on device. */ async device_put(device = 'gpu') { const target = normalizeDevice(device); if (target === 'cpu') { return new DeviceArray(this.toNDArray(), { device: 'cpu', dtype: this.dtype }); } if (!isWebGPUAvailable()) { return new DeviceArray(this.toNDArray(), { device: 'cpu', dtype: this.dtype }); } return new DeviceArray(this.toNDArray(), { device: 'gpu', dtype: this.dtype }); } async to(device) { return this.device_put(device); } reshape(...shape) { const nd = this.toNDArray(); const flat = Array.from(nd.data ?? nd); const size = shape.reduce((a, b) => a * b, 1); if (size !== flat.length) throw new RangeError('reshape size mismatch'); return new DeviceArray(asarray(flat).reshape?.(shape) ?? { data: flat, shape }, { device: this.device, dtype: this.dtype }); } } export function device_put(x, device = 'gpu') { if (x instanceof DeviceArray) return x.device_put(device); return new DeviceArray(x, { device: normalizeDevice(device) }).device_put(device); } export async function device_get(x) { if (x instanceof DeviceArray) return x.device_get(); return asarray(x); } function binaryOp(opCpu, opGpuName) { return async function (a, b) { const A = a instanceof DeviceArray ? a : new DeviceArray(a, { device: 'cpu' }); const B = b instanceof DeviceArray ? b : new DeviceArray(b, { device: 'cpu' }); const preferGpu = A.device === 'gpu' && B.device === 'gpu' && isWebGPUAvailable(); if (preferGpu && opGpuName === 'add') { try { const out = await webgpuAdd(A.data, B.data, { fallback: false }); return new DeviceArray(out, { device: 'gpu' }); } catch { /* fall through */ } } if (preferGpu && opGpuName === 'mul') { try { const out = await webgpuMul(A.data, B.data, { fallback: false }); return new DeviceArray(out, { device: 'gpu' }); } catch { /* fall through */ } } const na = A.toNDArray(); const nb = B.toNDArray(); const result = opCpu(na, nb); return new DeviceArray(result, { device: preferGpu ? 'gpu' : 'cpu' }); }; } export const deviceAdd = binaryOp((a, b) => add(a, b), 'add'); export const deviceMul = binaryOp((a, b) => multiply(a, b), 'mul'); export const deviceSub = binaryOp((a, b) => subtract(a, b), 'sub'); export const deviceDiv = binaryOp((a, b) => divide(a, b), 'div'); export async function deviceMatmul(a, b) { const A = a instanceof DeviceArray ? a : new DeviceArray(a); const B = b instanceof DeviceArray ? b : new DeviceArray(b); const da = A.toNDArray(); const db = B.toNDArray(); const shapeA = da.shape ?? [da.data?.length ?? 0]; const shapeB = db.shape ?? [db.data?.length ?? 0]; if (A.device === 'gpu' && B.device === 'gpu' && isWebGPUAvailable() && shapeA.length === 2 && shapeB.length === 2) { try { const [m, k] = shapeA; const n = shapeB[1]; const out = await webgpuMatmul(asContiguousF32(da.data), asContiguousF32(db.data), m, k, n); return new DeviceArray(out, { device: 'gpu' }); } catch { /* fall through */ } } return new DeviceArray(npMatmul(da, db), { device: 'cpu' }); } /** CuPy-style xp namespace: cupy.asarray / jax.numpy-like helpers.

#### `grad`

Minimal jax.grad-style finite-difference gradient for scalar functions of 1-D arrays.

#### `vmap`

jax.vmap over the leading axis (serial implementation).

## Module `src/science/xarray.js`

xarray-inspired labeled N-D arrays for pymath. DataArray holds values + dimension names + optional coordinate labels.

### Exports

- `DataArray`
- `DataArray_from`
- `xarray`

## Module `src/science/zarr.js`

Zarr-inspired chunked array store for pymath (in-memory / Map-backed). Supports create, get/set chunk, and simple toArray assembly. Not a full Zarr V2/V3 codec pipeline — focuses on chunk layout semantics.

### Exports

- `MemoryStore`
- `ZarrArray`
- `create`
- `open_array`
- `zarr`

## Module `src/science/zarr_codecs.js`

Zarr-style codecs for pymath. - JSON (store metadata) - Raw / no-op - zlib via CompressionStream / DecompressionStream when available - Pure-JS store of bytes as base64 for portability - Delta filter + fixed-scale-offset style filter Full Blosc/Zstd C-bindings are not embedded; registerCodec() allows natives.

### Exports

- `Base64Codec`
- `DeltaFilter`
- `JsonCodec`
- `RawCodec`
- `ZlibCodec`
- `codecs`
- `decodePipeline`
- `encodePipeline`
- `getCodec`
- `registerCodec`

### Documented symbols (from JSDoc)

#### `DeltaFilter`

Zarr-style codecs for pymath. - JSON (store metadata) - Raw / no-op - zlib via CompressionStream / DecompressionStream when available - Pure-JS store of bytes as base64 for portability - Delta filter + fixed-scale-offset style filter Full Blosc/Zstd C-bindings are not embedded; registerCodec() allows natives. / const customCodecs = new Map(); export function registerCodec(name, codec) { if (!codec?.encode || !codec?.decode) throw new TypeError('codec needs encode/decode'); customCodecs.set(name, codec); } export function getCodec(name) { if (customCodecs.has(name)) return customCodecs.get(name); if (name === 'bytes' || name === 'raw' || name == null) return RawCodec; if (name === 'zlib' || name === 'gzip') return ZlibCodec; if (name === 'delta') return DeltaFilter; if (name === 'base64') return Base64Codec; if (name === 'json') return JsonCodec; throw new Error(`unknown codec: ${name}`); } export const RawCodec = { id: 'bytes', encode: (buf) => buf instanceof Uint8Array ? buf : new Uint8Array(buf), decode: (buf) => buf instanceof Uint8Array ? buf : new Uint8Array(buf), }; export const Base64Codec = { id: 'base64', encode(buf) { const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf); if (typeof Buffer !== 'undefined') return Buffer.from(u8).toString('base64'); let s = ''; for (let i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]); return btoa(s); }, decode(str) { if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(str, 'base64')); const s = atob(str); const u8 = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i); return u8; }, }; export const JsonCodec = { id: 'json', encode: (obj) => new TextEncoder().encode(JSON.stringify(obj)), decode: (buf) => JSON.parse(new TextDecoder().decode(buf)), }; /** Delta filter (not a compressor) — adjacent differences for numeric arrays.

#### `encodePipeline`

Pipeline: filters then compressor.

## Module `src/science/dask.js`

Dask-inspired lazy / chunked array graphs for pymath. Tasks are pure functions over chunk values; compute() materializes.

### Exports

- `Array`
- `Delayed`
- `compute`
- `dask`
- `delayed`
- `from_array`

### Documented symbols (from JSDoc)

#### `Array`

Dask-inspired lazy / chunked array graphs for pymath. Tasks are pure functions over chunk values; compute() materializes. / import { ZarrArray, MemoryStore } from './zarr.js'; let taskId = 0; function tid(prefix = 't') { return `${prefix}${++taskId}`; } export class Delayed { constructor(key, dsk) { this.key = key; this.dsk = dsk; } compute() { return compute(this.dsk, this.key); } } export function delayed(fn, ...args) { const key = tid('delayed'); const dsk = { [key]: () => fn(...args.map((a) => (a instanceof Delayed ? a.compute() : a))) }; // merge child graphs for (const a of args) { if (a instanceof Delayed) Object.assign(dsk, a.dsk); } return new Delayed(key, dsk); } export function compute(dsk, key) { const cache = new Map(); function run(k) { if (cache.has(k)) return cache.get(k); const node = dsk[k]; if (typeof node === 'function') { const v = node(); cache.set(k, v); return v; } if (globalThis.Array.isArray(node)) { const [fn, ...args] = node; const v = fn(...args.map((a) => (typeof a === 'string' && dsk[a] !== undefined ? run(a) : a))); cache.set(k, v); return v; } cache.set(k, node); return node; } return run(key); } /** Chunked array with a task graph. Chunks are stored under keys.

## Module `src/science/dask_distributed.js`

Distributed Dask-style scheduler for pymath. Uses Node worker_threads when available, otherwise runs in-process. Integrates with existing distributed-runtime partition executors.

### Exports

- `DistributedScheduler`
- `distributed`
- `get`

### Documented symbols (from JSDoc)

#### `DistributedScheduler`

Distributed Dask-style scheduler for pymath. Uses Node worker_threads when available, otherwise runs in-process. Integrates with existing distributed-runtime partition executors. / import { Worker } from 'node:worker_threads'; import { compute as localCompute } from './dask.js'; function hasWorkers() { try { return typeof Worker === 'function'; } catch { return false; } } /** Scheduler: submits independent task keys to a pool of workers.

## Module `src/science/sympy.js`

Lightweight symbolic expressions for exact-vs-floating verification. Not a full SymPy CAS — supports rationals, symbols, +, -, *, /, ** and numerical eval / exact equality checks against floating results.

### Exports

- `Expr`
- `Poly`
- `Rational`
- `Symbol`
- `diff`
- `integrate`
- `simplify`
- `solve`
- `symbols`
- `sympy`
- `sympyEx`
- `verifyFloat`

### Documented symbols (from JSDoc)

#### `verifyFloat`

Lightweight symbolic expressions for exact-vs-floating verification. Not a full SymPy CAS — supports rationals, symbols, +, -, *, /, ** and numerical eval / exact equality checks against floating results. / function gcd(a, b) { a = Math.abs(a); b = Math.abs(b); while (b) { const t = b; b = a % b; a = t; } return a || 1; } export class Rational { constructor(n, d = 1) { if (d === 0) throw new RangeError('division by zero'); if (d < 0) { n = -n; d = -d; } const g = gcd(n, d); this.n = n / g; this.d = d / g; } static from(x) { if (x instanceof Rational) return x; if (Number.isInteger(x)) return new Rational(x, 1); // approximate float as rational via continued fraction (bounded) return floatToRational(Number(x)); } add(o) { const r = Rational.from(o); return new Rational(this.n * r.d + r.n * this.d, this.d * r.d); } sub(o) { const r = Rational.from(o); return new Rational(this.n * r.d - r.n * this.d, this.d * r.d); } mul(o) { const r = Rational.from(o); return new Rational(this.n * r.n, this.d * r.d); } div(o) { const r = Rational.from(o); return new Rational(this.n * r.d, this.d * r.n); } pow(k) { if (!Number.isInteger(k)) throw new TypeError('integer powers only'); if (k === 0) return new Rational(1, 1); if (k > 0) return new Rational(this.n ** k, this.d ** k); return new Rational(this.d ** -k, this.n ** -k); } neg() { return new Rational(-this.n, this.d); } evalf() { return this.n / this.d; } equals(o) { const r = Rational.from(o); return this.n === r.n && this.d === r.d; } toString() { return this.d === 1 ? String(this.n) : `${this.n}/${this.d}`; } } function floatToRational(x, maxDen = 1e6) { if (!Number.isFinite(x)) throw new RangeError('non-finite'); const sign = x < 0 ? -1 : 1; x = Math.abs(x); let a0 = Math.floor(x); if (Math.abs(x - a0) < 1e-12) return new Rational(sign * a0, 1); let p0 = 1, q0 = 0, p1 = a0, q1 = 1; let frac = x - a0; for (let i = 0; i < 20; i++) { if (frac < 1e-15) break; frac = 1 / frac; const ai = Math.floor(frac); const p = ai * p1 + p0; const q = ai * q1 + q0; if (q > maxDen) break; p0 = p1; q0 = q1; p1 = p; q1 = q; frac = frac - ai; if (Math.abs(x - p1 / q1) < 1e-12) break; } return new Rational(sign * p1, q1); } export class Symbol { constructor(name) { this.name = name; } toString() { return this.name; } } export class Expr { constructor(op, args) { this.op = op; // 'add'|'mul'|'pow'|'neg'|'sym'|'rat'|'num' this.args = args; } static sym(name) { return new Expr('sym', [new Symbol(name)]); } static num(n) { if (typeof n === 'number' && !Number.isInteger(n)) { return new Expr('rat', [Rational.from(n)]); } return new Expr('rat', [Rational.from(n)]); } add(o) { return new Expr('add', [this, asExpr(o)]); } sub(o) { return this.add(asExpr(o).neg()); } mul(o) { return new Expr('mul', [this, asExpr(o)]); } div(o) { return this.mul(new Expr('pow', [asExpr(o), Expr.num(-1)])); } pow(k) { return new Expr('pow', [this, asExpr(k)]); } neg() { return new Expr('neg', [this]); } /** Substitute symbols and evaluate numerically or exactly. */ subs(map = {}) { return evalExpr(this, map, true); } evalf(map = {}) { return evalExpr(this, map, false); } /** Expand simple products of sums (limited). */ expand() { return expandExpr(this); } equals(other) { const a = this.expand().subs({}); const b = asExpr(other).expand().subs({}); if (a instanceof Rational && b instanceof Rational) return a.equals(b); return String(a) === String(b); } toString() { return exprToString(this); } } function asExpr(o) { if (o instanceof Expr) return o; if (o instanceof Symbol) return new Expr('sym', [o]); if (o instanceof Rational) return new Expr('rat', [o]); return Expr.num(o); } function evalExpr(e, map, exact) { if (!(e instanceof Expr)) return e; switch (e.op) { case 'sym': { const name = e.args[0].name; if (Object.prototype.hasOwnProperty.call(map, name)) { const v = map[name]; return exact ? Rational.from(v) : Number(v); } return e; } case 'rat': return exact ? e.args[0] : e.args[0].evalf(); case 'neg': { const v = evalExpr(e.args[0], map, exact); if (v instanceof Rational) return v.neg(); if (v instanceof Expr) return v.neg(); return -v; } case 'add': { const a = evalExpr(e.args[0], map, exact); const b = evalExpr(e.args[1], map, exact); if (a instanceof Rational && b instanceof Rational) return a.add(b); if (typeof a === 'number' && typeof b === 'number') return a + b; return asExpr(a).add(b); } case 'mul': { const a = evalExpr(e.args[0], map, exact); const b = evalExpr(e.args[1], map, exact); if (a instanceof Rational && b instanceof Rational) return a.mul(b); if (typeof a === 'number' && typeof b === 'number') return a * b; return asExpr(a).mul(b); } case 'pow': { const a = evalExpr(e.args[0], map, exact); const b = evalExpr(e.args[1], map, exact); if (a instanceof Rational && typeof b === 'number' && Number.isInteger(b)) return a.pow(b); if (a instanceof Rational && b instanceof Rational && b.d === 1) return a.pow(b.n); if (typeof a === 'number' && typeof b === 'number') return a ** b; return asExpr(a).pow(b); } default: return e; } } function expandExpr(e) { if (!(e instanceof Expr)) return e; if (e.op === 'mul') { const a = expandExpr(e.args[0]); const b = expandExpr(e.args[1]); if (a instanceof Expr && a.op === 'add') { return expandExpr(a.args[0].mul(b).add(a.args[1].mul(b))); } if (b instanceof Expr && b.op === 'add') { return expandExpr(a.mul(b.args[0]).add(a.mul(b.args[1]))); } } if (e.op === 'add') { return expandExpr(e.args[0]).add(expandExpr(e.args[1])); } return e; } function exprToString(e) { if (!(e instanceof Expr)) return String(e); switch (e.op) { case 'sym': return e.args[0].name; case 'rat': return e.args[0].toString(); case 'neg': return `-(${exprToString(e.args[0])})`; case 'add': return `(${exprToString(e.args[0])} + ${exprToString(e.args[1])})`; case 'mul': return `(${exprToString(e.args[0])} * ${exprToString(e.args[1])})`; case 'pow': return `(${exprToString(e.args[0])} ** ${exprToString(e.args[1])})`; default: return '?'; } } export function symbols(...names) { if (names.length === 1 && typeof names[0] === 'string' && names[0].includes(' ')) { return names[0].trim().split(/\s+/).map((n) => Expr.sym(n)); } return names.map((n) => Expr.sym(n)); } export function simplify(e) { return asExpr(e).expand().subs({}); } /** Compare floating result to exact symbolic expression.

**Returns:** `@returns {{ ok: boolean, exact: number, approx: number, absErr: number, relErr: number }}`

#### `diff`

Differentiate expr w.r.t. symbol name.

#### `integrate`

Integrate polynomial expressions in one symbol (definite optional).

#### `solve`

Represent expr as Map degree -> coefficient number for symbol. */ function asPoly(e, sym) { const expanded = asExpr(e).expand(); const coeffs = new Map(); // degree -> number function addTerm(degree, coef) { coeffs.set(degree, (coeffs.get(degree) || 0) + coef); } function walk(node, coefMul = 1, degAdd = 0) { if (!(node instanceof Expr)) { addTerm(degAdd, coefMul * Number(node)); return; } switch (node.op) { case 'rat': addTerm(degAdd, coefMul * node.args[0].evalf()); return; case 'sym': if (node.args[0].name === sym) addTerm(degAdd + 1, coefMul); else throw new Error('poly: unexpected symbol ' + node.args[0].name); return; case 'neg': walk(node.args[0], -coefMul, degAdd); return; case 'add': walk(node.args[0], coefMul, degAdd); walk(node.args[1], coefMul, degAdd); return; case 'mul': { // distribute only simple cases const a = node.args[0], b = node.args[1]; if (a.op === 'rat' || a.op === 'num') { walk(b, coefMul * evalExpr(a, {}, false), degAdd); } else if (b.op === 'rat') { walk(a, coefMul * evalExpr(b, {}, false), degAdd); } else if (a.op === 'sym' && a.args[0].name === sym) { walk(b, coefMul, degAdd + 1); } else if (b.op === 'sym' && b.args[0].name === sym) { walk(a, coefMul, degAdd + 1); } else if (a.op === 'pow' && a.args[0].op === 'sym' && a.args[0].args[0].name === sym) { const d = evalExpr(a.args[1], {}, false); walk(b, coefMul, degAdd + d); } else if (b.op === 'pow' && b.args[0].op === 'sym' && b.args[0].args[0].name === sym) { const d = evalExpr(b.args[1], {}, false); walk(a, coefMul, degAdd + d); } else { throw new Error('poly: complex product'); } return; } case 'pow': { if (node.args[0].op === 'sym' && node.args[0].args[0].name === sym) { const d = evalExpr(node.args[1], {}, false); if (!Number.isInteger(d) || d < 0) throw new Error('poly: bad degree'); addTerm(degAdd + d, coefMul); return; } throw new Error('poly: power of non-symbol'); } default: throw new Error('poly: unsupported'); } } walk(expanded); return coeffs; } /** Solve a linear equation expr = 0 for sym, or system of linear eqs. solve(expr, x) or solve([eq1, eq2], [x, y])

## Module `src/science/jit.js`

Tracing JIT for device/numpy-style functions. Records a flat list of primitive ops on the first call, then replays a fused interpretation on later calls. This is NOT Google XLA — there is no HLO, LLVM, or MLIR lowering. It is a portable jax.jit-like API that: - traces pure functions over numeric arrays - constant-folds scalar literals - fuses elementwise chains - optionally dispatches matmul to WebGPU / WASM / CPU via accel For true XLA, register an external compiler with registerXLABackend().

### Exports

- `clearXLABackends`
- `jit`
- `registerXLABackend`
- `trace`
- `xla`

### Documented symbols (from JSDoc)

#### `registerXLABackend`

Tracing JIT for device/numpy-style functions. Records a flat list of primitive ops on the first call, then replays a fused interpretation on later calls. This is NOT Google XLA — there is no HLO, LLVM, or MLIR lowering. It is a portable jax.jit-like API that: - traces pure functions over numeric arrays - constant-folds scalar literals - fuses elementwise chains - optionally dispatches matmul to WebGPU / WASM / CPU via accel For true XLA, register an external compiler with registerXLABackend(). / import { acceleratedMatmul } from './accel/index.js'; import { asContiguousF64 } from './accel/buffers.js'; const xlaBackends = []; /** Register an external XLA-like compiler: async (graph, args) => results

#### `trace`

Tracer proxy that records ops. */ function makeTracer(id, graph) { const handler = { get(target, prop) { if (prop === '__trace_id') return id; if (prop === '__is_tracer') return true; if (prop === 'data' || prop === 'value') return target.value; if (prop === 'then') return undefined; // not a thenable if (prop === Symbol.toPrimitive) return () => NaN; if (prop === 'toString') return () => `Traced(${id})`; return undefined; }, }; return new Proxy({ value: null, id }, handler); } function isTracer(x) { return x && typeof x === 'object' && x.__is_tracer === true; } /** Trace `fn` into a graph. Args should be numeric arrays on the first call.

#### `jit`

jax.jit-like decorator. Usage: const f = jit((api, x, y) => api.add(api.mul(x, y), api.const(1))); await f([1,2], [3,4]); Or opaque concrete mode when the function doesn't use the api tracer: const g = jit(x => x.map(v => v * 2));

## Module `src/science/cuda.js`

CUDA backend registry for pymath. Pure JavaScript cannot drive NVIDIA CUDA. This module provides: 1. A registration API for native addons / N-API modules that expose CUDA 2. Capability probes 3. Automatic fall-through to WebGPU (when available) or CPU Example native addon shape: { isAvailable: () => boolean, deviceCount: () => number, matmul: (a, b, m, k, n) => Float64Array, axpy: (alpha, x, y) => Float64Array, toDevice: (host) => handle, toHost: (handle) => Float64Array, }

### Exports

- `clearCudaBackend`
- `cuda`
- `cudaAdd`
- `cudaAxpy`
- `cudaMatmul`
- `cudaMul`
- `getCudaInfo`
- `isCudaAvailable`
- `registerCudaBackend`

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
