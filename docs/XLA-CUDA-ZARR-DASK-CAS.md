# XLA/JIT, CUDA, Zarr codecs, distributed Dask, CAS

## Honest capabilities

| Goal | What ships in pure JS | Extension point |
|------|----------------------|-----------------|
| **XLA/JIT** | Tracing JIT (`jit`) that records ops and replays fused kernels | `registerXLABackend(fn)` for native XLA/MLIR |
| **CUDA** | Registry + WebGPU/CPU fallback | `registerCudaBackend({ matmul, axpy, ... })` N-API addon |
| **Zarr codecs** | raw, base64, zlib (CompressionStream), delta filter, pipelines | `registerCodec(name, {encode,decode})` |
| **Distributed Dask** | `DistributedScheduler` task graphs + partition map/gather | Works with existing HTTP/worker runtime |
| **CAS** | Rationals, symbols, diff, poly integrate, linear solve, Poly | Not a full SymPy |

Real NVIDIA CUDA and Google XLA **cannot** run inside pure JavaScript. The hooks above are how you plug native modules when you have them.

## JIT

```js
import { jit } from 'pymath/jit';
const f = jit((api, x, y) => api.add(api.mul(x, y), api.const([1, 1])));
await f([2, 3], [4, 5]); // [9, 16]
```

## CUDA

```js
import { registerCudaBackend, cudaMatmul, getCudaInfo } from 'pymath/cuda';
getCudaInfo(); // { cuda: false, backend: 'cpu'|'webgpu', note: '...' }
// registerCudaBackend({ isAvailable: () => true, matmul: ... });
```

## Zarr codecs

```js
import { encodePipeline, decodePipeline, DeltaFilter } from 'pymath/zarr-codecs';
const enc = await encodePipeline(data, { filters: ['delta'], compressor: 'bytes' });
```

## Distributed scheduler

```js
import { DistributedScheduler } from 'pymath/dask-distributed';
const s = new DistributedScheduler({ workers: 4 });
await s.get(dsk, 'result');
await s.mapPartitions(array, x => x * 2);
```

## CAS

```js
import { symbols, diff, integrate, solve, Poly } from 'pymath/sympy';
const [x] = symbols('x');
diff(x.pow(3), 'x');
integrate(x, 'x', 0, 1); // 0.5
solve(x.mul(2).add(-4), 'x'); // 2
```
