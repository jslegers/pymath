import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { jit, xla, registerXLABackend, clearXLABackends } from '../src/science/jit.js';
import { cuda, getCudaInfo, registerCudaBackend, clearCudaBackend, cudaMatmul } from '../src/science/cuda.js';
import { encodePipeline, decodePipeline, DeltaFilter, codecs } from '../src/science/zarr_codecs.js';
import { zarr, MemoryStore } from '../src/science/zarr.js';
import { DistributedScheduler } from '../src/science/dask_distributed.js';
import { symbols, diff, integrate, solve, Poly, Rational, verifyFloat } from '../src/science/sympy.js';

describe('JIT tracer', () => {
  it('traces api-style function', async () => {
    const f = jit((api, x, y) => api.add(api.mul(x, y), api.const([1, 1])));
    const out = await f([2, 3], [4, 5]);
    assert.deepEqual(Array.from(out), [9, 16]);
    assert.ok(f.lower());
  });
  it('xla backend hook', async () => {
    clearXLABackends();
    registerXLABackend(async () => [42]);
    const f = jit((api, x) => api.add(x, api.const(1)));
    const out = await f([1]);
    assert.deepEqual(out, [42]);
    clearXLABackends();
  });
});

describe('CUDA registry', () => {
  it('reports availability and falls back', async () => {
    clearCudaBackend();
    const info = getCudaInfo();
    assert.equal(info.cuda, false);
    assert.ok(['cpu', 'webgpu'].includes(info.backend));
    const C = await cudaMatmul([1, 0, 0, 1], [2, 3, 4, 5], 2, 2, 2);
    assert.deepEqual(Array.from(C), [2, 3, 4, 5]);
  });
  it('uses registered backend', async () => {
    registerCudaBackend({
      isAvailable: () => true,
      deviceCount: () => 1,
      matmul: (a, b, m, k, n) => new Float64Array(m * n).fill(7),
    });
    assert.equal(cuda.isCudaAvailable(), true);
    const C = await cudaMatmul([1, 2], [3, 4], 1, 2, 1);
    assert.equal(C[0], 7);
    clearCudaBackend();
  });
});

describe('Zarr codecs', () => {
  it('delta filter roundtrip', async () => {
    const data = Float64Array.from([1, 3, 6, 10]);
    const enc = DeltaFilter.encode(data);
    const dec = DeltaFilter.decode(enc);
    assert.deepEqual(Array.from(dec), [1, 3, 6, 10]);
  });
  it('pipeline raw', async () => {
    const data = [1, 2, 3, 4];
    const enc = await encodePipeline(data, { compressor: 'bytes' });
    const dec = await decodePipeline(enc, { compressor: 'bytes' });
    assert.deepEqual(Array.from(dec), data);
  });
  it('zarr with compressor metadata', () => {
    const z = zarr.create([4], { chunks: [2], compressor: 'bytes', filters: [] });
    z.fromArray([1, 2, 3, 4]);
    assert.deepEqual(Array.from(z.toArray()), [1, 2, 3, 4]);
  });
});

describe('distributed scheduler', () => {
  it('get and mapPartitions', async () => {
    const sched = new DistributedScheduler({ workers: 2 });
    const dsk = {
      a: 1,
      b: 2,
      c: () => 3,
      d: [((x, y) => x + y), 'a', 'b'],
    };
    assert.equal(await sched.get(dsk, 'd'), 3);
    const parts = await sched.mapPartitions([1, 2, 3, 4], (x) => x * 2, { partitions: 2 });
    const gathered = await sched.gather(parts);
    assert.deepEqual(Array.from(gathered), [2, 4, 6, 8]);
  });
});

describe('CAS extensions', () => {
  it('diff', () => {
    const [x] = symbols('x');
    const d = diff(x.pow(3).add(x.mul(2)), 'x');
    // 3x^2 + 2
    assert.ok(Math.abs(d.evalf({ x: 2 }) - 14) < 1e-9);
  });
  it('integrate poly', () => {
    const [x] = symbols('x');
    const I = integrate(x, 'x', 0, 1);
    assert.ok(Math.abs(I - 0.5) < 1e-9);
  });
  it('solve linear', () => {
    const [x] = symbols('x');
    // 2x - 4 = 0
    const eq = x.mul(2).add(-4);
    assert.equal(solve(eq, 'x'), 2);
  });
  it('solve 2x2', () => {
    const [x, y] = symbols('x y');
    // x + y - 3 = 0, x - y - 1 = 0
    const r = solve([x.add(y).add(-3), x.sub(y).add(-1)], ['x', 'y']);
    assert.ok(Math.abs(r[0] - 2) < 1e-9);
    assert.ok(Math.abs(r[1] - 1) < 1e-9);
  });
  it('Poly', () => {
    const [x] = symbols('x');
    const p = Poly(x.pow(2).add(x.mul(3)).add(2), 'x');
    assert.equal(p.degree, 2);
    assert.equal(p.eval(1), 6);
  });
});
