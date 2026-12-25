import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { stableHypot, dotF64, sumF64, saxpyF64, addF64, mulF64 } from '../src/science/accel/buffers.js';
import { matmulCpu, blockedGemm } from '../src/science/performance.js';
import { hypotBatch, matmulBatch, dotBatch, sumBatch, saxpyBatch, probeWasm } from '../src/wasm/backend.js';
import {
  acceleratedMatmul, acceleratedDot, acceleratedHypot, probeAccelerators, isWebGPUAvailable
} from '../src/science/accel/index.js';
import { webgpuAxpy, webgpuAdd, webgpuMul } from '../src/science/webgpu.js';

describe('shared numeric kernels', () => {
  it('hypot dot sum saxpy', () => {
    assert.equal(stableHypot([3, 4]), 5);
    assert.equal(dotF64([1, 2, 3], [4, 5, 6]), 32);
    assert.equal(sumF64([1, 2, 3]), 6);
    assert.deepEqual(Array.from(saxpyF64(2, [1, 1], [0, 1])), [2, 3]);
    assert.deepEqual(Array.from(addF64([1, 2], [3, 4])), [4, 6]);
    assert.deepEqual(Array.from(mulF64([2, 3], [4, 5])), [8, 15]);
  });
  it('matmulCpu', () => {
    const c = matmulCpu(Float64Array.from([1, 2, 3, 4]), Float64Array.from([1, 0, 0, 1]), 2, 2, 2);
    assert.deepEqual(Array.from(c), [1, 2, 3, 4]);
  });
});

describe('wasm backend fallbacks', () => {
  it('hypot matmul dot', async () => {
    assert.equal(await hypotBatch([3, 4]), 5);
    assert.equal(await dotBatch([1, 2], [3, 4]), 11);
    const m = await matmulBatch(Float64Array.from([2, 0, 0, 2]), Float64Array.from([1, 2, 3, 4]), 2, 2, 2);
    assert.deepEqual(Array.from(m), [2, 4, 6, 8]);
    const probe = await probeWasm();
    assert.equal(typeof probe.available, 'boolean');
  });
});

describe('unified accel', () => {
  it('probe and cpu matmul', async () => {
    const info = await probeAccelerators();
    assert.equal(info.cpu, true);
    assert.equal(typeof info.webgpu, 'boolean');
    const out = await acceleratedMatmul([1, 2, 3, 4], [0, 1, 1, 0], 2, 2, 2, { backend: 'cpu' });
    assert.deepEqual(Array.from(out), [2, 1, 4, 3]);
    assert.equal(await acceleratedDot([1, 1], [2, 3]), 5);
    assert.equal(await acceleratedHypot([6, 8]), 10);
  });
});

describe('webgpu cpu fallbacks', () => {
  it('axpy add mul without GPU', async () => {
    assert.deepEqual(Array.from(await webgpuAxpy(3, [1, 1], [1, 0], { fallback: true })), [4, 3]);
    assert.deepEqual(Array.from(await webgpuAdd([1, 2], [3, 4], { fallback: true })), [4, 6]);
    assert.deepEqual(Array.from(await webgpuMul([2, 3], [4, 5], { fallback: true })), [8, 15]);
  });
});
