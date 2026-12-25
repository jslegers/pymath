/**
 * Unified acceleration facade: routes work to WebGPU, WASM, or CPU.
 * Never silently claims GPU/WASM success — errors surface unless fallback:true.
 */
import { chooseExecutionBackend, selectBackend } from '../../runtime/adaptive.js';
import { asContiguousF64, assertMatmulBuffers, stableHypot, dotF64, sumF64, saxpyF64, addF64, mulF64 } from './buffers.js';
import { matmulCpu, blockedGemm, getAccelerationInfo, registerAccelerationBackend, memoryPool } from '../performance.js';
import * as wasm from '../../wasm/backend.js';
import { isWebGPUAvailable, createWebGPUDevice, webgpuMatmul, webgpuAxpy, webgpuAdd, webgpuMul, clearWebGPUCache } from '../webgpu.js';

export {
  chooseExecutionBackend,
  selectBackend,
  matmulCpu,
  blockedGemm,
  getAccelerationInfo,
  registerAccelerationBackend,
  memoryPool,
  stableHypot,
  dotF64,
  sumF64,
  isWebGPUAvailable,
  clearWebGPUCache,
};

export async function probeAccelerators() {
  const wasmInfo = await wasm.probeWasm();
  return {
    webgpu: isWebGPUAvailable(),
    wasm: wasmInfo.available,
    wasmExports: wasmInfo.exports,
    cpu: true,
    acceleration: getAccelerationInfo(),
  };
}

/**
 * Adaptive matmul: prefer explicit backend, else size-based policy, else CPU.
 * @param {'auto'|'cpu'|'wasm'|'gpu'} backend
 */
export async function acceleratedMatmul(a, b, m, k, n, { backend = 'auto', tileSize = 16, device = null } = {}) {
  const a64 = asContiguousF64(a);
  const b64 = asContiguousF64(b);
  assertMatmulBuffers(a64, b64, m, k, n);
  const size = m * k * n;

  let chosen = backend;
  if (backend === 'auto') {
    const policy = chooseExecutionBackend({
      size,
      gpuAvailable: isWebGPUAvailable(),
      wasmAvailable: true, // probe lazily
      gpuMinSize: 512 * 512 * 512,
      wasmMinSize: 64 * 64 * 64,
    });
    chosen = policy.backend === 'gpu' ? 'gpu' : policy.backend === 'wasm' ? 'wasm' : 'cpu';
  }

  if (chosen === 'gpu') {
    try {
      const a32 = Float32Array.from(a64);
      const b32 = Float32Array.from(b64);
      const out32 = await webgpuMatmul(a32, b32, m, k, n, { device, tileSize });
      return Float64Array.from(out32);
    } catch {
      if (backend === 'gpu') throw new Error('WebGPU matmul failed');
      // fall through
    }
  }

  if (chosen === 'wasm' || backend === 'auto') {
    try {
      return await wasm.matmulBatch(a64, b64, m, k, n);
    } catch {
      if (backend === 'wasm') throw new Error('WASM matmul failed');
    }
  }

  return matmulCpu(a64, b64, m, k, n);
}

export async function acceleratedDot(a, b, { backend = 'auto' } = {}) {
  if (backend === 'wasm' || backend === 'auto') {
    try {
      return await wasm.dotBatch(a, b);
    } catch {
      if (backend === 'wasm') throw e;
    }
  }
  return dotF64(a, b);
}

export async function acceleratedSum(a, { backend = 'auto' } = {}) {
  if (backend === 'wasm' || backend === 'auto') {
    try {
      return await wasm.sumBatch(a);
    } catch {
      if (backend === 'wasm') throw e;
    }
  }
  return sumF64(a);
}

export async function acceleratedHypot(a, { backend = 'auto' } = {}) {
  if (backend === 'wasm' || backend === 'auto') {
    try {
      return await wasm.hypotBatch(a);
    } catch {
      if (backend === 'wasm') throw e;
    }
  }
  return stableHypot(a);
}

export async function acceleratedSaxpy(alpha, x, y, { backend = 'auto' } = {}) {
  if (backend === 'gpu') {
    return webgpuAxpy(alpha, x, y, { fallback: true });
  }
  if (backend === 'wasm' || backend === 'auto') {
    try {
      return await wasm.saxpyBatch(alpha, x, y);
    } catch {
      if (backend === 'wasm') throw e;
    }
  }
  return saxpyF64(alpha, x, y);
}

export async function acceleratedAdd(x, y, { backend = 'auto' } = {}) {
  if (backend === 'gpu') return webgpuAdd(x, y, { fallback: true });
  if (backend === 'wasm' || backend === 'auto') {
    try {
      return await wasm.addBatch(x, y);
    } catch {
      if (backend === 'wasm') throw e;
    }
  }
  return addF64(x, y);
}

export async function acceleratedMul(x, y, { backend = 'auto' } = {}) {
  if (backend === 'gpu') return webgpuMul(x, y, { fallback: true });
  if (backend === 'wasm' || backend === 'auto') {
    try {
      return await wasm.mulBatch(x, y);
    } catch {
      if (backend === 'wasm') throw e;
    }
  }
  return mulF64(x, y);
}

export const accel = Object.freeze({
  probe: probeAccelerators,
  matmul: acceleratedMatmul,
  dot: acceleratedDot,
  sum: acceleratedSum,
  hypot: acceleratedHypot,
  saxpy: acceleratedSaxpy,
  add: acceleratedAdd,
  mul: acceleratedMul,
  chooseExecutionBackend,
  selectBackend,
});

export default accel;
