/**
 * CUDA backend registry for pymath.
 *
 * Pure JavaScript cannot drive NVIDIA CUDA. This module provides:
 *   1. A registration API for native addons / N-API modules that expose CUDA
 *   2. Capability probes
 *   3. Automatic fall-through to WebGPU (when available) or CPU
 *
 * Example native addon shape:
 *   {
 *     isAvailable: () => boolean,
 *     deviceCount: () => number,
 *     matmul: (a, b, m, k, n) => Float64Array,
 *     axpy: (alpha, x, y) => Float64Array,
 *     toDevice: (host) => handle,
 *     toHost: (handle) => Float64Array,
 *   }
 */
import { isWebGPUAvailable, webgpuMatmul, webgpuAxpy, webgpuAdd, webgpuMul } from './webgpu.js';
import { matmulCpu } from './performance.js';
import { asContiguousF64, saxpyF64, addF64, mulF64 } from './accel/buffers.js';

let cudaBackend = null;

export function registerCudaBackend(backend) {
  if (backend != null && typeof backend !== 'object') throw new TypeError('CUDA backend must be an object');
  cudaBackend = backend;
  return getCudaInfo();
}

export function clearCudaBackend() {
  cudaBackend = null;
}

export function isCudaAvailable() {
  try {
    return Boolean(cudaBackend?.isAvailable?.());
  } catch {
    return false;
  }
}

export function getCudaInfo() {
  return Object.freeze({
    cuda: isCudaAvailable(),
    webgpu: isWebGPUAvailable(),
    deviceCount: isCudaAvailable() ? (cudaBackend.deviceCount?.() ?? 1) : 0,
    backend: isCudaAvailable() ? 'cuda' : isWebGPUAvailable() ? 'webgpu' : 'cpu',
    note: isCudaAvailable()
      ? 'Native CUDA backend registered'
      : 'No native CUDA backend — using WebGPU or CPU. Register via registerCudaBackend().',
  });
}

export async function cudaMatmul(a, b, m, k, n) {
  const A = asContiguousF64(a);
  const B = asContiguousF64(b);
  if (isCudaAvailable() && cudaBackend.matmul) {
    return cudaBackend.matmul(A, B, m, k, n);
  }
  if (isWebGPUAvailable()) {
    try {
      const out = await webgpuMatmul(Float32Array.from(A), Float32Array.from(B), m, k, n);
      return Float64Array.from(out);
    } catch { /* fall through */ }
  }
  return matmulCpu(A, B, m, k, n);
}

export async function cudaAxpy(alpha, x, y) {
  if (isCudaAvailable() && cudaBackend.axpy) return cudaBackend.axpy(alpha, x, y);
  if (isWebGPUAvailable()) {
    try { return await webgpuAxpy(alpha, x, y, { fallback: false }); } catch { /* */ }
  }
  return saxpyF64(alpha, x, y);
}

export async function cudaAdd(x, y) {
  if (isCudaAvailable() && cudaBackend.add) return cudaBackend.add(x, y);
  if (isWebGPUAvailable()) {
    try { return await webgpuAdd(x, y, { fallback: false }); } catch { /* */ }
  }
  return addF64(x, y);
}

export async function cudaMul(x, y) {
  if (isCudaAvailable() && cudaBackend.mul) return cudaBackend.mul(x, y);
  if (isWebGPUAvailable()) {
    try { return await webgpuMul(x, y, { fallback: false }); } catch { /* */ }
  }
  return mulF64(x, y);
}

export const cuda = Object.freeze({
  registerCudaBackend,
  clearCudaBackend,
  isCudaAvailable,
  getCudaInfo,
  matmul: cudaMatmul,
  axpy: cudaAxpy,
  add: cudaAdd,
  mul: cudaMul,
});

export default cuda;
