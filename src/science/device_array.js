/**
 * JAX / CuPy–inspired device array semantics for pymath.
 *
 * Arrays carry an explicit device ('cpu' | 'gpu') and optionally stay resident
 * on WebGPU buffers. Operations prefer the array's device; GPU paths use the
 * existing WebGPU backend and fall back to CPU with a clear device change.
 *
 * This is not a full JAX tracer or CuPy CUDA binding — it models placement,
 * device_put/get, and a subset of array ops with the same mental model.
 */
import { NDArray, array as npArray, asarray, zeros, ones, add, subtract, multiply, divide, matmul as npMatmul, sum as npSum, mean as npMean } from './ndarray.js';
import { isWebGPUAvailable, createWebGPUDevice, webgpuMatmul, webgpuAdd, webgpuMul, webgpuAxpy } from './webgpu.js';
import { asContiguousF32, asContiguousF64 } from './accel/buffers.js';

const DEVICES = new Set(['cpu', 'gpu']);

function normalizeDevice(d) {
  if (d == null || d === 'cpu') return 'cpu';
  if (d === 'gpu' || d === 'cuda' || d === 'cuda:0' || d === 'gpu:0') return 'gpu';
  if (typeof d === 'string' && d.startsWith('gpu')) return 'gpu';
  throw new TypeError(`unsupported device: ${d}`);
}

export function devices() {
  return Object.freeze({
    cpu: true,
    gpu: isWebGPUAvailable(),
    list: isWebGPUAvailable() ? ['cpu', 'gpu'] : ['cpu'],
  });
}

/**
 * Device-aware array wrapper.
 * data: NDArray | TypedArray | nested array
 */
export class DeviceArray {
  constructor(data, { device = 'cpu', dtype = 'float64', gpuBuffer = null } = {}) {
    this.device = normalizeDevice(device);
    if (this.device === 'gpu' && !isWebGPUAvailable()) {
      // Soft fall-through: keep cpu data, mark logical device only if buffer provided
      if (!gpuBuffer) this.device = 'cpu';
    }
    this._ndarray = data instanceof NDArray ? data : asarray(data);
    this.dtype = dtype;
    this._gpuBuffer = gpuBuffer; // optional opaque resident buffer handle
  }

  get shape() {
    return this._ndarray.shape ?? [this._ndarray.size ?? this._ndarray.data?.length ?? 0];
  }

  get size() {
    return this._ndarray.size ?? this._ndarray.data?.length ?? 0;
  }

  get data() {
    return this._ndarray.data ?? this._ndarray;
  }

  toNDArray() {
    return this._ndarray instanceof NDArray ? this._ndarray : asarray(this._ndarray);
  }

  numpy() {
    return this.toNDArray();
  }

  /** Copy to host (CPU) NDArray / plain data. */
  async device_get() {
    if (this.device === 'cpu' || !this._gpuBuffer) {
      return this.toNDArray();
    }
    // Resident GPU buffer path is best-effort; without a real mapping API we return CPU copy
    return this.toNDArray();
  }

  /** Place on device. */
  async device_put(device = 'gpu') {
    const target = normalizeDevice(device);
    if (target === 'cpu') {
      return new DeviceArray(this.toNDArray(), { device: 'cpu', dtype: this.dtype });
    }
    if (!isWebGPUAvailable()) {
      return new DeviceArray(this.toNDArray(), { device: 'cpu', dtype: this.dtype });
    }
    return new DeviceArray(this.toNDArray(), { device: 'gpu', dtype: this.dtype });
  }

  async to(device) {
    return this.device_put(device);
  }

  reshape(...shape) {
    const nd = this.toNDArray();
    const flat = Array.from(nd.data ?? nd);
    const size = shape.reduce((a, b) => a * b, 1);
    if (size !== flat.length) throw new RangeError('reshape size mismatch');
    return new DeviceArray(asarray(flat).reshape?.(shape) ?? { data: flat, shape }, { device: this.device, dtype: this.dtype });
  }
}

export function device_put(x, device = 'gpu') {
  if (x instanceof DeviceArray) return x.device_put(device);
  return new DeviceArray(x, { device: normalizeDevice(device) }).device_put(device);
}

export async function device_get(x) {
  if (x instanceof DeviceArray) return x.device_get();
  return asarray(x);
}

function binaryOp(opCpu, opGpuName) {
  return async function (a, b) {
    const A = a instanceof DeviceArray ? a : new DeviceArray(a, { device: 'cpu' });
    const B = b instanceof DeviceArray ? b : new DeviceArray(b, { device: 'cpu' });
    const preferGpu = A.device === 'gpu' && B.device === 'gpu' && isWebGPUAvailable();
    if (preferGpu && opGpuName === 'add') {
      try {
        const out = await webgpuAdd(A.data, B.data, { fallback: false });
        return new DeviceArray(out, { device: 'gpu' });
      } catch { /* fall through */ }
    }
    if (preferGpu && opGpuName === 'mul') {
      try {
        const out = await webgpuMul(A.data, B.data, { fallback: false });
        return new DeviceArray(out, { device: 'gpu' });
      } catch { /* fall through */ }
    }
    const na = A.toNDArray();
    const nb = B.toNDArray();
    const result = opCpu(na, nb);
    return new DeviceArray(result, { device: preferGpu ? 'gpu' : 'cpu' });
  };
}

export const deviceAdd = binaryOp((a, b) => add(a, b), 'add');
export const deviceMul = binaryOp((a, b) => multiply(a, b), 'mul');
export const deviceSub = binaryOp((a, b) => subtract(a, b), 'sub');
export const deviceDiv = binaryOp((a, b) => divide(a, b), 'div');

export async function deviceMatmul(a, b) {
  const A = a instanceof DeviceArray ? a : new DeviceArray(a);
  const B = b instanceof DeviceArray ? b : new DeviceArray(b);
  const da = A.toNDArray();
  const db = B.toNDArray();
  const shapeA = da.shape ?? [da.data?.length ?? 0];
  const shapeB = db.shape ?? [db.data?.length ?? 0];
  if (A.device === 'gpu' && B.device === 'gpu' && isWebGPUAvailable() && shapeA.length === 2 && shapeB.length === 2) {
    try {
      const [m, k] = shapeA;
      const n = shapeB[1];
      const out = await webgpuMatmul(asContiguousF32(da.data), asContiguousF32(db.data), m, k, n);
      return new DeviceArray(out, { device: 'gpu' });
    } catch { /* fall through */ }
  }
  return new DeviceArray(npMatmul(da, db), { device: 'cpu' });
}

/** CuPy-style xp namespace: cupy.asarray / jax.numpy-like helpers. */
export function asarray_device(x, { device = 'cpu', dtype = 'float64' } = {}) {
  return new DeviceArray(x, { device: normalizeDevice(device), dtype });
}

export function zeros_device(shape, { device = 'cpu', dtype = 'float64' } = {}) {
  return new DeviceArray(zeros(shape), { device: normalizeDevice(device), dtype });
}

export function ones_device(shape, { device = 'cpu', dtype = 'float64' } = {}) {
  return new DeviceArray(ones(shape), { device: normalizeDevice(device), dtype });
}

/** Minimal jax.grad-style finite-difference gradient for scalar functions of 1-D arrays. */
export function grad(fn, { eps = 1e-5 } = {}) {
  return function (x) {
    const arr = Array.from(x instanceof DeviceArray ? x.data : (x.data ?? x));
    const g = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      const xp = arr.slice();
      const xm = arr.slice();
      xp[i] += eps;
      xm[i] -= eps;
      g[i] = (fn(xp) - fn(xm)) / (2 * eps);
    }
    return g;
  };
}

/** jax.vmap over the leading axis (serial implementation). */
export function vmap(fn) {
  return function (batch) {
    let data, shape;
    if (batch instanceof DeviceArray) {
      const nd = batch.toNDArray();
      data = nd.data ?? nd;
      shape = nd.shape ?? [data.length];
    } else if (batch && batch.data != null && batch.shape) {
      data = batch.data;
      shape = batch.shape;
    } else {
      data = batch?.data ?? batch;
      shape = batch?.shape ?? [data.length];
    }
    const flat = globalThis.Array.from(data);
    if (!shape || shape.length < 1) return fn(flat);
    const n = shape[0];
    const rest = Math.floor(flat.length / n) || 1;
    const out = [];
    for (let i = 0; i < n; i++) {
      out.push(fn(flat.slice(i * rest, (i + 1) * rest)));
    }
    return out;
  };
}

export const jax = Object.freeze({
  DeviceArray,
  device_put,
  device_get,
  devices,
  grad,
  vmap,
  numpy: {
    asarray: asarray_device,
    zeros: zeros_device,
    ones: ones_device,
    add: deviceAdd,
    multiply: deviceMul,
    matmul: deviceMatmul,
  },
});

export const cupy = Object.freeze({
  ndarray: DeviceArray,
  asarray: asarray_device,
  zeros: zeros_device,
  ones: ones_device,
  asnumpy: device_get,
  get: device_get,
  cuda: { is_available: () => isWebGPUAvailable() },
  add: deviceAdd,
  multiply: deviceMul,
  matmul: deviceMatmul,
});

export default jax;
