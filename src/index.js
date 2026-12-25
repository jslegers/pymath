/** Main browser/universal entry point re-exporting scalar math, science modules, storage, and worker pool. */
import * as integer from "./core/integer.js";
import * as floating from "./core/floating.js";
import { loadWasm, hypotBatch, polynomialBatch, matmulBatch } from "./wasm/backend.js";
import * as pyMath from "./core/python-math.js";
export { Matrix } from "./science/matrix.js";
export { DataFrame, Series, readCSV, concat as concatDataFrames, merge as mergeDataFrames, mergeAsOf, MultiIndex, pandas } from "./science/dataframe.js";
export { registerAccelerationBackend, clearAccelerationBackends, getAccelerationInfo } from './science/performance.js';
export * as serialization from './science/serialization.js';
export { toArrowIPC, fromArrowIPC, toArrowIPCChunks, fromArrowIPCChunks, toArrowRecordBatches, fromArrowRecordBatches } from './science/arrow.js';
export { registerParquetAdapter, clearParquetAdapter, readParquetBatches, writeParquetBatches, createParquetJsAdapter } from './science/parquet.js';
export { distributedMerge, runWithRecovery } from './science/distributed.js';
export { NDArray, array, asarray, zeros, ones, full, arange, linspace, eye, add, subtract, multiply, divide, power, maximum, minimum, exp as arrayExp, log as arrayLog, sqrt as arraySqrt, sin as arraySin, cos as arrayCos, tan as arrayTan, abs as arrayAbs, floor as arrayFloor, ceil as arrayCeil, round as arrayRound, negative, sum, mean, std, min, max, dot, matmul, numpy, var_, prod, cumsum, diff, clip, where, zerosLike, onesLike, isfinite, isnan, all, any, argmax, argmin, quantile, percentile, concatenate, stack, vstack, hstack, diag, trace, einsum, random, default_rng, Random, encodeNPY, decodeNPY } from "./science/ndarray.js";
export { default as np } from "./science/ndarray.js";
export { Complex } from "./science/complex.js";
export { integrate, trapezoid } from "./science/integration.js";
export { linear, linearTable, cubicHermite } from "./science/interpolation.js";
export * as statistics from "./science/statistics.js";
export { fft, ifft, rfft, irfft, fftfreq, fft2, periodogram } from "./science/fft.js";

export { MaskedArray, maskedArray, take, put, linalg } from './science/advanced.js';
export { memoryPool, registerWasmKernels, runKernel, parallelMap, distributedMap, distributedGroupBy, blockedGemm, LazyArray } from './science/performance.js';
export { selectBackend, chooseExecutionBackend } from "./runtime/adaptive.js";
export { WorkerPool } from "./runtime/worker-pool.js";

export const e = Math.E;
export const pi = Math.PI;
export const tau = 2 * Math.PI;
export const inf = Infinity;
export const nan = NaN;

const api = {
  e, pi, tau, inf, nan,
  ...integer,
  ...floating,
  ...pyMath,
  // Native JS functions have very mature optimized implementations.
  acos: Math.acos, acosh: Math.acosh, asin: Math.asin, asinh: Math.asinh,
  atan: Math.atan, atan2: Math.atan2, atanh: Math.atanh,
  cbrt: Math.cbrt, ceil: Math.ceil, cos: Math.cos, cosh: Math.cosh,
  exp: Math.exp, expm1: Math.expm1, floor: Math.floor, log: Math.log,
  log10: Math.log10, log1p: Math.log1p, log2: Math.log2, pow: Math.pow,
  sin: Math.sin, sinh: Math.sinh, sqrt: Math.sqrt, tan: Math.tan,
  tanh: Math.tanh, trunc: Math.trunc, abs: Math.abs,
  degrees: x => x * 180 / Math.PI,
  radians: x => x * Math.PI / 180,
  copysign: (x, y) => (Object.is(y, -0) || y < 0 ? -1 : 1) * Math.abs(x),
  isfinite: Number.isFinite,
  isinf: x => Math.abs(x) === Infinity,
  isnan: Number.isNaN,
  modf: floating.modf,
  backend: Object.freeze({ loadWasm, hypotBatch, polynomialBatch, matmulBatch })
};

export default Object.freeze(api);

export { SharedStorage, createSharedColumnView, normalizeDtype, promoteDtypes, DTYPES, DTYPE_BYTES, serializeSharedStorageForTransfer, hydrateSharedStorageFromTransfer, serializeColumnViewForTransfer, hydrateColumnViewFromTransfer } from "./science/storage.js";
export { apiParity, io, seriesToNDArray, dataframeToNDArray, ndarrayToDataFrame } from "./compat.js";
export { sharedStorageToNDArray, dataFrameFromSharedColumns, summarizeSharedColumn, dataFrameToSharedColumns } from "./science/table_ops.js";
export * as files from "./io/files.js";
export { sort, argsort, unique, convolve, moving_average, squeeze, expandDims, flatten, ravel, repeat, tile, flip, roll, nonzero, countNonzero, cumprod, median, isclose, allclose, arrayEqual, outer, inner, cross, nanquantile, nanmedian, meshgrid, histogram, bincount, gradient, logspace, geomspace, trapz, nanpercentile, atleast_1d, atleast_2d, broadcast_to, searchsorted, digitize, argwhere, full_like, zeros_like, ones_like, polyfit, polyval, cov, nan_to_num, isin, in1d, union1d, intersect1d, setdiff1d, setxor1d, nanargmax, nanargmin, vectorize, corrcoef, average, ptp, count_nonzero, lexsort } from "./science/ndarray.js";


export { webgpuMatmul, webgpuGemm, webgpuFFT, webgpuFFTOptimized, createGPUResidentBuffer, createWebGPUDevice } from './science/webgpu.js';
export { readCSVChunks, writeCSVChunks } from './science/out_of_core.js';
export { Categorical } from './science/dataframe.js';
export { scanParquetBatches } from './science/parquet.js';
export { profileWorkload, multiDeviceMap, distributedShuffle, executeDistributedPartitions, runCheckpointedTasks, createMemoryCheckpointStore, createFileCheckpointStore } from './science/production.js';
export { webgpuFactorize, tuneWebGPUGemm } from './science/webgpu.js';

export { createHttpPartitionTransport, createPartitionWorkerHandler, planAdaptivePartitions, executeAdaptivePartitions, createClusterRegistry, createClusterRegistryHandler, createHttpServiceDiscovery, executeFaultTolerantPartitions } from './science/distributed-runtime.js';
export { captureMemorySnapshot, compareMemorySnapshots, profileMemory, writeHeapSnapshot, analyzeHeapSnapshot, detectMemoryLeak } from './science/memory-profiler.js';

export { blockedLU, blockedQR, blockedCholesky } from './science/blocked-factorization.js';
export { createQuorumClusterRegistry } from './science/distributed-runtime.js';

export { createRaftNode } from './science/raft-cluster.js';

// v21: Polars-inspired lazy query API and SciPy-inspired numerical modules.
export { Expr, LazyFrame, col, lit, when, lazy, fromRecords, readCsv, polars } from './science/polars.js';
export {
  stats as scipyStats,
  linalg as scipyLinalg,
  integrate as scipyIntegrate,
  optimize as scipyOptimize,
  interpolate as scipyInterpolate,
  special as scipySpecial,
  signal as scipySignal,
  spatial as scipySpatial,
  scipy
} from './science/scipy.js';



export { get_dummies, cut, qcut, crosstab, from_records, from_dict } from "./science/dataframe.js";

export {
  accel,
  acceleratedMatmul,
  acceleratedDot,
  acceleratedSum,
  acceleratedHypot,
  probeAccelerators,
  matmulCpu,
  isWebGPUAvailable,
  clearWebGPUCache,
} from "./science/accel/index.js";
export * as wasm from "./wasm/backend.js";

export {
  popcount, clz, ctz, nextPow2, isPow2,
  clamp, signum, fastRange32, fastRange,
  fastInvSqrt, fastSqrt, approxExp, approxLog, approxSigmoid,
  splitmix64, xorshift32, pcg32, float01, normal01,
  fxhash32, fxhashStr, wyhash32,
  RingBuffer, toSoA, fromSoA, createArrayPool,
  numericTricks,
} from "./science/numeric_tricks.js";

export { DeviceArray, device_put, device_get, devices, grad, vmap, jax, cupy, asarray_device, zeros_device, ones_device, deviceMatmul } from "./science/device_array.js";
export { DataArray, xarray } from "./science/xarray.js";
export { ZarrArray, MemoryStore, zarr, create as zarrCreate, open_array as zarrOpen } from "./science/zarr.js";
export { dask, delayed, from_array as daskFromArray } from "./science/dask.js";
export { sympy, Rational, Expr as SymbolicExpr, symbols, simplify, verifyFloat } from "./science/sympy.js";

export { jit, trace as jitTrace, registerXLABackend, clearXLABackends, xla } from "./science/jit.js";
export { cuda, registerCudaBackend, clearCudaBackend, isCudaAvailable, getCudaInfo, cudaMatmul } from "./science/cuda.js";
export { codecs, registerCodec, encodePipeline, decodePipeline, ZlibCodec, DeltaFilter } from "./science/zarr_codecs.js";
export { DistributedScheduler, distributed as daskDistributed } from "./science/dask_distributed.js";
export {
  diff as symbolicDiff,
  integrate as symbolicIntegrate,
  solve as symbolicSolve,
  Poly as SymbolicPoly,
} from "./science/sympy.js";

// v44 computational geometry expansion
export * as geometry from './geometry/index.js';
