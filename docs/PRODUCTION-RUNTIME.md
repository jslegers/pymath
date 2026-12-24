# Production runtime roadmap (v13)

This release adds production-oriented interfaces and validation, but it is not a complete NumPy/pandas replacement and hardware acceleration is capability-gated.

## Mixed advanced indexing

`NDArray.getitem(...selectors)` supports integer scalars, basic `{start, stop, step}` slices, one-dimensional boolean masks, integer index vectors, multidimensional integer `NDArray` indices, broadcasting among advanced index arrays, ellipsis (`NDArray.ELLIPSIS`), and new axes (`NDArray.NEWAXIS`). Advanced-index results are copies. This is a useful mixed-indexing subset; NumPy's complete indexing grammar (including arbitrary multidimensional boolean masks, all corner-case axis-placement rules, and complete assignment semantics) is not claimed.

```js
import { NDArray } from 'pymath';
const a = NDArray.array([[10, 11, 12], [20, 21, 22], [30, 31, 32]]);
const rows = NDArray.array([[0], [2]], { dtype: 'int32' });
console.log(a.getitem(rows, [1, 2]).toArray()); // [[11, 12], [31, 32]]
```

## WebGPU execution and resident buffers

`webgpuMatmul()` performs GPU matrix multiplication. `webgpuFFT()` currently uses a direct GPU DFT kernel (O(n²)); it is a correctness-oriented GPU transform, not a radix-2 GPU FFT implementation. `createGPUResidentBuffer()` provides an explicit reusable GPU allocation with write/read methods. Reusing the GPU allocation avoids repeated readback and re-upload between GPU kernels. WebGPU does not generally provide zero-copy sharing between ordinary JS typed-array memory and device-local GPU memory; CPU-to-GPU writes remain copies.

All WebGPU entry points require a supported browser/runtime and adapter. The Node test suite validates graceful unavailable behavior; hardware execution must be validated on actual GPU devices.

## Arrow batch streaming

Install `apache-arrow` as an optional dependency. `toArrowIPCChunks()` yields independently readable IPC batches from a DataFrame or CSV stream; `fromArrowIPCChunks()` reads those batches back as DataFrames. This API bounds memory by chunk size but is not one continuous Arrow IPC stream across all yielded buffers.

## Distributed aggregation

`distributedGroupBy(frame, keys, aggregations, { workerPool, partitions })` partitions records, computes worker-side partial aggregates, and merges sum/count/min/max/mean state on the coordinator. With no worker pool it uses a deterministic local fallback. Current worker protocol supports the built-in numeric aggregations only.

## Backend selection

`chooseExecutionBackend()` is a deterministic capability/size policy, not a claim that the selected backend is empirically fastest. Use `selectBackend()` with representative workload functions to benchmark actual devices and data sizes. GPU and worker thresholds should be tuned for the deployment.

## Differential tests

`npm run test:differential` invokes the installed Python NumPy and pandas packages as an independent oracle. It compares mixed advanced indexing, paired advanced indexing, masked reductions, rolling means, and as-of joins. Expand the fixture/oracle pair as additional API coverage is added. Differential coverage is not exhaustive API conformance.

## Remaining production work

- Implement and benchmark a radix-2 GPU FFT and GPU factorizations/solvers beyond GEMM.
- Validate resident-buffer pipelines on discrete and integrated GPUs across browser vendors.
- Add true Arrow RecordBatch stream framing, Parquet reader/writer integration, schema evolution and nested-type coverage.
- Add distributed shuffle, partition-aware joins, fault recovery, backpressure and worker cancellation.
- Extend NumPy indexing to multidimensional boolean masks, newaxis assignment, advanced assignment broadcasting, and the complete indexing conformance matrix.
- Expand differential tests across dtypes, strides, NaNs, empty dimensions, integer overflow and pandas index semantics.
