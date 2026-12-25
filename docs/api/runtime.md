# Storage, IO, and production runtime API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/storage.js` (+ 11 related modules).

SharedStorage, Arrow/Parquet adapters, partitions, checkpoints, Raft helpers.

## Module `src/science/storage.js`

Shared typed numerical storage engine for NDArray views and DataFrame columns.

### Exports

- `DTYPES`
- `DTYPE_BYTES`
- `DTYPE_NAMES`
- `SharedStorage`
- `createSharedColumnView`
- `dtypeConstructor`
- `hydrateColumnViewFromTransfer`
- `hydrateSharedStorageFromTransfer`
- `isTypedArrayDtype`
- `normalizeDtype`
- `promoteDtypes`
- `serializeColumnViewForTransfer`
- `serializeSharedStorageForTransfer`

### Documented symbols (from JSDoc)

#### `DTYPES`

Shared typed numerical storage engine for NDArray views and DataFrame columns.

## Module `src/science/table_ops.js`

High-level storage, DataFrame, and NDArray interoperability helpers.

### Exports

- `Series`
- `dataFrameFromSharedColumns`
- `dataFrameToSharedColumns`
- `sharedStorageToNDArray`
- `summarizeSharedColumn`

### Documented symbols (from JSDoc)

#### `sharedStorageToNDArray`

High-level storage, DataFrame, and NDArray interoperability helpers. */ import { SharedStorage, createSharedColumnView, normalizeDtype } from "./storage.js"; import { DataFrame, Series } from "./dataframe.js"; import { NDArray } from "./ndarray.js"; function hasActiveMask(mask) { if (!mask) return false; if (Array.isArray(mask)) return mask.some(Boolean); if (ArrayBuffer.isView(mask)) { for (let i = 0; i < mask.length; i++) if (mask[i]) return true; return false; } return Boolean(mask); } /** Adopt a SharedStorage or shared column view into an NDArray when no active nullMask is set. Returns { array, zeroCopy } so callers can verify whether a copy was avoided.

#### `dataFrameFromSharedColumns`

Build a DataFrame from a map of SharedStorage / column-view columns. Adopts columns zero-copy when every column has no active nullMask and offset === 0.

#### `summarizeSharedColumn`

Compute column-wise summary stats (count, nulls, min, max, mean, variance) directly from SharedStorage or shared column views.

#### `dataFrameToSharedColumns`

Export a DataFrame into a columnar SharedStorage bundle (one SharedStorage per numeric/bool column).

## Module `src/science/serialization.js`

### Exports

- `decodeArrayJSON`
- `decodeDataFrameJSON`
- `decodeNPY`
- `encodeArrayJSON`
- `encodeDataFrameJSON`
- `encodeNPY`
- `fromArrowInterchange`
- `toArrowInterchange`

### Documented symbols (from JSDoc)

#### `encodeArrayJSON`

JSON encoding preserves typed array metadata and Date values.

## Module `src/science/arrow.js`

Optional Apache Arrow IPC bridge. Install `apache-arrow` to enable IPC encoding/decoding.

### Exports

- `fromArrowIPC`
- `toArrowIPC`

## Module `src/science/parquet.js`

Optional Parquet bridge. The adapter boundary keeps Parquet engines optional and explicit.

### Exports

- `clearParquetAdapter`
- `createParquetJsAdapter`
- `registerParquetAdapter`
- `writeParquetBatches`

### Documented symbols (from JSDoc)

#### `createParquetJsAdapter`

Optional Parquet bridge. The adapter boundary keeps Parquet engines optional and explicit. */ let parquetAdapter = null; export function registerParquetAdapter(adapter) { if (!adapter || typeof adapter.readBatches !== 'function' || typeof adapter.writeBatches !== 'function') throw new TypeError('Parquet adapter must implement readBatches(source, options) and writeBatches(batches, options)'); parquetAdapter = adapter; return true; } export function clearParquetAdapter() { parquetAdapter = null; } function requireAdapter() { if (!parquetAdapter) throw new Error('Parquet support requires a registered engine adapter; install/configure a Parquet engine and call registerParquetAdapter().'); return parquetAdapter; } export async function* readParquetBatches(source, options = {}) { const adapter = requireAdapter(); const { DataFrame } = await import('./dataframe.js'); for await (const batch of adapter.readBatches(source, options)) yield batch instanceof DataFrame ? batch : new DataFrame(batch); } export async function writeParquetBatches(batches, options = {}) { return requireAdapter().writeBatches(batches, options); } /** Create a Node.js adapter backed by the optional `parquetjs-lite` package. The adapter reads Parquet buffers and writes a Parquet buffer from DataFrame batches.

## Module `src/science/out_of_core.js`

## Module `src/science/distributed.js`

Partition-aware DataFrame shuffle/join with bounded retries and deterministic local recovery.

### Exports

- `distributedMerge`
- `runWithRecovery`

### Documented symbols (from JSDoc)

#### `distributedMerge`

Partition-aware DataFrame shuffle/join with bounded retries and deterministic local recovery. */ const stable = value => value instanceof Date ? `date:${value.getTime()}` : `${typeof value}:${JSON.stringify(value)}`; function hashKey(row, keys) { const text = keys.map(k => stable(row[k])).join('\u001f'); let h=2166136261; for(let i=0;i<text.length;i++){h^=text.charCodeAt(i);h=Math.imul(h,16777619);} return h>>>0; } function partitionRows(rows, keys, count) { const parts=Array.from({length:count},()=>[]); for(const row of rows)parts[hashKey(row,keys)%count].push(row); return parts; } /** Hash-shuffle both sides by join keys, then join corresponding partitions. Failed remote tasks retry and finally recover locally.

#### `runWithRecovery`

Execute partition tasks with retry and optional local fallback.

## Module `src/science/distributed-runtime.js`

Multi-host partition transport and adaptive scheduling primitives (Node 20+ / modern browsers).

### Exports

- `createClusterRegistry`
- `createClusterRegistryHandler`
- `createHttpPartitionTransport`
- `createHttpServiceDiscovery`
- `createPartitionWorkerHandler`
- `createQuorumClusterRegistry`
- `executeAdaptivePartitions`
- `executeFaultTolerantPartitions`
- `planAdaptivePartitions`

### Documented symbols (from JSDoc)

#### `createHttpPartitionTransport`

Multi-host partition transport and adaptive scheduling primitives (Node 20+ / modern browsers). */ const stable = value => JSON.stringify(value, (_k, v) => ArrayBuffer.isView(v) ? { __typed: v.constructor.name, data: Array.from(v) } : v); const digest = value => { const text = stable(value); let h = 2166136261; for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); } return `${(h >>> 0).toString(16).padStart(8, '0')}-${text.length}`; }; /** HTTP transport for a pool of remote partition workers. Endpoints accept POST /execute.

#### `createPartitionWorkerHandler`

Create a Node HTTP request handler. The caller supplies task execution and server lifecycle.

#### `planAdaptivePartitions`

Estimate a partition count from observed throughput, memory budget and target task latency.

#### `executeAdaptivePartitions`

Least-loaded scheduler using EWMA completion time; preserves output order.

#### `createClusterRegistry`

In-memory membership registry for a single discovery service process.

#### `createClusterRegistryHandler`

HTTP API for a discovery registry. Mount on a trusted network and provide authorize.

#### `createHttpServiceDiscovery`

Client for the HTTP discovery service; registration leases are refreshed by heartbeat calls.

#### `executeFaultTolerantPartitions`

Execute partitions with retry, worker quarantine and optional durable checkpoint hooks.

#### `createQuorumClusterRegistry`

Quorum-backed cluster registry over caller-provided durable replicas. Replica contract: async get(key), set(key,value), delete(key), list(prefix). This is a storage/availability primitive, not a consensus protocol: callers must provide linearizable/CAS-capable storage if split-brain prevention is required.

## Module `src/science/production.js`

Production runtime primitives: explicit profiling, multi-device scheduling and durable task recovery.

### Exports

- `createFileCheckpointStore`
- `createMemoryCheckpointStore`
- `distributedShuffle`
- `executeDistributedPartitions`
- `multiDeviceMap`
- `profileWorkload`
- `runCheckpointedTasks`

### Documented symbols (from JSDoc)

#### `profileWorkload`

Production runtime primitives: explicit profiling, multi-device scheduling and durable task recovery. */ const now = () => globalThis.performance?.now?.() ?? Date.now(); /** Measure candidate backends on the actual workload. Candidates must be capability-safe callables.

#### `multiDeviceMap`

Schedule independent chunks over multiple supplied devices. `execute` owns kernel semantics.

#### `distributedShuffle`

Hash shuffle through an explicit transport. `exchange` must route each destination partition to its owner.

#### `runCheckpointedTasks`

Execute tasks with retry and persistent checkpoint reuse. Store contract: async get(key), put(key,value).

#### `executeDistributedPartitions`

Execute a partition plan with bounded concurrency, retries and persistent checkpoints. The task key includes a stable input fingerprint, preventing stale results from being reused when a job id is accidentally recycled for different input.

#### `createMemoryCheckpointStore`

In-memory checkpoint store for tests and ephemeral jobs.

#### `createFileCheckpointStore`

Node-only durable checkpoint store using atomic temp-file rename. Values must be JSON serializable.

## Module `src/science/memory-profiler.js`

Lightweight memory telemetry; GC is never forced unless explicitly requested.

### Exports

- `analyzeHeapSnapshot`
- `captureMemorySnapshot`
- `compareMemorySnapshots`
- `detectMemoryLeak`
- `profileMemory`
- `writeHeapSnapshot`

### Documented symbols (from JSDoc)

#### `captureMemorySnapshot`

Lightweight memory telemetry; GC is never forced unless explicitly requested.

#### `profileMemory`

Repeatedly execute a workload and report retained-memory trend, not a leak verdict.

#### `writeHeapSnapshot`

Write a V8 heap snapshot to disk. Node.js only; snapshots can contain sensitive data.

#### `analyzeHeapSnapshot`

Summarize node types and retained sizes from a V8 heap snapshot file.

#### `detectMemoryLeak`

Flag sustained retained-heap growth using a least-squares slope, not a single noisy delta.

## Module `src/science/raft-cluster.js`

Minimal Raft consensus core. Networking and durable atomic persistence are supplied by adapters. Storage must provide atomic save(state); peers implement requestVote/appendEntries RPCs.

### Exports

- `createRaftNode`

## Module `src/science/blocked-factorization.js`

Blocked, numerically checked factorization reference kernels. These are CPU reference implementations for validating tiled GPU implementations; they do not claim GPU execution.

### Exports

- `blockedCholesky`
- `blockedLU`
- `blockedQR`

### Documented symbols (from JSDoc)

#### `blockedLU`

Blocked, numerically checked factorization reference kernels. These are CPU reference implementations for validating tiled GPU implementations; they do not claim GPU execution. / const square = A => { const n = A?.length; if (!Number.isInteger(n) || n < 1 || A.some(r => !Array.isArray(r) && !ArrayBuffer.isView(r) || r.length !== n)) throw new TypeError('expected a non-empty square matrix'); const M = A.map(r => Array.from(r, Number)); if (M.some(r => r.some(x => !Number.isFinite(x)))) throw new TypeError('matrix entries must be finite'); return M; }; const zeros = n => Array.from({length:n},()=>Array(n).fill(0)); const checkBlock = b => { if (!Number.isInteger(b) || b < 1) throw new RangeError('blockSize must be a positive integer'); }; /** Blocked right-looking LU with partial pivoting: P*A = L*U.

#### `blockedQR`

Blocked Householder QR reference, storing explicit Q and R.

#### `blockedCholesky`

Tiled Cholesky reference for symmetric positive-definite matrices: A=L*L^T.

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
