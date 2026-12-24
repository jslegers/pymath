# Storage, Zero-Copy Adoption & Runtime Backends

Back to [Core Features Reference](CORE-FEATURES.md).

## `SharedStorage` & Zero-Copy Invariants

- `SharedStorage` manages typed buffers (`ArrayBuffer` or `SharedArrayBuffer` when COOP/COEP headers are present).
- `createSharedColumnView(storage, { offset, length, nullMask })` represents sliced or masked columns.
- **Zero-copy adoption rules:**
  - `sharedStorageToNDArray()` adopts zero-copy only when there is no active `nullMask`, `offset === 0`, and the target dtype matches `storage.dtype`.
  - `dataFrameFromSharedColumns()` checks `nullMasks` per column name/index (falling back to `col.nullMask`) and requires `offset === 0` across all columns to keep zero-copy active.
- **Worker transfer helpers:** `serializeSharedStorageForTransfer`, `hydrateSharedStorageFromTransfer`, `serializeColumnViewForTransfer`, and `hydrateColumnViewFromTransfer`.

## Workers, Adaptive Selection & Optional WASM

- **Worker pools:** Browser `WorkerPool` (`src/runtime/worker-pool.js`, supports `transferList` and `transferResult`) and Node `NodeWorkerPool` (`src/node/worker-pool.js`).
- **Backend selection:** `selectBackend(candidates, workload, { warmup, rounds })` (`src/runtime/adaptive.js`) benchmarks warmup + median latency on the actual target browser/device—essential before assuming WASM beats V8/SpiderMonkey JIT on small or medium arrays.
- **Optional Rust/WASM (`src/wasm/backend.js`):** Build with `npm run build:wasm` for `hypotBatch`, `polynomialBatch`, and `matmulBatch` (with `simd128` when available); JS fallbacks remain active when absent.
