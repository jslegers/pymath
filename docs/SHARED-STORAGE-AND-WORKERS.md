# SharedStorage, Workers, and Null-Mask Samples

## End-to-End Pipeline

1. Construct typed columns in `SharedStorage` (optionally backed by `SharedArrayBuffer` when `shared: true`).
2. Wrap slices or masked columns with `createSharedColumnView`.
3. Adopt unmasked columns zero-copy into `NDArray` or `DataFrame` via `sharedStorageToNDArray` and `dataFrameFromSharedColumns`.
4. Transfer payloads to a Web Worker or Node `worker_threads` worker using `serializeSharedStorageForTransfer` / `serializeColumnViewForTransfer`, then reconstruct with `hydrateSharedStorageFromTransfer` / `hydrateColumnViewFromTransfer`.

## Running the Sample Script

```bash
node examples/storage-and-dataframe.mjs
```
