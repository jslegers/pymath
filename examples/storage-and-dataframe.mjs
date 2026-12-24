import {
  SharedStorage,
  createSharedColumnView,
  serializeSharedStorageForTransfer,
  hydrateSharedStorageFromTransfer,
  serializeColumnViewForTransfer,
  hydrateColumnViewFromTransfer,
  sharedStorageToNDArray,
  dataFrameFromSharedColumns,
  dataFrameToSharedColumns,
  summarizeSharedColumn,
  np,
} from "../src/index.js";

// 1. Zero-copy NDArray adoption from SharedStorage
const raw = SharedStorage.fromValues([1, 2, 3, 4, 5, 6], "float64");
const { array: grid, zeroCopy } = sharedStorageToNDArray(raw, [2, 3]);
console.log("NDArray zeroCopy:", zeroCopy, "mean:", np.mean(grid));

// 2. Columnar DataFrame with null masks
const scores = SharedStorage.fromValues([85, 92, 78, 95], "float64");
const passed = SharedStorage.fromValues([1, 1, 0, 1], "bool");
const df = dataFrameFromSharedColumns(
  { scores, passed },
  { nullMasks: { scores: [0, 0, 1, 0] } }
);
console.log("DataFrame mean:", df.mean());
console.log("DataFrame dropna:", df.dropna().toRecords());

// 3. Summary stats over a sliced column view
const view = createSharedColumnView(raw, { offset: 1, length: 4, nullMask: [0, 1, 0, 0] });
console.log("Column summary:", summarizeSharedColumn(view));

// 4. Worker transfer round-trip (simulation)
const tx = serializeSharedStorageForTransfer(raw, { transfer: false });
const hydrated = hydrateSharedStorageFromTransfer(tx.payload);
console.log("Hydrated length:", hydrated.length);

const viewTx = serializeColumnViewForTransfer(view, { transfer: false });
const hydratedView = hydrateColumnViewFromTransfer(viewTx.payload);
console.log("Hydrated view values:", hydratedView.toArray());

// 5. Export DataFrame back to SharedStorage bundle
const bundle = dataFrameToSharedColumns(df);
console.log("Exported bundle keys:", Object.keys(bundle.columns));
