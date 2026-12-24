import test from "node:test";
import assert from "node:assert/strict";
import {
  SharedStorage,
  createSharedColumnView,
  serializeSharedStorageForTransfer,
  hydrateSharedStorageFromTransfer,
  serializeColumnViewForTransfer,
  hydrateColumnViewFromTransfer,
  dataFrameFromSharedColumns,
} from "../src/index.js";

test("SharedStorage and column view transfer round-trip", () => {
  const storage = SharedStorage.fromValues([10, 20, 30, 40], "float64");
  const { payload, transferList } = serializeSharedStorageForTransfer(storage, { transfer: false });
  assert.equal(payload.__pymathSharedStorage, true);
  assert.equal(Array.isArray(transferList), true);
  const hydrated = hydrateSharedStorageFromTransfer(payload);
  assert.deepEqual(hydrated.toArray(), [10, 20, 30, 40]);

  const view = createSharedColumnView(storage, { offset: 1, length: 3, nullMask: [0, 1, 0] });
  const viewTx = serializeColumnViewForTransfer(view, { transfer: false });
  const hydratedView = hydrateColumnViewFromTransfer(viewTx.payload);
  assert.deepEqual(hydratedView.toArray(), [20, null, 40]);
});

test("DataFrame mean() and dropna() respect nullMasks", () => {
  const df = dataFrameFromSharedColumns(
    {
      a: SharedStorage.fromValues([10, 20, 30], "float64"),
      b: SharedStorage.fromValues([1, 2, 3], "float64"),
    },
    { nullMasks: { b: [0, 1, 0] } }
  );

  const means = df.mean();
  assert.equal(means.a, 20);
  assert.equal(means.b, 2);

  const cleaned = df.dropna();
  assert.deepEqual(cleaned.toRecords(), [
    { a: 10, b: 1 },
    { a: 30, b: 3 },
  ]);
});
