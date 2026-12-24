import test from "node:test";
import assert from "node:assert/strict";
import {
  SharedStorage,
  createSharedColumnView,
  DataFrame,
  sharedStorageToNDArray,
  dataFrameFromSharedColumns,
  summarizeSharedColumn,
  dataFrameToSharedColumns,
} from "../src/index.js";

test("sharedStorageToNDArray adopts zero-copy when unmasked and offset 0", () => {
  const storage = SharedStorage.fromValues([1, 2, 3, 4], "float64");
  const { array, zeroCopy } = sharedStorageToNDArray(storage, [2, 2]);
  assert.equal(zeroCopy, true);
  assert.deepEqual(array.shape, [2, 2]);
  assert.deepEqual(array.toArray(), [[1, 2], [3, 4]]);
});

test("dataFrameFromSharedColumns and dataFrameToSharedColumns round-trip", () => {
  const a = SharedStorage.fromValues([10, 20, 30], "float64");
  const b = SharedStorage.fromValues([1, 2, 3], "int32");
  const df = dataFrameFromSharedColumns({ a, b });
  assert.deepEqual(df.shape, [3, 2]);
  assert.deepEqual(df.toRecords(), [
    { a: 10, b: 1 },
    { a: 20, b: 2 },
    { a: 30, b: 3 },
  ]);

  const exported = dataFrameToSharedColumns(df);
  assert.equal(exported.length, 3);
  assert.deepEqual(exported.columns.a.toArray(), [10, 20, 30]);
});

test("summarizeSharedColumn respects nullMask", () => {
  const storage = SharedStorage.fromValues([10, 20, 30, 40], "float64");
  const view = createSharedColumnView(storage, { offset: 0, length: 4, nullMask: [0, 1, 0, 0] });
  const summary = summarizeSharedColumn(view);
  assert.equal(summary.count, 3);
  assert.equal(summary.nulls, 1);
  assert.equal(summary.min, 10);
  assert.equal(summary.max, 40);
  assert.ok(Math.abs(summary.mean - (70 / 3)) < 1e-9);
});
