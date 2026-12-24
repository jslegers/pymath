import test from "node:test";
import assert from "node:assert/strict";
import {
  SharedStorage,
  createSharedColumnView,
  normalizeDtype,
  promoteDtypes,
  seriesToNDArray,
  dataframeToNDArray,
  ndarrayToDataFrame,
  DataFrame,
  Series,
  asarray,
  apiParity,
} from "../src/index.js";

test("SharedStorage supports typed buffers, cloning, and column views", () => {
  const storage = SharedStorage.fromValues([10, 20, 30, 40], "float64");
  assert.equal(storage.dtype, "float64");
  assert.equal(storage.length, 4);
  const view = createSharedColumnView(storage, { offset: 1, length: 2, nullMask: [0, 1, 0, 0] });
  assert.equal(view.get(0), 20);
  assert.equal(view.get(1), null);
  const cloned = storage.clone();
  assert.deepEqual(cloned.toArray(), [10, 20, 30, 40]);
});

test("dtype normalization and promotion rules", () => {
  assert.equal(normalizeDtype("FLOAT32"), "float32");
  assert.equal(promoteDtypes("int32", "float64"), "float64");
  assert.equal(promoteDtypes("int8", "uint8"), "int16");
});

test("DataFrame <-> NDArray parity conversions", () => {
  const df = new DataFrame([
    { a: 1, b: 2 },
    { a: 3, b: 4 },
  ]);
  const arr = dataframeToNDArray(df);
  assert.deepEqual(arr.shape, [2, 2]);
  assert.deepEqual(arr.toArray(), [[1, 2], [3, 4]]);
  const roundTrip = ndarrayToDataFrame(arr, ["a", "b"]);
  assert.deepEqual(roundTrip.toRecords(), [{ a: 1, b: 2 }, { a: 3, b: 4 }]);
  const s = new Series([5, 6, 7], "vals");
  assert.deepEqual(seriesToNDArray(s).toArray(), [5, 6, 7]);
  assert.ok(Array.isArray(apiParity.namespaces));
});
