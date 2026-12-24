import test from "node:test";
import assert from "node:assert/strict";
import { hypotBatch, polynomialBatch, matmulBatch } from "../src/wasm/backend.js";
import {
  encodeArrayJSON,
  decodeArrayJSON,
  encodeDataFrameJSON,
  decodeDataFrameJSON,
  toArrowInterchange,
  fromArrowInterchange,
} from "../src/science/serialization.js";
import { DataFrame } from "../src/science/dataframe.js";
import { array } from "../src/science/ndarray.js";

test("WASM/JS fallback batch kernels", async () => {
  assert.equal(await hypotBatch([3, 4]), 5);
  const poly = await polynomialBatch([1, 2, 3], [0, 1, 2]);
  assert.deepEqual(Array.from(poly), [1, 6, 17]);
  const mm = await matmulBatch([1, 2, 3, 4], [2, 0, 1, 2], 2, 2, 2);
  assert.deepEqual(Array.from(mm), [4, 4, 10, 8]);
});

test("serialization helpers round-trip arrays, DataFrames, and Arrow descriptors", () => {
  const arr = array([1, 2, 3], { dtype: "float64" });
  const restoredArr = decodeArrayJSON(encodeArrayJSON(arr));
  assert.deepEqual(restoredArr.toArray(), [1, 2, 3]);

  const df = new DataFrame([{ a: 1, b: "x" }, { a: 2, b: "y" }]);
  const restoredCols = decodeDataFrameJSON(encodeDataFrameJSON(df, { orient: "columns" }));
  assert.deepEqual(restoredCols.toRecords(), df.toRecords());
  assert.throws(() => encodeDataFrameJSON(df, { orient: "invalid" }), TypeError);

  const arrow = toArrowInterchange(df);
  assert.deepEqual(fromArrowInterchange(arrow).toRecords(), df.toRecords());
});
