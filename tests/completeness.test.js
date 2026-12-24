import test from "node:test";
import assert from "node:assert/strict";
import { np, DataFrame } from "../src/index.js";

test("expanded NumPy helpers work", () => {
  assert.deepEqual(np.sort([3, 1, 2]).toArray(), [1, 2, 3]);
  assert.deepEqual(np.argsort([30, 10, 20]).toArray(), [1, 2, 0]);
  assert.deepEqual(np.unique([2, 1, 2, 3, 1]).toArray(), [1, 2, 3]);
  assert.deepEqual(np.squeeze([[[1], [2]]]).shape, [2]);
  assert.deepEqual(np.expandDims([1, 2], 0).shape, [1, 2]);
  assert.deepEqual(np.repeat([1, 2], 2).toArray(), [1, 1, 2, 2]);
  assert.deepEqual(np.tile([1, 2], 2).toArray(), [1, 2, 1, 2]);
  assert.deepEqual(np.flip([1, 2, 3]).toArray(), [3, 2, 1]);
  assert.deepEqual(np.roll([1, 2, 3], 1).toArray(), [3, 1, 2]);
  assert.deepEqual(np.nonzero([0, 5, 0, 2]).toArray(), [1, 3]);
  assert.equal(np.countNonzero([0, 5, 0, 2]), 2);
  assert.deepEqual(np.cumprod([1, 2, 3, 4]).toArray(), [1, 2, 6, 24]);
  assert.equal(np.median([1, 5, 3]), 3);
  assert.equal(np.allclose([1, 2], [1, 2.0000001]), true);
  assert.equal(np.arrayEqual([1, 2], [1, 2]), true);
  assert.deepEqual(np.outer([1, 2], [3, 4]).toArray(), [[3, 4], [6, 8]]);
  assert.equal(np.inner([1, 2], [3, 4]), 11);
  assert.deepEqual(np.cross([1, 0, 0], [0, 1, 0]).toArray(), [0, 0, 1]);
});

test("expanded pandas DataFrame helpers work", () => {
  const df = new DataFrame([
    { k: "a", x: 1, y: 2 },
    { k: "a", x: 1, y: 2 },
    { k: "b", x: 2, y: 4 },
  ]);
  assert.deepEqual(df.rename({ x: "val" }).columns, ["k", "val", "y"]);
  assert.equal(df.dropDuplicates().length, 2);
  assert.equal(df.sample(2, { seed: 42 }).length, 2);
  assert.deepEqual(df.assign({ z: (d) => d.get("x").toArray().map((v) => v * 10) }).get("z").toArray(), [10, 10, 20]);
  assert.deepEqual(df.nunique(), { k: 2, x: 2, y: 2 });
  assert.deepEqual(df.cumsum(["x"]).get("x").toArray(), [1, 2, 4]);
  const corr = df.corr();
  assert.ok(Math.abs(corr.get("y").at(0) - 1) < 1e-12);
});
