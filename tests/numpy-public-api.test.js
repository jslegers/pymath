import test from "node:test";
import assert from "node:assert/strict";
import np, { NDArray, Random, array, asarray, zeros, ones, full, arange, linspace, eye } from "../src/science/ndarray.js";

test("NDArray factories and metadata", () => {
  const z = zeros([2, 3], "float32");
  assert.equal(z.dtype, "float32");
  assert.deepEqual(z.shape, [2, 3]);
  assert.equal(z.size, 6);

  const o = ones([2, 2], "int32");
  assert.deepEqual(o.toArray(), [[1, 1], [1, 1]]);

  const f = full([2], 7);
  assert.deepEqual(f.toArray(), [7, 7]);

  const id = eye(3);
  assert.deepEqual(id.toArray(), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);

  const ls = linspace(0, 1, 5);
  assert.deepEqual(ls.toArray(), [0, 0.25, 0.5, 0.75, 1]);

  const a = array([[1, 2], [3, 4]]);
  assert.equal(asarray(a), a);
  assert.throws(() => array([[1, 2], [3]]), RangeError);
});

test("NDArray elementwise, broadcasting, reductions, and transforms", () => {
  const a = arange(1, 7).reshape(2, 3);
  assert.deepEqual(np.subtract(a, 1).toArray(), [[0, 1, 2], [3, 4, 5]]);
  assert.deepEqual(np.divide(a, 2).toArray(), [[0.5, 1, 1.5], [2, 2.5, 3]]);
  assert.deepEqual(np.power([2, 3], 2).toArray(), [4, 9]);
  assert.deepEqual(np.maximum([1, 5], [3, 2]).toArray(), [3, 5]);
  assert.deepEqual(np.minimum([1, 5], [3, 2]).toArray(), [1, 2]);
  assert.deepEqual(np.negative([1, -2]).toArray(), [-1, 2]);
  assert.deepEqual(np.clip([0, 5, 10], 2, 8).toArray(), [2, 5, 8]);
  assert.equal(np.prod([1, 2, 3, 4]), 24);
  assert.equal(np.argmax([10, 50, 30]), 1);
  assert.equal(np.argmin([10, 50, 30]), 0);
  assert.equal(np.percentile([1, 2, 3, 4], 50), 2.5);
  assert.deepEqual(np.diff([1, 4, 9]).toArray(), [3, 5]);
  assert.deepEqual(np.trace([[1, 2], [3, 4]]), 5);
  assert.deepEqual(np.vstack([[1, 2], [3, 4]]).shape, [2, 2]);
  assert.deepEqual(np.hstack([[1], [2]]).shape, [1, 2]);
  assert.deepEqual(np.zerosLike([[1, 2]]).toArray(), [[0, 0]]);
  assert.deepEqual(np.onesLike([[1, 2]]).toArray(), [[1, 1]]);
  assert.equal(np.all([1, 2, 3]), true);
  assert.equal(np.any([0, 0, 1]), true);
});

test("Random reproducibility and NPY round-trip", () => {
  const rng1 = new Random(123);
  const rng2 = np.default_rng(123);
  assert.deepEqual(rng1.uniform(0, 10, [3]).toArray(), rng2.uniform(0, 10, [3]).toArray());
  assert.equal(rng1.normal(0, 1, [4]).shape[0], 4);
  assert.equal(rng1.integers(0, 5, [3]).dtype, "int32");
  assert.equal(rng1.permutation(4).length, 4);

  const arr = array([[1.5, 2.5], [3.5, 4.5]], { dtype: "float32" });
  const encoded = arr.toNpy();
  const decoded = NDArray.fromNpy(encoded);
  assert.equal(decoded.dtype, "float32");
  assert.deepEqual(decoded.toArray(), arr.toArray());
});
