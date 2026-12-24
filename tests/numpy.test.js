import test from 'node:test';
import assert from 'node:assert/strict';
import np, { array, arange, zeros, ones, add, multiply, mean, sum, matmul } from '../src/science/ndarray.js';

test('NumPy-style construction, shape, reshape and transpose', () => {
  const a = array([[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(a.shape, [2, 3]);
  assert.deepEqual(a.reshape(3, 2).toArray(), [[1, 2], [3, 4], [5, 6]]);
  assert.deepEqual(a.transpose().toArray(), [[1, 4], [2, 5], [3, 6]]);
});
test('NumPy-style broadcasting and reductions', () => {
  const a = array([[1, 2, 3], [4, 5, 6]]);
  assert.deepEqual(add(a, [10, 20, 30]).toArray(), [[11, 22, 33], [14, 25, 36]]);
  assert.equal(sum(a), 21);
  assert.deepEqual(mean(a, 0).toArray(), [2.5, 3.5, 4.5]);
  assert.deepEqual(a.max(1).toArray(), [3, 6]);
});
test('NumPy-style factories, elementwise operations and matrix multiplication', () => {
  assert.deepEqual(arange(1, 5).toArray(), [1, 2, 3, 4]);
  assert.deepEqual(zeros([2, 2]).toArray(), [[0, 0], [0, 0]]);
  assert.deepEqual(ones([2]).toArray(), [1, 1]);
  assert.deepEqual(multiply([1, 2], 3).toArray(), [3, 6]);
  assert.deepEqual(matmul([[1, 2], [3, 4]], [[2, 0], [1, 2]]).toArray(), [[4, 4], [10, 8]]);
  assert.equal(np.sqrt(9).item(), 3);
});
test('variance and standard deviation handle one-dimensional axis reductions', () => {
  assert.equal(np.var([1, 2, 3], 0), 2 / 3);
  assert.ok(Math.abs(np.std([1, 2, 3], 0) - Math.sqrt(2 / 3)) < 1e-12);
});
