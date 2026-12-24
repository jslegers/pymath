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

test('dtype casting, shared slicing views and advanced indexing copies', () => {
  const a = np.array([[1, 2, 3], [4, 5, 6]], { dtype: 'int32' });
  assert.equal(a.dtype, 'int32');
  const view = a.slice({}, { start: 1, stop: 3 });
  view.set(0, 0, 22);
  assert.equal(a.get(0, 1), 22);
  const picked = a.slice([1, 0], {});
  picked.set(0, 0, 88);
  assert.equal(a.get(1, 0), 4);
  assert.deepEqual(picked.toArray(), [[88, 5, 6], [1, 22, 3]]);
  assert.deepEqual(a.astype('float32').shape, [2, 3]);
});
test('N-D matmul, einsum, seeded random and NPY serialization', () => {
  assert.deepEqual(np.matmul([1, 2], [[1, 2], [3, 4]]).toArray(), [7, 10]);
  assert.deepEqual(np.matmul([[[1, 2], [3, 4]]], [[[1], [2]]]).toArray(), [[[5], [11]]]);
  assert.deepEqual(np.einsum('ij,jk->ik', [[1, 2], [3, 4]], [[2, 0], [1, 2]]).toArray(), [[4, 4], [10, 8]]);
  assert.deepEqual(np.default_rng(42).random([4]).toArray(), np.default_rng(42).random([4]).toArray());
  const a = np.array([[1, 2], [3, 4]], { dtype: 'int16' });
  const restored = np.decodeNPY(np.encodeNPY(a));
  assert.equal(restored.dtype, 'int16');
  assert.deepEqual(restored.toArray(), a.toArray());
});

test('optional BLAS adapter is used by 2-D matmul and can be reset', async () => {
  const { registerAccelerationBackend, clearAccelerationBackends, getAccelerationInfo } = await import('../src/science/performance.js');
  registerAccelerationBackend({ blas: ({ a, b, m, n, k }) => {
    const out = new Float64Array(m * n);
    for (let i = 0; i < m; i++) for (let p = 0; p < k; p++) for (let j = 0; j < n; j++) out[i * n + j] += a[i * k + p] * b[p * n + j];
    return out;
  }});
  assert.equal(getAccelerationInfo().backend, 'blas');
  assert.deepEqual(np.matmul([[1, 2]], [[3], [4]]).toArray(), [[11]]);
  clearAccelerationBackends();
  assert.equal(getAccelerationInfo().backend, 'javascript');
});
