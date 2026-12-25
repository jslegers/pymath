import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  identity, tri, tril, triu, rot90, append, delete as npDelete, compress,
  log2, log10, arctan2, floor_divide, greater, logical_and, logical_not,
  nanprod, nanvar, column_stack, hsplit, linalg, heaviside, degrees, swapaxes,
  asarray
} from '../src/science/ndarray.js';

describe('creation / triangular', () => {
  it('identity', () => {
    assert.deepEqual(identity(2).toArray(), [[1, 0], [0, 1]]);
  });
  it('tri lower', () => {
    assert.deepEqual(tri(3).toArray(), [[1, 0, 0], [1, 1, 0], [1, 1, 1]]);
  });
  it('tril/triu', () => {
    const M = [[1, 2], [3, 4]];
    assert.deepEqual(tril(M).toArray(), [[1, 0], [3, 4]]);
    assert.deepEqual(triu(M).toArray(), [[1, 2], [0, 4]]);
  });
});

describe('manipulation', () => {
  it('rot90', () => {
    const r = rot90([[1, 2], [3, 4]]).toArray();
    assert.equal(r.length, 2);
    assert.equal(r[0].length, 2);
  });
  it('append delete compress', () => {
    assert.deepEqual(append([1, 2], [3]).toArray(), [1, 2, 3]);
    assert.deepEqual(npDelete([0, 1, 2, 3], [1]).toArray(), [0, 2, 3]);
    assert.deepEqual(compress([1, 0, 1], [9, 8, 7]).toArray(), [9, 7]);
  });
  it('column_stack hsplit', () => {
    assert.deepEqual(column_stack([[1, 2], [3, 4]]).toArray(), [[1, 3], [2, 4]]);
    const parts = hsplit([[1, 2, 3, 4], [5, 6, 7, 8]], 2);
    assert.equal(parts.length, 2);
  });
});

describe('ufuncs', () => {
  it('log2 log10', () => {
    assert.deepEqual(log2([1, 8]).toArray(), [0, 3]);
    assert.ok(Math.abs(log10([100]).toArray()[0] - 2) < 1e-12);
  });
  it('comparisons and logic', () => {
    assert.deepEqual(greater([1, 3], [2, 2]).toArray(), [0, 1]);
    assert.deepEqual(logical_and([1, 0], [1, 1]).toArray(), [1, 0]);
    assert.deepEqual(logical_not([0, 1]).toArray(), [1, 0]);
  });
  it('floor_divide arctan2 heaviside degrees', () => {
    assert.deepEqual(floor_divide([7, 9], [3, 4]).toArray(), [2, 2]);
    assert.ok(Math.abs(arctan2([0], [1]).toArray()[0]) < 1e-12);
    assert.deepEqual(heaviside([-1, 0, 2], 0.5).toArray(), [0, 0.5, 1]);
    assert.ok(Math.abs(degrees([Math.PI]).toArray()[0] - 180) < 1e-10);
  });
});

describe('nan reductions', () => {
  it('nanprod nanvar', () => {
    assert.equal(nanprod([2, NaN, 4]), 8);
    assert.ok(Number.isFinite(nanvar([1, 2, NaN, 3])));
  });
});

describe('linalg', () => {
  it('det inv solve norm matrix_power', () => {
    assert.ok(Math.abs(linalg.det([[1, 2], [3, 4]]) - (-2)) < 1e-10);
    const inv = linalg.inv([[4, 7], [2, 6]]).toArray();
    assert.ok(Math.abs(inv[0][0] - 0.6) < 1e-10);
    const x = linalg.solve([[3, 1], [1, 2]], [9, 8]).toArray();
    assert.ok(Math.abs(x[0] - 2) < 1e-10 && Math.abs(x[1] - 3) < 1e-10);
    assert.ok(Math.abs(linalg.norm([3, 4]) - 5) < 1e-12);
    assert.deepEqual(linalg.matrix_power([[1, 1], [0, 1]], 3).toArray(), [[1, 3], [0, 1]]);
  });
});
