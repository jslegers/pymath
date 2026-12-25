import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  nan_to_num, isin, union1d, intersect1d, setdiff1d, setxor1d
} from '../src/science/ndarray.js';
import { DataFrame } from '../src/science/dataframe.js';
import { scipy } from '../src/science/scipy.js';

describe('numpy set ops / nan_to_num', () => {
  it('nan_to_num', () => {
    const a = nan_to_num([1, NaN, Infinity], { nan: -1, posinf: 99 }).toArray();
    assert.deepEqual(a, [1, -1, 99]);
  });
  it('isin and set ops', () => {
    assert.deepEqual(isin([1, 2, 3], [2]).toArray(), [0, 1, 0]);
    assert.deepEqual(union1d([1, 2], [2, 3]).toArray(), [1, 2, 3]);
    assert.deepEqual(intersect1d([1, 2, 3], [2, 3, 4]).toArray(), [2, 3]);
    assert.deepEqual(setdiff1d([1, 2, 3], [3]).toArray(), [1, 2]);
    assert.deepEqual(setxor1d([1, 2], [2, 3]).toArray(), [1, 3]);
  });
});

describe('wasserstein / df pct_change', () => {
  it('wasserstein identical is 0', () => {
    assert.ok(scipy.stats.wasserstein_distance([1, 2, 3], [1, 2, 3]) < 1e-9);
  });
  it('df pct_change', () => {
    const df = new DataFrame({ x: [10, 20, 30] });
    const p = df.pct_change().toRecords();
    assert.equal(p[0].x, null);
    assert.equal(p[1].x, 1);
  });
});
