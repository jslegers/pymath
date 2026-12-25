import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { polyfit, polyval, argwhere, cov, full_like, asarray } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';

describe('polyfit / polyval', () => {
  it('fits quadratic', () => {
    const x = [0, 1, 2, 3, 4];
    const y = x.map((t) => 2 * t * t + 3 * t + 1);
    const c = polyfit(x, y, 2).toArray();
    assert.ok(Math.abs(c[0] - 2) < 1e-8);
    assert.ok(Math.abs(c[1] - 3) < 1e-8);
    assert.ok(Math.abs(c[2] - 1) < 1e-8);
    const pred = polyval(c, x).toArray();
    for (let i = 0; i < y.length; i++) assert.ok(Math.abs(pred[i] - y[i]) < 1e-6);
  });
});

describe('argwhere / full_like / cov', () => {
  it('argwhere finds nonzeros', () => {
    const a = argwhere([0, 5, 0, 2]);
    assert.deepEqual(a.toArray(), [[1], [3]]);
  });
  it('full_like shape', () => {
    const f = full_like(asarray([[1, 2], [3, 4]]), 9);
    assert.deepEqual(f.toArray(), [[9, 9], [9, 9]]);
  });
  it('cov symmetric', () => {
    const C = cov([[1, 2, 3], [2, 4, 6]]).toArray();
    assert.ok(Math.abs(C[0][1] - C[1][0]) < 1e-12);
  });
});

describe('ttest_rel / cdist', () => {
  it('ttest_rel on identical pairs is ~0', () => {
    const r = scipy.stats.ttest_rel([1, 2, 3, 4], [1, 2, 3, 4]);
    assert.ok(Math.abs(r.statistic) < 1e-12);
  });
  it('cdist shape', () => {
    const D = scipy.spatial.distance.cdist([[0, 0]], [[3, 4], [0, 0]]);
    assert.equal(D.length, 1);
    assert.equal(D[0].length, 2);
    assert.equal(D[0][0], 5);
    assert.equal(D[0][1], 0);
  });
});
