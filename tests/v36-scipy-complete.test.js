import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { scipy } from '../src/science/scipy.js';

describe('stats extensions', () => {
  it('moment skew kurtosis', () => {
    assert.ok(Math.abs(scipy.stats.moment([1, 2, 3, 4, 5], 2) - 2) < 1e-12);
    assert.ok(Number.isFinite(scipy.stats.skew([1, 2, 3, 10])));
    assert.ok(Number.isFinite(scipy.stats.kurtosis([1, 2, 3, 4, 5])));
  });
  it('f_oneway and jarque_bera', () => {
    const f = scipy.stats.f_oneway([1, 2, 3], [2, 3, 4]);
    assert.ok(f.statistic > 0 && f.pvalue >= 0 && f.pvalue <= 1);
    const jb = scipy.stats.jarque_bera([1, 2, 3, 4, 5, 6]);
    assert.ok(jb.pvalue >= 0 && jb.pvalue <= 1);
  });
  it('chi2_contingency', () => {
    const r = scipy.stats.chi2_contingency([[10, 20], [20, 10]]);
    assert.ok(r.statistic > 0 && r.dof === 1);
  });
});

describe('linalg extensions', () => {
  it('cholesky', () => {
    const L = scipy.linalg.cholesky([[4, 2], [2, 3]]);
    assert.ok(Math.abs(L[0][0] - 2) < 1e-10);
  });
  it('matrix_rank pinv', () => {
    assert.equal(scipy.linalg.matrix_rank([[1, 0], [0, 1]]), 2);
    const p = scipy.linalg.pinv([[1, 2], [3, 4], [5, 6]]);
    assert.equal(p.length, 2);
  });
});

describe('signal extensions', () => {
  it('find_peaks medfilt resample', () => {
    const { peaks } = scipy.signal.find_peaks([0, 1, 0, 2, 0]);
    assert.deepEqual(peaks, [1, 3]);
    assert.deepEqual(scipy.signal.medfilt([1, 9, 1], 3), [1, 1, 1]);
    assert.equal(scipy.signal.resample([0, 1], 3).length, 3);
  });
});

describe('special + fft + spatial', () => {
  it('softmax expit', () => {
    const s = scipy.special.softmax([1, 1]);
    assert.ok(Math.abs(s[0] - 0.5) < 1e-12);
    assert.ok(Math.abs(scipy.special.expit(0) - 0.5) < 1e-12);
  });
  it('fft namespace', () => {
    assert.equal(typeof scipy.fft.fft, 'function');
  });
  it('minkowski', () => {
    assert.ok(Math.abs(scipy.spatial.distance.minkowski([0, 0], [3, 4], 2) - 5) < 1e-12);
  });
});
