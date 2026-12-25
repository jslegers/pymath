import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { searchsorted, digitize, asarray } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { linalg } from '../src/science/advanced.js';

describe('searchsorted / digitize', () => {
  it('searchsorted left', () => {
    assert.deepEqual(searchsorted([1, 2, 3, 4, 5], [0.5, 2, 5, 6]).toArray(), [0, 1, 4, 5]);
  });
  it('digitize', () => {
    assert.deepEqual(digitize([0.2, 6.4, 3.0, 1.6], [0, 1, 2.5, 4, 10]).toArray(), [1, 4, 3, 2]);
  });
});

describe('mannwhitneyu / welch', () => {
  it('mannwhitneyu separates distributions', () => {
    const r = scipy.stats.mannwhitneyu([1, 2, 3, 4], [20, 21, 22, 23]);
    assert.ok(r.pvalue < 0.05);
  });
  it('welch peaks near tone frequency', () => {
    const n = 256;
    const freq = 8 / n;
    const x = Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 8 * i / n));
    const { f, Pxx } = scipy.signal.welch(x, { nperseg: 128 });
    const peak = Pxx.indexOf(Math.max(...Pxx));
    assert.ok(Math.abs(f[peak] - freq) < 0.02 || Math.abs(f[peak] - 8 / 128) < 0.05);
  });
});

describe('linalg.pinv', () => {
  it('tall matrix left inverse property', () => {
    const A = asarray([[1, 0], [0, 1], [1, 1]]);
    const Ap = linalg.pinv(A);
    // Ap @ A ≈ I
    const n = A.shape[1];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let k = 0; k < A.shape[0]; k++) s += Ap.get(i, k) * A.get(k, j);
        assert.ok(Math.abs(s - (i === j ? 1 : 0)) < 1e-8);
      }
    }
  });
});
