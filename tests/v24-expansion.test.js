import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { unique, convolve, moving_average } from '../src/science/ndarray.js';
import { periodogram, fft, ifft } from '../src/science/fft.js';
import { scipy } from '../src/science/scipy.js';
import { col, lazy, fromRecords } from '../src/science/polars.js';

describe('numpy unique / convolve / moving_average', () => {
  it('unique with counts', () => {
    const r = unique([1, 2, 1, 3], { return_counts: true });
    assert.deepEqual(r.values.toArray(), [1, 2, 3]);
    assert.deepEqual(r.counts.toArray(), [2, 1, 1]);
  });
  it('unique bare still returns array', () => {
    assert.deepEqual(unique([3, 1, 2]).toArray(), [1, 2, 3]);
  });
  it('convolve full', () => {
    assert.deepEqual(convolve([1, 2, 3], [0, 1]).toArray(), [0, 1, 2, 3]);
  });
  it('moving_average length preserved', () => {
    const m = moving_average([1, 2, 3, 4], 2);
    assert.equal(m.size, 4);
  });
});

describe('fft periodogram roundtrip', () => {
  it('ifft(fft(x)) ≈ x for power-of-two', () => {
    const x = [1, 0, -1, 0, 0.5, 0, -0.5, 0];
    const y = ifft(fft(x)).map((z) => z.re);
    for (let i = 0; i < x.length; i++) assert.ok(Math.abs(y[i] - x[i]) < 1e-10);
  });
  it('periodogram positive', () => {
    const p = periodogram([1, 2, 3, 4]);
    assert.ok(p.every((v) => v >= 0));
  });
});

describe('scipy bootstrap ewma filters', () => {
  it('bootstrap CI contains mean for symmetric data', () => {
    const data = [1, 2, 3, 4, 5];
    const b = scipy.stats.bootstrap(data, (a) => a.reduce((s, x) => s + x, 0) / a.length, {
      n_resamples: 300,
      confidence_level: 0.9
    });
    assert.ok(b.confidence_interval[0] <= 3 && b.confidence_interval[1] >= 3);
  });
  it('ewma and gaussian_filter1d', () => {
    const e = scipy.stats.ewma([1, 1, 1], { alpha: 0.5 });
    assert.equal(e.length, 3);
    const g = scipy.signal.gaussian_filter1d([0, 1, 0], 0.5);
    assert.ok(g[1] > g[0]);
  });
});

describe('polars rollingMean lag', () => {
  it('rolling mean and lag', () => {
    const df = lazy(fromRecords([{ v: 1 }, { v: 2 }, { v: 3 }, { v: 4 }]))
      .withColumns(
        col('v').rollingMean(2).alias('rm'),
        col('v').lag(1).alias('lag1')
      )
      .collect();
    const rm = df.get('rm').toArray();
    assert.equal(rm[0], 1);
    assert.equal(rm[1], 1.5);
    assert.equal(rm[3], 3.5);
    const lag = df.get('lag1').toArray();
    assert.equal(lag[0], null);
    assert.equal(lag[1], 1);
  });
});
