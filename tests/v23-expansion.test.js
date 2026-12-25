/**
 * v23 expansion regression tests — SciPy stats/signal/spatial, Polars expr methods.
 */
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { scipy } from '../src/science/scipy.js';
import { col, lazy, fromRecords } from '../src/science/polars.js';

const { stats, integrate, optimize, signal, spatial, special, interpolate } = scipy;

describe('scipy.stats v23', () => {
  it('describe returns core moments', () => {
    const d = stats.describe([1, 2, 3, 4, 5]);
    assert.equal(d.n, 5);
    assert.equal(d.mean, 3);
    assert.equal(d.min, 1);
    assert.equal(d.max, 5);
  });

  it('pearsonr / spearmanr / kendalltau', () => {
    const x = [1, 2, 3, 4, 5];
    const y = [2, 4, 6, 8, 10];
    const p = stats.pearsonr(x, y);
    assert.ok(Math.abs(p.statistic - 1) < 1e-12);
    const s = stats.spearmanr(x, y);
    assert.ok(Math.abs(s.statistic - 1) < 1e-12);
    const k = stats.kendalltau(x, y);
    assert.ok(Math.abs(k.statistic - 1) < 1e-12);
  });

  it('ttest_1samp and ttest_ind', () => {
    const t1 = stats.ttest_1samp([1, 2, 3, 4, 5], 3);
    assert.ok(Number.isFinite(t1.statistic));
    const t2 = stats.ttest_ind([1, 2, 3], [4, 5, 6]);
    assert.ok(t2.statistic < 0);
  });

  it('chisquare, rankdata, norm, summaries', () => {
    const chi = stats.chisquare([10, 10, 10]);
    assert.ok(chi.statistic < 1e-12);
    const ranks = stats.rankdata([3, 1, 2]);
    assert.deepEqual(ranks, [3, 1, 2]);
    assert.ok(Math.abs(stats.norm.cdf(0) - 0.5) < 1e-8);
    assert.ok(Math.abs(stats.norm.ppf(0.5)) < 1e-9);

    assert.ok(stats.iqr([1, 2, 3, 4, 5, 6, 7, 8, 9]) > 0);
    assert.equal(stats.mode([1, 2, 2, 3]).mode, 2);
    assert.ok(Math.abs(stats.gmean([1, 4]) - 2) < 1e-12);
  });
});

describe('scipy.integrate / optimize / interpolate', () => {
  it('trapezoid and simpson', () => {
    assert.ok(Math.abs(integrate.trapezoid([0, 1, 4], [0, 1, 2]) - 3) < 1e-12);
    assert.ok(integrate.simpson([0, 1, 4, 9, 16], null, 1) > 0);
  });

  it('quad approximates integral', () => {
    const value = integrate.quad((t) => t * t, 0, 1);
    assert.ok(Math.abs(value - 1 / 3) < 1e-6);
    const full = integrate.quad((t) => t * t, 0, 1, { full_output: true });
    assert.ok(Math.abs(full.value - 1 / 3) < 1e-6);
  });


  it('minimize_scalar finds minimum', () => {
    const r = optimize.minimize_scalar((x) => (x - 3) ** 2, { bounds: [0, 6] });
    assert.ok(Math.abs(r.x - 3) < 1e-4);
  });

  it('curve_fit recovers linear params', () => {
    const { p, success } = optimize.curve_fit(
      (t, a, b) => a * t + b,
      [1, 2, 3, 4],
      [3, 5, 7, 9],
      [1, 0]
    );
    assert.ok(success);
    assert.ok(Math.abs(p[0] - 2) < 1e-3);
    assert.ok(Math.abs(p[1] - 1) < 1e-3);
  });

  it('interp1d linear', () => {
    const f = interpolate.interp1d([0, 2], [0, 4]);
    assert.equal(f(1), 2);
  });
});

describe('scipy.signal / spatial / special', () => {
  it('convolve and correlate', () => {
    const c = signal.convolve([1, 2, 3], [0, 1]);
    assert.deepEqual(c, [0, 1, 2, 3]);
    const r = signal.correlate([1, 2, 3], [0, 1]);
    assert.ok(Array.isArray(r) && r.length >= 3);
  });

  it('distances', () => {
    assert.equal(spatial.distance.euclidean([0, 0], [3, 4]), 5);
    assert.ok(Math.abs(spatial.distance.cosine([1, 0], [1, 0])) < 1e-12);
    assert.equal(spatial.distance.cityblock([1, 1], [4, 5]), 7);
  });

  it('special functions', () => {
    assert.ok(Math.abs(special.gamma(5) - 24) < 1e-9);
    assert.equal(special.comb(5, 2), 10);
    assert.ok(Number.isFinite(special.logsumexp([1, 2, 3])));
  });
});

describe('polars expr v23', () => {
  it('new expression methods', () => {
    const df = lazy(fromRecords([
      { name: 'Alice', score: 12 },
      { name: 'Bob', score: 7 },
      { name: 'Ann', score: 15 }
    ]))
      .filter(col('score').gt(8))
      .withColumns(
        col('name').startsWith('A').alias('a'),
        col('score').clip(0, 10).alias('clipped'),
        col('score').pow(2).alias('sq')
      )
      .collect();
    assert.ok(df.length >= 2);
    const names = df.get('name').toArray();
    assert.ok(names.includes('Alice') || names.includes('Ann'));
  });
});
