import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  logspace, geomspace, trapz, nanpercentile, bincount, histogram,
  broadcast_to, atleast_2d, unique, convolve
} from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { col, lazy, fromRecords } from '../src/science/polars.js';

describe('numpy v25', () => {
  it('logspace and geomspace', () => {
    assert.deepEqual(logspace(0, 2, 3).toArray(), [1, 10, 100]);
    const g = geomspace(1, 100, 3).toArray();
    assert.ok(Math.abs(g[0] - 1) < 1e-10);
    assert.ok(Math.abs(g[2] - 100) < 1e-8);
  });
  it('trapz / nanpercentile / broadcast', () => {
    assert.equal(trapz([0, 1, 4], [0, 1, 2]), 3);
    assert.equal(nanpercentile([1, NaN, 3], 50), 2);
    assert.deepEqual(broadcast_to([7], [2, 2]).toArray(), [[7, 7], [7, 7]]);
    assert.equal(atleast_2d([1, 2]).shape[0], 1);
  });
  it('histogram density and bincount', () => {
    const [c] = histogram([0, 1, 2, 3], { bins: 2, range: [0, 4] });
    assert.equal(c.toArray().reduce((s, x) => s + x, 0), 4);
    assert.deepEqual(bincount([0, 0, 2], { minlength: 3 }).toArray(), [2, 0, 1]);
  });
});

describe('scipy ks_2samp', () => {
  it('identical samples have small D', () => {
    const r = scipy.stats.ks_2samp([1, 2, 3, 4], [1, 2, 3, 4]);
    assert.ok(r.statistic < 1e-12);
  });
  it('separated samples have larger D', () => {
    const r = scipy.stats.ks_2samp([1, 2, 3], [10, 11, 12]);
    assert.ok(r.statistic > 0.9);
  });
});

describe('polars cumsum diff', () => {
  it('cumsum and diff', () => {
    const df = lazy(fromRecords([{ v: 1 }, { v: 2 }, { v: 3 }]))
      .withColumns(
        col('v').cumsum().alias('cs'),
        col('v').diff(1).alias('d')
      )
      .collect();
    assert.deepEqual(df.get('cs').toArray(), [1, 3, 6]);
    assert.equal(df.get('d').toArray()[0], null);
    assert.equal(df.get('d').toArray()[1], 1);
    assert.equal(df.get('d').toArray()[2], 1);
  });
});

describe('regressions', () => {
  it('unique bare and convolve still work', () => {
    assert.deepEqual(unique([2, 1, 2]).toArray(), [1, 2]);
    assert.deepEqual(convolve([1, 1], [1, 1]).toArray(), [1, 2, 1]);
  });
});
