import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { corrcoef, average } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { Series } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

describe('corrcoef / average', () => {
  it('perfect correlation', () => {
    const R = corrcoef([1, 2, 3, 4], [2, 4, 6, 8]).toArray();
    assert.ok(Math.abs(R[0][1] - 1) < 1e-10);
  });
  it('weighted average', () => {
    assert.equal(average([1, 2, 3], { weights: [1, 1, 3] }), 2.4);
  });
});

describe('scipy sem / windows', () => {
  it('sem of range', () => {
    const s = scipy.stats.sem([1, 2, 3, 4, 5]);
    assert.ok(Math.abs(s - Math.sqrt(2.5 / 5)) < 1e-12);
  });
  it('hann window endpoints', () => {
    const w = scipy.signal.windows.hann(5);
    assert.ok(Math.abs(w[0]) < 1e-12);
    assert.ok(Math.abs(w[2] - 1) < 1e-12);
  });
});

describe('series clip / polars strSlice', () => {
  it('clips values', () => {
    assert.deepEqual(new Series([0, 5, 10]).clip({ lower: 1, upper: 8 }).toArray(), [1, 5, 8]);
  });
  it('strSlice', () => {
    const df = lazy(fromRecords([{ t: 'abcd' }]))
      .withColumns(col('t').strSlice(1, 2).alias('mid'))
      .collect();
    assert.equal(df.get('mid').at(0), 'bc');
  });
});
