import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { ptp, count_nonzero, lexsort } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { DataFrame } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

describe('numpy ptp / count_nonzero / lexsort', () => {
  it('ptp', () => assert.equal(ptp([1, 9, 3]), 8));
  it('count_nonzero', () => assert.equal(count_nonzero([0, 1, 0, 2]), 2));
  it('lexsort primary last key', () => {
    // keys: secondary [0,1,0,1], primary [3,2,1,0] → order by primary: 3,2,1,0
    assert.deepEqual(lexsort([[0, 1, 0, 1], [3, 2, 1, 0]]).toArray(), [3, 2, 1, 0]);
  });
});

describe('scipy iqr', () => {
  it('iqr of 1..10', () => {
    assert.ok(Math.abs(scipy.stats.iqr([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) - 4.5) < 1e-12);
  });
});

describe('dataframe info / memory_usage', () => {
  it('info string', () => {
    const df = new DataFrame({ a: [1, 2], b: ['x', 'y'] });
    const s = df.info();
    assert.ok(s.includes('2 rows'));
    assert.ok(s.includes('float64') || s.includes('a:'));
  });
  it('memory_usage total', () => {
    const m = new DataFrame({ a: [1, 2, 3] }).memory_usage();
    assert.ok(m.__total__ > 0);
  });
});

describe('polars round / isNull', () => {
  it('round preserves null', () => {
    const df = lazy(fromRecords([{ v: 1.26 }, { v: null }]))
      .withColumns(col('v').round(1).alias('r'), col('v').isNull().alias('n'))
      .collect();
    assert.equal(df.get('r').at(0), 1.3);
    assert.equal(df.get('r').at(1), null);
    assert.equal(df.get('n').at(1), true);
  });
});
