import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { Series, DataFrame, from_records, from_dict } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

describe('pandas series extras', () => {
  it('mode idx cum where', () => {
    assert.deepEqual(new Series([1, 2, 2, 3]).mode().toArray(), [2]);
    assert.equal(new Series([3, 1, 2], { index: ['a', 'b', 'c'] }).idxmin(), 'b');
    assert.deepEqual(new Series([1, 2, 4]).cumprod().toArray(), [1, 2, 8]);
    assert.deepEqual(new Series([1, 2, 3]).where([true, false, true], -1).toArray(), [1, -1, 3]);
  });
});

describe('pandas frame extras', () => {
  it('prefix cov from_records', () => {
    const df = new DataFrame({ a: [1, 2], b: [3, 4] });
    assert.deepEqual(df.add_prefix('x_').columns, ['x_a', 'x_b']);
    assert.ok(df.cov().get('a').at(0) > 0);
    assert.equal(from_records([{ a: 1 }]).length, 1);
    assert.equal(from_dict({ a: [1, 2] }).length, 2);
  });
});

describe('polars fill and string', () => {
  it('forwardFill isBetween strLen', () => {
    const df = lazy(fromRecords([{ v: 1 }, { v: null }, { v: 3 }]))
      .withColumns(col('v').forwardFill().alias('f'))
      .collect();
    assert.equal(df.get('f').at(1), 1);
    const b = lazy(fromRecords([{ x: 3 }]))
      .withColumns(col('x').isBetween(1, 5).alias('ok'))
      .collect();
    assert.equal(b.get('ok').at(0), true);
    const s = lazy(fromRecords([{ t: 'abc' }]))
      .withColumns(col('t').strLen().alias('n'))
      .collect();
    assert.equal(s.get('n').at(0), 3);
  });
});
