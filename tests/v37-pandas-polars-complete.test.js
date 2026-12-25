import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { Series, DataFrame, get_dummies, cut, qcut } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

describe('pandas Series', () => {
  it('isin interpolate expanding', () => {
    assert.deepEqual(new Series([1, 2, 3]).isin([2]).toArray(), [false, true, false]);
    assert.deepEqual(new Series([1, null, 3]).interpolate().toArray(), [1, 2, 3]);
    assert.deepEqual(new Series([1, 2, 3]).expanding().sum().toArray(), [1, 3, 6]);
  });
  it('astype equals copy', () => {
    const s = new Series([1, 2]);
    assert.deepEqual(s.astype('string').toArray(), ['1', '2']);
    assert.equal(s.equals(s.copy()), true);
  });
});

describe('pandas DataFrame', () => {
  it('sort_values reindex', () => {
    const df = new DataFrame({ a: [1, 3, 2] });
    assert.deepEqual(df.sort_values('a', { ascending: false }).get('a').toArray(), [3, 2, 1]);
    assert.equal(df.reindex([0, 5], { fill_value: -1 }).get('a').at(1), -1);
  });
  it('get_dummies cut qcut', () => {
    const df = new DataFrame({ c: ['a', 'b', 'a'] });
    const d = get_dummies(df, { columns: ['c'] });
    assert.ok(d.columns.some((x) => x.includes('a')));
    assert.equal(cut([1, 2, 3, 4], 2).length, 4);
    assert.equal(qcut([1, 2, 3, 4, 5, 6], 3).length, 6);
  });
});

describe('polars', () => {
  it('shift rename melt withRowCount', () => {
    const out = lazy(fromRecords([{ x: 1 }, { x: 2 }, { x: 3 }]))
      .withColumns(col('x').shift(1).alias('prev'))
      .collect();
    assert.equal(out.get('prev').at(0), null);
    assert.equal(out.get('prev').at(1), 1);

    const melted = lazy(fromRecords([{ id: 1, a: 10, b: 20 }]))
      .withRowCount('rn')
      .rename({ a: 'A' })
      .melt({ idVars: ['id', 'rn'], valueVars: ['A', 'b'] })
      .collect();
    assert.equal(melted.length, 2);
    assert.ok(melted.columns.includes('variable'));
  });
});
