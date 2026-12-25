import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { nanargmax, nanargmin, vectorize } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { DataFrame, crosstab } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

describe('numpy nanarg / vectorize', () => {
  it('nanargmax skips NaN', () => {
    assert.equal(nanargmax([1, NaN, 7, 3]), 2);
    assert.equal(nanargmin([1, NaN, 7, -2]), 3);
  });
  it('vectorize maps', () => {
    const f = vectorize((x) => x + 1);
    assert.deepEqual(f([1, 2, 3]).toArray(), [2, 3, 4]);
  });
});

describe('scipy energy circmean kde', () => {
  it('energy distance zero for identical', () => {
    assert.ok(Math.abs(scipy.stats.energy_distance([1, 2, 3], [1, 2, 3])) < 1e-12);
  });
  it('circmean near 0 for wrap-around', () => {
    const m = scipy.stats.circmean([0.05, 2 * Math.PI - 0.05]);
    assert.ok(Math.abs(m) < 0.1 || Math.abs(m - 2 * Math.PI) < 0.1);
  });
  it('kde positive at center', () => {
    const kde = scipy.stats.gaussian_kde([0, 1, 2, 3, 4]);
    assert.ok(kde.pdf(2) > 0);
  });
});

describe('pandas pipe / crosstab', () => {
  it('pipe chains', () => {
    const df = new DataFrame({ a: [1, 5, 3] });
    const out = df.pipe((d) => d.nlargest(1, 'a'));
    assert.equal(out.toRecords()[0].a, 5);
  });
  it('crosstab counts', () => {
    const ct = crosstab(['x', 'x', 'y'], ['a', 'b', 'a']);
    const rec = ct.toRecords();
    assert.ok(rec.length >= 2);
  });
});

describe('polars isDuplicated quantile', () => {
  it('flags duplicates', () => {
    const df = lazy(fromRecords([{ v: 1 }, { v: 1 }, { v: 2 }]))
      .withColumns(col('v').isDuplicated().alias('d'))
      .collect();
    const flags = df.get('d').toArray();
    assert.deepEqual(flags, [true, true, false]);
  });
});
