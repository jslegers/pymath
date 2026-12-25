import test from 'node:test';
import assert from 'node:assert/strict';
import { array, nanquantile, nanmedian, quantile } from '../src/science/ndarray.js';
import { DataFrame, Series } from '../src/science/dataframe.js';

test('NumPy nanquantile and nanmedian ignore NaN and respect strided views', () => {
  const base = array([1, NaN, 3, 5, NaN, 9]);
  const view = base.slice({ start: 0, stop: 6, step: 2 });
  assert.equal(nanquantile(view, 0.5), 2);
  assert.equal(nanmedian(array([1, NaN, 3, 5])), 3);
  assert.equal(nanquantile(array([NaN, NaN]), 0.5), NaN);
  assert.ok(Number.isNaN(quantile(array([1, NaN, 3]), 0.5))); 
});

test('pandas Series shift, diff, quantile and rank preserve index', () => {
  const s = new Series([10, 20, 20, 40], { index: ['a', 'b', 'c', 'd'], name: 'v' });
  assert.deepEqual(s.shift(1).toArray(), [null, 10, 20, 20]);
  assert.deepEqual(s.diff().toArray(), [null, 10, 0, 20]);
  assert.equal(s.quantile(0.5), 20);
  assert.deepEqual(s.rank().toArray(), [1, 2.5, 2.5, 4]);
  assert.deepEqual(s.rank({ method: 'dense' }).toArray(), [1, 2, 2, 3]);
  assert.deepEqual(s.shift(-1).index, ['a', 'b', 'c', 'd']);
});

test('pandas DataFrame melt produces tidy long-form rows', () => {
  const df = new DataFrame([{ city: 'A', jan: 2, feb: 3 }, { city: 'B', jan: 4, feb: 5 }]);
  assert.deepEqual(df.melt({ idVars: ['city'], valueVars: ['jan', 'feb'] }).toRecords(), [
    { city: 'A', variable: 'jan', value: 2 }, { city: 'A', variable: 'feb', value: 3 },
    { city: 'B', variable: 'jan', value: 4 }, { city: 'B', variable: 'feb', value: 5 }
  ]);
});

test('pandas GroupBy supports median, standard deviation, nunique and first/last', () => {
  const df = new DataFrame([{ g: 'a', x: 1 }, { g: 'a', x: 3 }, { g: 'a', x: 3 }, { g: 'b', x: 8 }]);
  const rows = df.groupby('g').agg({ x: ['median', 'std', 'nunique', 'first', 'last'] }).toRecords();
  assert.deepEqual(rows[0], { g: 'a', x_median: 3, x_std: Math.sqrt(8 / 9), x_nunique: 2, x_first: 1, x_last: 3 });
  assert.equal(rows[1].x_median, 8);
});
