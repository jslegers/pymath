/**
 * pymath v28 — pandas Series/DataFrame + Polars lazy ops
 * Run: node examples/pandas-polars-v28.mjs
 */
import { Series, DataFrame } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';
import { scipy } from '../src/science/scipy.js';

const scores = new Series([88, 92, 75, 92, 88, 100, 75]);
console.log('value_counts', scores.value_counts().toArray(), 'idx', scores.value_counts().index);
console.log('nlargest 3', scores.nlargest(3).toArray());
console.log('pct_change', scores.pct_change().toArray().map((x) => (x == null ? null : +x.toFixed(3))));
console.log('ewm span=3', scores.ewm({ span: 3 }).toArray().map((x) => +x.toFixed(2)));

const df = new DataFrame({
  city: ['Brussels', 'Antwerp', 'Ghent', 'Liège', 'Bruges'],
  pop: [1200, 500, 250, 200, 120]
});
console.log('nlargest cities', df.nlargest(3, 'pop').toRecords());

const lazyOut = lazy(fromRecords([
  { team: 'A', pts: 10 },
  { team: 'B', pts: null },
  { team: 'A', pts: 14 },
  { team: 'C', pts: 8 },
  { team: 'B', pts: 11 }
]))
  .dropNulls()
  .sort('pts', { descending: true })
  .head(3)
  .collect();
console.log('lazy top', lazyOut.toRecords());

console.log('entropy bits', +scipy.stats.entropy([0.25, 0.25, 0.25, 0.25], null, { base: 2 }).toFixed(4));
