/**
 * pymath v32 — corrcoef, weighted average, SEM, windows, clip
 * Run: node examples/v32-stats-windows.mjs
 */
import { corrcoef, average, cov } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { Series } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

const x = [1, 2, 3, 4, 5];
const y = [2, 1, 4, 3, 6];
console.log('corrcoef\n', corrcoef(x, y).toArray());
console.log('cov\n', cov([x, y]).toArray());
console.log('weighted avg', average(x, { weights: [1, 1, 1, 1, 5] }));
console.log('SEM', scipy.stats.sem(x), 'variation', scipy.stats.variation(x));
console.log('windows', {
  hann: scipy.signal.windows.hann(8).map((v) => +v.toFixed(3)),
  hamming: scipy.signal.windows.hamming(8).map((v) => +v.toFixed(3)),
});
console.log('clip', new Series([-5, 0, 3, 9]).clip({ lower: 0, upper: 5 }).toArray());

const cities = lazy(fromRecords([
  { city: 'Amsterdam' },
  { city: 'Brussels' },
  { city: 'Antwerp' }
]))
  .withColumns(
    col('city').strSlice(0, 3).alias('prefix'),
    col('city').strReplaceAll('a', '@').alias('anon')
  )
  .collect();
console.log(cities.toRecords());
