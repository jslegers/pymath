/**
 * pymath v31 — KDE, energy distance, vectorize, crosstab, polars duplicates
 * Run: node examples/v31-kitchen-sink.mjs
 */
import { vectorize, nanargmax } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { DataFrame, crosstab } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

const sq = vectorize((x) => x * x);
console.log('vectorize sq', sq([1, 2, 3, 4]).toArray());
console.log('nanargmax', nanargmax([0, NaN, 4, 2]));

const a = [0, 1, 2, 3, 4];
const b = [5, 6, 7, 8, 9];
console.log('energy_distance', +scipy.stats.energy_distance(a, b).toFixed(4));
console.log('wasserstein', +scipy.stats.wasserstein_distance(a, b).toFixed(4));

const kde = scipy.stats.gaussian_kde(a);
console.log('KDE grid', [-1, 0, 2, 4, 6].map((x) => +kde.pdf(x).toFixed(4)));

console.log('crosstab', crosstab(
  ['cat', 'dog', 'cat', 'bird', 'dog'],
  ['A', 'A', 'B', 'B', 'A']
).toRecords());

const ranked = new DataFrame({ score: [10, 30, 20] })
  .pipe((d) => d.nlargest(2, 'score'))
  .pipe((d) => d.head(2));
console.log('pipe nlargest', ranked.toRecords());

const lazyDup = lazy(fromRecords([
  { id: 1, city: 'Paris' },
  { id: 2, city: 'Paris' },
  { id: 3, city: 'Lyon' }
]))
  .withColumns(col('city').isDuplicated().alias('dup_city'))
  .filter(col('dup_city'))
  .collect();
console.log('duplicate cities', lazyDup.toRecords());
