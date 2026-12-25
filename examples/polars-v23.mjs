/**
 * pymath v23 — Polars-inspired lazy & expression examples
 * Run: node examples/polars-v23.mjs
 */
import { col, lit, lazy, fromRecords, when } from '../src/science/polars.js';

const rows = [
  { city: 'Brussels', value: 4, tag: 'eu' },
  { city: 'Antwerp', value: 12, tag: 'eu' },
  { city: 'Liège', value: 8, tag: 'eu' },
  { city: 'Ghent', value: 3, tag: 'eu' },
  { city: 'Namur', value: null, tag: 'eu' }
];

const result = lazy(fromRecords(rows))
  .filter(col('value').isNotNull().and(col('value').between(4, 12)))
  .withColumns(
    col('city').upper().alias('city_upper'),
    col('city').startsWith('A').alias('starts_a'),
    col('value').clip(0, 10).alias('clipped'),
    col('value').pow(2).alias('value_sq'),
    col('tag').replace('eu', 'Europe').alias('region')
  )
  .select('city', 'city_upper', 'value', 'clipped', 'value_sq', 'starts_a', 'region')
  .sort('value', { descending: true })
  .limit(10)
  .collect();

console.log('Lazy query result:');
console.log(result.toString?.() ?? result);

const grouped = lazy(fromRecords(rows))
  .filter(col('value').isNotNull())
  .groupBy('tag')
  .agg({ value: 'mean' })
  .collect();

console.log('\nGroup mean:');
console.log(grouped.toString?.() ?? grouped);

console.log('\nDone.');
