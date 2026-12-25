/**
 * pymath v37 — pandas & Polars feature-completeness tour
 */
import { Series, DataFrame, get_dummies, cut, qcut } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';

const s = new Series([10, null, 30, null, 50], { name: 'x' });
console.log('interpolate', s.interpolate().toArray());
console.log('expanding mean', s.interpolate().expanding().mean().toArray());
console.log('isin', s.isin([10, 50]).toArray());

const df = new DataFrame({
  city: ['Paris', 'Lyon', 'Paris', 'Nice'],
  temp: [12, 18, 11, 22],
});
console.log('sort_values', df.sort_values('temp', { ascending: false }).toRecords());
console.log('dummies', get_dummies(df, { columns: ['city'] }).toRecords());
console.log('cut temp', cut(df.get('temp'), [0, 15, 25], { labels: ['cool', 'warm'] }).toArray());

const long = lazy(fromRecords(df.toRecords()))
  .withRowCount('i')
  .melt({ idVars: ['i', 'city'], valueVars: ['temp'] })
  .collect();
console.log('melt', long.toRecords());
