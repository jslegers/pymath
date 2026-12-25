/**
 * pymath v29 — set ops, nan_to_num, Wasserstein, DataFrame pct_change
 * Run: node examples/sets-and-distance-v29.mjs
 */
import {
  nan_to_num, isin, union1d, intersect1d, setdiff1d, setxor1d
} from '../src/science/ndarray.js';
import { DataFrame } from '../src/science/dataframe.js';
import { scipy } from '../src/science/scipy.js';

console.log('nan_to_num', nan_to_num([1, NaN, Infinity, -Infinity], { nan: 0, posinf: 1e6, neginf: -1e6 }).toArray());
console.log('isin', isin(['a', 'b', 'c'], ['b', 'c']).toArray());
console.log('union', union1d([1, 3, 5], [2, 3, 4]).toArray());
console.log('intersect', intersect1d([1, 3, 5], [2, 3, 4]).toArray());
console.log('diff', setdiff1d([1, 3, 5], [3]).toArray());
console.log('xor', setxor1d([1, 3], [3, 4]).toArray());

const a = [0, 1, 2, 3, 4];
const b = [10, 11, 12, 13, 14];
console.log('Wasserstein shift-10', +scipy.stats.wasserstein_distance(a, b).toFixed(4));

const prices = new DataFrame({
  ticker: ['A', 'A', 'A', 'B', 'B', 'B'],
  px: [100, 102, 101, 50, 55, 53]
});
console.log('pct_change', prices.pct_change().toRecords());
