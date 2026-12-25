/**
 * pymath v27 — polyfit/polyval, covariance, cdist, paired t-test
 * Run: node examples/poly-and-distance-v27.mjs
 */
import { polyfit, polyval, cov, argwhere } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';

const x = [0, 1, 2, 3, 4, 5];
const y = x.map((t) => 0.5 * t * t - t + 2);
const coef = polyfit(x, y, 2);
console.log('polyfit coeffs (high→low)', coef.toArray().map((v) => +v.toFixed(6)));
console.log('polyval at 2.5', +polyval(coef, 2.5).toFixed(6));

const samples = [
  [1.0, 1.1, 0.9, 1.05],
  [2.0, 2.2, 1.8, 2.1],
  [0.5, 0.4, 0.6, 0.55]
];
console.log('cov matrix', cov(samples).toArray().map((r) => r.map((v) => +v.toFixed(4))));

const cities = [[0, 0], [3, 4], [6, 0]];
console.log('cdist to origin-ish', scipy.spatial.distance.cdist(cities, [[0, 0]]));

const before = [120, 115, 130, 125, 118];
const after = [110, 112, 118, 119, 111];
console.log('paired t-test', scipy.stats.ttest_rel(before, after));

console.log('argwhere mask', argwhere([0, 0, 7, 0, 3]).toArray());
