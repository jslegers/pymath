/**
 * pymath v23 — SciPy-inspired examples
 * Run: node examples/scipy-v23.mjs
 */
import { scipy } from '../src/science/scipy.js';

const { stats, integrate, optimize, signal, spatial, special, interpolate } = scipy;

console.log('=== stats.describe ===');
console.log(stats.describe([1, 2, 2, 3, 4, 5, 5, 5, 6, 9]));

console.log('\n=== correlations ===');
const x = [1, 2, 3, 4, 5];
const y = [2, 4, 5, 4, 5];
console.log('pearsonr', stats.pearsonr(x, y));
console.log('spearmanr', stats.spearmanr(x, y));
console.log('kendalltau', stats.kendalltau(x, y));

console.log('\n=== hypothesis tests ===');
console.log('ttest_1samp', stats.ttest_1samp([1, 2, 3, 4, 5], 3));
console.log('ttest_ind', stats.ttest_ind([1, 2, 3, 4], [2, 3, 4, 5]));
console.log('chisquare', stats.chisquare([16, 18, 16, 14, 12, 12]));

console.log('\n=== distributions & summaries ===');
console.log('norm.cdf(1.96)', stats.norm.cdf(1.96));
console.log('norm.ppf(0.975)', stats.norm.ppf(0.975));
console.log('trim_mean', stats.trim_mean([1, 2, 3, 4, 100], 0.2));
console.log('gmean', stats.gmean([1, 2, 4, 8]));
console.log('iqr', stats.iqr([1, 2, 3, 4, 5, 6, 7, 8, 9]));
console.log('mode', stats.mode([1, 2, 2, 3, 2]));

console.log('\n=== integrate ===');
console.log('trapezoid', integrate.trapezoid([0, 1, 4], [0, 1, 2]));
console.log('simpson', integrate.simpson([0, 1, 4, 9, 16], null, 1));
console.log('quad x^2', integrate.quad((t) => t * t, 0, 1));

console.log('\n=== optimize ===');
const min1d = optimize.minimize_scalar((t) => (t - 3) ** 2, { bounds: [0, 6] });
console.log('minimize_scalar', min1d);
const minNd = optimize.minimize((p) => (p[0] - 1) ** 2 + (p[1] + 2) ** 2, [0, 0]);
console.log('nelder-mead', minNd);
const fit = optimize.curve_fit((t, a, b) => a * t + b, [1, 2, 3, 4], [3, 5, 7, 9], [1, 0]);
console.log('curve_fit linear', fit);

console.log('\n=== signal ===');
console.log('convolve', signal.convolve([1, 2, 3], [0, 1, 0.5]));
console.log('detrend', signal.detrend([1, 3, 5, 7, 9]));

console.log('\n=== spatial.distance ===');
console.log('euclidean', spatial.distance.euclidean([0, 0], [3, 4]));
console.log('cosine', spatial.distance.cosine([1, 0], [0, 1]));
console.log('pdist', spatial.distance.pdist([[0, 0], [1, 0], [0, 1]]));

console.log('\n=== special ===');
console.log('gamma(5)', special.gamma(5));
console.log('comb(10,3)', special.comb(10, 3));
console.log('logsumexp', special.logsumexp([-1, 0, 1]));

console.log('\n=== interpolate ===');
const f = interpolate.interp1d([0, 1, 2], [0, 1, 4]);
console.log('interp1d(1.5)', f(1.5));
const L = interpolate.lagrange([0, 1, 2], [0, 1, 4]);
console.log('lagrange(1.5)', L(1.5));

console.log('\nDone.');
