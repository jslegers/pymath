/**
 * pymath v24 — bootstrap, EWMA, Gaussian smooth, spatial distances
 * Run: node examples/scipy-signal-v24.mjs
 */
import { scipy } from '../src/science/scipy.js';

const data = [2.1, 1.9, 2.0, 2.2, 1.8, 2.05, 1.95];
const boot = scipy.stats.bootstrap(data, (a) => a.reduce((s, x) => s + x, 0) / a.length, {
  n_resamples: 500,
  confidence_level: 0.9
});
console.log('mean bootstrap CI', boot.confidence_interval, 'se', boot.standard_error.toFixed(4));

console.log('ewma', scipy.stats.ewma(data, { alpha: 0.4 }).map((x) => +x.toFixed(3)));
console.log('gaussian smooth', scipy.signal.gaussian_filter1d([0, 0, 0, 5, 0, 0, 0], 1).map((x) => +x.toFixed(3)));

const X = [[0, 0], [1, 0], [0, 1], [1, 1]];
console.log('pdist euclidean', scipy.spatial.distance.pdist(X).map((x) => +x.toFixed(3)));
