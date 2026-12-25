/**
 * pymath v26 — digitize, Welch PSD, Mann–Whitney, pinv
 * Run: node examples/dsp-stats-v26.mjs
 */
import { searchsorted, digitize, asarray } from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { linalg } from '../src/science/advanced.js';

console.log('searchsorted', searchsorted([10, 20, 30, 40], [15, 30, 45]).toArray());
console.log('digitize scores', digitize([55, 72, 88, 41], [50, 70, 85, 100]).toArray());

const a = [12.1, 11.8, 12.4, 12.0, 11.9];
const b = [13.5, 13.2, 14.0, 13.8, 13.1];
console.log('Mann–Whitney', scipy.stats.mannwhitneyu(a, b));

const n = 512;
const tone = Array.from({ length: n }, (_, i) =>
  Math.sin((2 * Math.PI * 20 * i) / n) + 0.3 * Math.sin((2 * Math.PI * 50 * i) / n)
);
const { f, Pxx } = scipy.signal.welch(tone, { nperseg: 128, fs: n });
const top = [...Pxx.keys()].sort((i, j) => Pxx[j] - Pxx[i]).slice(0, 3);
console.log('Welch top freqs (Hz)', top.map((i) => +f[i].toFixed(2)));

const A = asarray([[1, 2], [3, 4], [5, 6]]);
const Ap = linalg.pinv(A);
console.log('pinv 3x2 ->', Ap.shape);
