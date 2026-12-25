/**
 * pymath v24 — NumPy unique/counts, convolve, moving average, FFT periodogram
 * Run: node examples/numpy-v24.mjs
 */
import { unique, convolve, moving_average, asarray } from '../src/science/ndarray.js';
import { periodogram, fftfreq, rfft } from '../src/science/fft.js';

const u = unique([3, 1, 2, 1, 3, 3], { return_counts: true, return_index: true });
console.log('unique values', u.values.toArray());
console.log('counts', u.counts.toArray());
console.log('first indices', u.indices.toArray());

console.log('convolve', convolve([1, 2, 3], [0, 1, 0.5], 'full').toArray());
console.log('moving_average', moving_average([1, 2, 3, 4, 5], 3).toArray());

// tone + noise power spectrum
const n = 64;
const signal = Array.from({ length: n }, (_, i) => Math.sin((2 * Math.PI * 4 * i) / n));
const power = periodogram(signal);
const freqs = fftfreq(n).slice(0, power.length);
const peak = power.indexOf(Math.max(...power));
console.log('periodogram peak bin', peak, 'freq', freqs[peak]);
