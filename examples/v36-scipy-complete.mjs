/**
 * pymath v36 — SciPy feature-completeness tour
 * Run: node examples/v36-scipy-complete.mjs
 */
import { scipy } from '../src/science/scipy.js';

const x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
console.log('skew', scipy.stats.skew(x), 'kurtosis', scipy.stats.kurtosis(x));
console.log('JB', scipy.stats.jarque_bera(x));
console.log('ANOVA', scipy.stats.f_oneway([1, 2, 3], [2, 3, 5], [9, 10, 12]));
console.log('chi2', scipy.stats.chi2_contingency([[50, 10], [20, 30]]));

console.log('cholesky', scipy.linalg.cholesky([[25, 15], [15, 18]]));
console.log('rank', scipy.linalg.matrix_rank([[1, 2, 3], [2, 4, 6], [1, 0, 1]]));

const sig = Array.from({ length: 64 }, (_, i) => Math.sin((2 * Math.PI * 4 * i) / 64) + (i === 20 ? 3 : 0));
console.log('peaks', scipy.signal.find_peaks(sig, { height: 1.5 }));
console.log('medfilt spike', scipy.signal.medfilt([0, 0, 10, 0, 0], 3));

console.log('softmax', scipy.special.softmax([2.0, 1.0, 0.1]));
console.log('expit(2)', scipy.special.expit(2));
console.log('FFT len', scipy.fft.fft(sig.slice(0, 16)).length);
