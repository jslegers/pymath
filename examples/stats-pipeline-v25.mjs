/**
 * pymath v25 — small stats pipeline: KS test, bootstrap, EWMA, smooth
 * Run: node examples/stats-pipeline-v25.mjs
 */
import { scipy } from '../src/science/scipy.js';

const control = Array.from({ length: 40 }, (_, i) => 10 + Math.sin(i) * 0.5);
const treatment = Array.from({ length: 40 }, (_, i) => 11.2 + Math.sin(i + 0.3) * 0.5);

const ks = scipy.stats.ks_2samp(control, treatment);
console.log('KS two-sample', { D: +ks.statistic.toFixed(4), p: +ks.pvalue.toFixed(4) });

const boot = scipy.stats.bootstrap(
  treatment,
  (a) => a.reduce((s, x) => s + x, 0) / a.length,
  { n_resamples: 400, confidence_level: 0.95 }
);
console.log('treatment mean CI', boot.confidence_interval.map((x) => +x.toFixed(3)));

const series = treatment.map((v, i) => v + (i > 20 ? 0.8 : 0));
console.log('ewma tail', scipy.stats.ewma(series, { alpha: 0.25 }).slice(-5).map((x) => +x.toFixed(3)));
console.log('gaussian smooth mid', scipy.signal.gaussian_filter1d(series, 2).slice(18, 25).map((x) => +x.toFixed(3)));
