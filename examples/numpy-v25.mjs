/**
 * pymath v25 — logspace, geomspace, trapz, broadcast, histogram
 * Run: node examples/numpy-v25.mjs
 */
import {
  logspace, geomspace, trapz, nanpercentile, histogram, bincount,
  broadcast_to, atleast_2d, meshgrid
} from '../src/science/ndarray.js';

console.log('logspace(0,3,4)', logspace(0, 3, 4).toArray());
console.log('geomspace(1,8,4)', geomspace(1, 8, 4).toArray().map((x) => +x.toFixed(6)));
console.log('trapz parabola', trapz([0, 1, 4, 9], null, 1));
console.log('nanpercentile', nanpercentile([1, 2, NaN, 4, 5], [0, 50, 100]).toArray());

const [counts, edges] = histogram(
  Array.from({ length: 1000 }, (_, i) => Math.sin(i / 17)),
  { bins: 8, density: true }
);
console.log('hist density sum*width ≈', counts.toArray().reduce((s, c, i) => {
  const w = edges.toArray()[i + 1] - edges.toArray()[i];
  return s + c * w;
}, 0).toFixed(3));

console.log('bincount', bincount([0, 1, 1, 2, 2, 2]).toArray());
console.log('broadcast_to', broadcast_to([1, 2], [3, 2]).toArray());
console.log('atleast_2d', atleast_2d([9, 8, 7]).toArray());
