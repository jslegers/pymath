#!/usr/bin/env node
/** Thousands of deterministic elementwise/broadcasting comparisons against real NumPy. */
import { execFileSync } from 'node:child_process';
import { NDArray, add } from '../src/science/ndarray.js';
const count = Number(process.env.PYMATH_FUZZ_CASES ?? 2500);
let seed = 0x51f15e;
const rand = n => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed % n; };
const cases = Array.from({ length: count }, () => {
  const n = 1 + rand(16), a = Array.from({ length: n }, () => rand(2001) - 1000);
  const b = Array.from({ length: rand(2) ? 1 : n }, () => rand(2001) - 1000);
  return { a, b };
});
const oracle = JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', ['scripts/differential-fuzz-oracle.py'], { input: JSON.stringify({ cases }), encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }));
for (let i = 0; i < count; i++) {
  const actual = add(NDArray.array(cases[i].a), NDArray.array(cases[i].b)).toArray();
  if (JSON.stringify(actual) !== JSON.stringify(oracle[i])) throw new Error(`NumPy mismatch at case ${i}: ${JSON.stringify(actual)} != ${JSON.stringify(oracle[i])}`);
}
console.log(`Passed ${count} deterministic NumPy differential broadcasting cases.`);
