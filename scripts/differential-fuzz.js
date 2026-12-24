#!/usr/bin/env node
/** Deterministic differential fuzzing against real NumPy for broadcast, mixed gather and assignment. */
import { execFileSync } from 'node:child_process';
import { NDArray, add } from '../src/science/ndarray.js';
const count = Number(process.env.PYMATH_FUZZ_CASES ?? 100000);
let seed = 0x51f15e;
const rand = n => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed % n; };
const cases = Array.from({ length: count }, () => {
  const rows = 2 + rand(7), cols = 2 + rand(7);
  const a = Array.from({ length: rows }, () => Array.from({ length: cols }, () => rand(2001) - 1000));
  const bCols = rand(2) ? 1 : cols;
  const b = Array.from({ length: rows }, () => Array.from({ length: bCols }, () => rand(2001) - 1000));
  const n = 1 + rand(Math.min(rows, cols));
  const ri = Array.from({ length: n }, () => rand(rows));
  const ci = Array.from({ length: n }, () => rand(cols));
  const values = Array.from({ length: n }, () => rand(2001) - 1000);
  return { a, b, rows: ri, cols: ci, values };
});
const oracle = JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', ['scripts/differential-fuzz-oracle.py'], { input: JSON.stringify({ cases }), encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 }));
for (let i = 0; i < count; i++) {
  const a = NDArray.array(cases[i].a);
  const actual = {
    add: add(a, NDArray.array(cases[i].b)).toArray(),
    gather: a.getitem(cases[i].rows, cases[i].cols).toArray()
  };
  const assigned = NDArray.array(cases[i].a);
  assigned.setitem(cases[i].rows, cases[i].cols, cases[i].values);
  actual.assigned = assigned.toArray();
  if (JSON.stringify(actual) !== JSON.stringify(oracle[i])) throw new Error(`NumPy mismatch at case ${i}: ${JSON.stringify(actual)} != ${JSON.stringify(oracle[i])}`);
}
console.log(`Passed ${count} deterministic NumPy differential cases (broadcasting, advanced gather and assignment).`);
