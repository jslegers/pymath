#!/usr/bin/env node
/** Deterministic randomized groupby differential suite against installed pandas. */
import { execFileSync } from 'node:child_process';
import { DataFrame } from '../src/science/dataframe.js';
const count = Number(process.env.PYMATH_PANDAS_FUZZ_CASES ?? 5000);
let seed = 0x7a11cafe;
const rand = n => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed % n; };
const cases = Array.from({ length: count }, () => {
  const rows = 4 + rand(35);
  return Array.from({ length: rows }, () => ({ region: `r${rand(5)}`, product: `p${rand(7)}`, value: rand(2001) - 1000 }));
});
const expected = JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', ['scripts/pandas-fuzz-oracle.py'], { input: JSON.stringify(cases), encoding: 'utf8', maxBuffer: 128 * 1024 * 1024 }));
for (let i = 0; i < count; i++) {
  const actual = new DataFrame(cases[i]).groupby(['region', 'product']).sum().toRecords();
  const normalize = rows => rows.map(r => [r.region, r.product, r.value_sum]).sort((a,b) => `${a[0]}|${a[1]}`.localeCompare(`${b[0]}|${b[1]}`));
  if (JSON.stringify(normalize(actual)) !== JSON.stringify(normalize(expected[i]))) throw new Error(`pandas groupby mismatch at case ${i}`);
}
console.log(`Passed ${count} deterministic pandas multi-key groupby differential cases.`);
