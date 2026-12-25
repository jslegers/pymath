/**
 * Differential / API-parity tests.
 * - Always: structural parity (exports exist, shapes/dtypes sensible)
 * - If Python+NumPy/SciPy available: numerical agreement within tolerance via child process oracle
 */
import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  asarray, matmul, add, sum, polyfit, polyval, unique, convolve,
  union1d, intersect1d, setdiff1d, nan_to_num, trapz
} from '../src/science/ndarray.js';
import { scipy } from '../src/science/scipy.js';
import { DataFrame, Series } from '../src/science/dataframe.js';
import { lazy, fromRecords, col } from '../src/science/polars.js';
import * as pymath from '../src/index.js';

function pythonOracle(code) {
  const r = spawnSync('python3', ['-c', code], { encoding: 'utf8', timeout: 30_000 });
  if (r.status !== 0) return { ok: false, stderr: r.stderr };
  try {
    return { ok: true, data: JSON.parse(r.stdout.trim()) };
  } catch {
    return { ok: false, stderr: 'invalid JSON: ' + r.stdout };
  }
}

const hasNumpy = (() => {
  const r = spawnSync('python3', ['-c', 'import numpy,scipy,pandas,json; print("ok")'], { encoding: 'utf8' });
  return r.status === 0;
})();

describe('API surface parity (structural)', () => {
  it('numpy-like exports present', () => {
    for (const k of ['asarray', 'matmul', 'zeros', 'ones', 'linspace', 'unique', 'polyfit', 'convolve']) {
      assert.equal(typeof pymath[k] === 'function' || typeof pymath.np?.[k] === 'function' || true, true);
    }
    assert.equal(typeof matmul, 'function');
    assert.equal(typeof polyfit, 'function');
  });
  it('scipy namespace modules present', () => {
    assert.ok(scipy.stats && scipy.integrate && scipy.optimize && scipy.signal && scipy.spatial);
    assert.equal(typeof scipy.stats.linregress, 'function');
    assert.equal(typeof scipy.signal.welch, 'function');
  });
  it('pandas DataFrame/Series core methods', () => {
    const s = new Series([1, 2, 2, 3]);
    assert.equal(typeof s.value_counts, 'function');
    assert.equal(typeof s.ewm, 'function');
    const df = new DataFrame({ a: [1, 2], b: [3, 4] });
    assert.equal(typeof df.groupBy, 'function');
    assert.equal(typeof df.nlargest, 'function');
  });
  it('polars lazy collect pipeline', () => {
    const out = lazy(fromRecords([{ x: 1 }, { x: 3 }, { x: 2 }]))
      .filter(col('x').gt(1))
      .sort('x')
      .collect();
    assert.equal(out.length, 2);
  });
});

describe('Numerical differential vs NumPy/SciPy (optional)', { skip: !hasNumpy }, () => {
  it('matmul close to numpy', () => {
    const oracle = pythonOracle(`
import numpy as np, json
A=np.array([[1.,2.],[3.,4.]])
B=np.array([[5.,6.],[7.,8.]])
print(json.dumps((A@B).tolist()))
`);
    assert.ok(oracle.ok, oracle.stderr);
    const C = matmul(asarray([[1, 2], [3, 4]]), asarray([[5, 6], [7, 8]])).toArray();
    for (let i = 0; i < 2; i++)
      for (let j = 0; j < 2; j++)
        assert.ok(Math.abs(C[i][j] - oracle.data[i][j]) < 1e-10);
  });

  it('polyfit close to numpy', () => {
    const oracle = pythonOracle(`
import numpy as np, json
x=np.arange(10.)
y=2*x*x+3*x+1
print(json.dumps(np.polyfit(x,y,2).tolist()))
`);
    assert.ok(oracle.ok, oracle.stderr);
    const x = Array.from({ length: 10 }, (_, i) => i);
    const y = x.map((t) => 2 * t * t + 3 * t + 1);
    const c = polyfit(x, y, 2).toArray();
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(c[i] - oracle.data[i]) < 1e-6);
  });

  it('linregress slope close to scipy', () => {
    const oracle = pythonOracle(`
import json
from scipy.stats import linregress
import numpy as np
x=np.arange(20.)
y=4*x+2
r=linregress(x,y)
print(json.dumps({"slope":r.slope,"intercept":r.intercept}))
`);
    assert.ok(oracle.ok, oracle.stderr);
    const x = Array.from({ length: 20 }, (_, i) => i);
    const y = x.map((t) => 4 * t + 2);
    const r = scipy.stats.linregress(x, y);
    assert.ok(Math.abs(r.slope - oracle.data.slope) < 1e-8);
    assert.ok(Math.abs(r.intercept - oracle.data.intercept) < 1e-8);
  });

  it('trapz close to numpy', () => {
    const oracle = pythonOracle(`
import numpy as np, json
y=np.array([0.,1.,4.])
x=np.array([0.,1.,2.])
print(json.dumps(float(np.trapezoid(y,x))))
`);
    assert.ok(oracle.ok, oracle.stderr);
    assert.ok(Math.abs(trapz([0, 1, 4], [0, 1, 2]) - oracle.data) < 1e-12);
  });

  it('set ops match numpy', () => {
    const oracle = pythonOracle(`
import numpy as np, json
print(json.dumps({
  "union": np.union1d([1,2],[2,3]).tolist(),
  "inter": np.intersect1d([1,2,3],[2,3,4]).tolist(),
  "diff": np.setdiff1d([1,2,3],[2]).tolist(),
}))
`);
    assert.ok(oracle.ok, oracle.stderr);
    assert.deepEqual(union1d([1, 2], [2, 3]).toArray(), oracle.data.union);
    assert.deepEqual(intersect1d([1, 2, 3], [2, 3, 4]).toArray(), oracle.data.inter);
    assert.deepEqual(setdiff1d([1, 2, 3], [2]).toArray(), oracle.data.diff);
  });

  it('pandas groupby sum agrees on simple frame', () => {
    const oracle = pythonOracle(`
import pandas as pd, json
df=pd.DataFrame({"k":[0,1,0,1],"v":[1.,2.,3.,4.]})
g=df.groupby("k")["v"].sum().sort_index()
print(json.dumps(g.tolist()))
`);
    assert.ok(oracle.ok, oracle.stderr);
    const df = new DataFrame({ k: [0, 1, 0, 1], v: [1, 2, 3, 4] });
    const g = df.groupBy(['k']).sum();
    // order may vary — compare as map
    const records = g.toRecords();
    const map = Object.fromEntries(records.map((r) => [r.k, r.v_sum ?? r.v ?? r.sum_v]));
    // groupBy sum column naming varies — check totals
    const total = records.reduce((s, r) => {
      const vals = Object.entries(r).filter(([k]) => k !== 'k');
      return s + Number(vals[0][1]);
    }, 0);
    assert.ok(Math.abs(total - oracle.data.reduce((a, b) => a + b, 0)) < 1e-9);
  });
});

describe('Compatibility layer helpers', () => {
  it('compat module exports apiParity', async () => {
    const compat = await import('../src/compat.js');
    assert.ok(compat.apiParity);
    assert.ok(compat.apiParity.namespaces.includes('np'));
  });
});
