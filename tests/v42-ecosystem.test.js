import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { DeviceArray, device_put, devices, jax, cupy, grad, vmap } from '../src/science/device_array.js';
import { DataArray, xarray } from '../src/science/xarray.js';
import { zarr, MemoryStore } from '../src/science/zarr.js';
import { dask, from_array, delayed } from '../src/science/dask.js';
import { symbols, Rational, verifyFloat, sympy, Expr } from '../src/science/sympy.js';

describe('jax/cupy device arrays', () => {
  it('devices and device_put', async () => {
    const info = devices();
    assert.equal(info.cpu, true);
    const a = await device_put([1, 2, 3], 'cpu');
    assert.equal(a.device, 'cpu');
    const host = await a.device_get();
    assert.ok(host);
  });
  it('grad and vmap', () => {
    const g = grad((x) => x[0] * x[0] + x[1]);
    const gv = g([3, 4]);
    assert.ok(Math.abs(gv[0] - 6) < 1e-4);
    const mapped = vmap((row) => row[0] + row[1])({ data: [1, 2, 3, 4], shape: [2, 2] });
    assert.deepEqual(mapped, [3, 7]);
  });
  it('cupy namespace', () => {
    assert.equal(typeof cupy.cuda.is_available(), 'boolean');
    const a = cupy.asarray([1, 2]);
    assert.ok(a instanceof DeviceArray);
  });
});

describe('xarray DataArray', () => {
  it('coords sel mean', () => {
    const da = new DataArray([1, 2, 3, 4], {
      dims: ['x', 'y'],
      coords: { x: ['a', 'b'], y: [10, 20] },
    });
    // shape inference: 4 elements with 2 dims needs explicit shape — use 2x2
    const da2 = new DataArray({ data: [1, 2, 3, 4], shape: [2, 2] }, {
      dims: ['x', 'y'],
      coords: { x: ['a', 'b'], y: [10, 20] },
    });
    assert.equal(da2.dims.length, 2);
    const m = da2.mean('y');
    assert.equal(m.values[0], 1.5);
    const s = da2.sel({ x: 'b' });
    assert.ok(s.size >= 1);
  });
});

describe('zarr chunked store', () => {
  it('create write read', () => {
    const store = new MemoryStore();
    const z = zarr.create([4], { chunks: [2], store, path: 't' });
    z.fromArray([1, 2, 3, 4]);
    assert.equal(z.get(0), 1);
    assert.equal(z.get(3), 4);
    assert.deepEqual(Array.from(z.toArray()), [1, 2, 3, 4]);
    const z2 = zarr.open_array(store, 't');
    assert.deepEqual(Array.from(z2.toArray()), [1, 2, 3, 4]);
  });
});

describe('dask lazy arrays', () => {
  it('map sum compute', () => {
    const a = from_array([1, 2, 3, 4], [2]);
    const b = a.map((x) => x * 2);
    assert.deepEqual(Array.from(b.compute()), [2, 4, 6, 8]);
    assert.equal(a.sum().compute(), 10);
  });
  it('delayed', () => {
    const d = delayed((x, y) => x + y, 2, 3);
    assert.equal(d.compute(), 5);
  });
});

describe('sympy exact verification', () => {
  it('rationals and symbols', () => {
    const [x, y] = symbols('x y');
    const e = x.add(y).mul(Rational.from(2));
    assert.equal(e.evalf({ x: 1, y: 2 }), 6);
    const r = new Rational(1, 3).add(new Rational(1, 6));
    assert.equal(r.toString(), '1/2');
  });
  it('verifyFloat', () => {
    const [x] = symbols('x');
    const e = x.pow(2).add(1);
    const v = verifyFloat(e, 5.0, { x: 2 });
    assert.equal(v.ok, true);
    assert.equal(v.exact, 5);
  });
});
