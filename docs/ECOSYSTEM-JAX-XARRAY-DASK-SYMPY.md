# Ecosystem compatibility: JAX/CuPy, xarray, Zarr, Dask, SymPy

JavaScript **API-inspired** layers — not full Python ports. They share pymath’s NDArray / WebGPU stack and are useful for placement, labeled/chunked data, and exact verification.

## JAX / CuPy — device arrays

```js
import { jax, cupy, device_put, grad, vmap } from 'pymath/jax';

const a = await device_put([1, 2, 3], 'cpu');
const info = jax.devices(); // { cpu, gpu, list }

const g = grad(x => x[0] ** 2 + x[1]);
g([3, 4]); // ≈ [6, 1]

cupy.cuda.is_available(); // WebGPU probe
```

| Feature | Support |
|---------|---------|
| `device_put` / `device_get` | yes |
| GPU ops via WebGPU | add/mul/matmul when available |
| `grad` | finite differences |
| `vmap` | serial map over leading axis |
| JIT / XLA / CUDA kernels | **no** |

## xarray — labeled arrays

```js
import { DataArray } from 'pymath/xarray';

const da = new DataArray({ data: [1, 2, 3, 4], shape: [2, 2] }, {
  dims: ['x', 'y'],
  coords: { x: ['a', 'b'], y: [10, 20] },
});
da.sel({ x: 'b' });
da.mean('y');
```

## Zarr — chunked store

```js
import { zarr, MemoryStore } from 'pymath/zarr';

const store = new MemoryStore();
const z = zarr.create([8], { chunks: [4], store });
z.fromArray([...Array(8).keys()]);
z.get(3);
z.toArray();
```

In-memory Map store; no full codec/compressor pipeline.

## Dask — lazy chunked arrays

```js
import { from_array, delayed } from 'pymath/dask';

const a = from_array([1, 2, 3, 4], [2]);
a.map(x => x * 2).compute();
a.sum().compute();
delayed((x, y) => x + y, 1, 2).compute();
```

Task graph + `compute()`; optional `to_zarr()`.

## SymPy — exact vs float

```js
import { symbols, Rational, verifyFloat } from 'pymath/sympy';

const [x] = symbols('x');
const e = x.pow(2).add(1);
verifyFloat(e, 5, { x: 2 }); // { ok: true, exact: 5, ... }
new Rational(1, 3).add(new Rational(1, 6)).toString(); // "1/2"
```

Rationals, symbols, +, -, *, /, **; `verifyFloat` for numerical checks. Not a full CAS.
