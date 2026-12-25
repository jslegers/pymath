# Scalar math API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/core/python-math.js` (+ 2 related modules).

Python-`math`-inspired scalar helpers. Default export is a frozen namespace of functions and constants.

## Module `src/core/python-math.js`

### Exports

- `acos`
- `acosh`
- `asin`
- `atanh`
- `erf`
- `erfc`
- `exp2`
- `fabs`
- `fma`
- `frexp`
- `gamma`
- `ldexp`
- `lgamma`
- `log10`
- `log1p`
- `log2`
- `nextafter`
- `pow`
- `prod`
- `remainder`
- `sumprod`
- `ulp`

### Documented symbols (from JSDoc)

#### `exp2`

Public Math exports: exp2, x, x, r, r.

#### `log2`

Public Math exports: log2, x, x.

#### `log10`

Public Math exports: log10, x, x.

#### `log1p`

Public Math exports: log1p, x, x.

#### `acosh`

Public Math exports: acosh, x, x.

#### `atanh`

Public Math exports: atanh, x, x.

#### `asin`

Public Math exports: asin, x, x.

#### `acos`

Public Math exports: acos, x, x.

#### `pow`

Public Math API: pow.

#### `remainder`

Public Math API: remainder.

#### `frexp`

Public Math API: frexp.

#### `ldexp`

Public Math API: ldexp.

#### `ulp`

Public Math API: ulp.

#### `nextafter`

Public Math API: nextafter.

#### `fma`

Public Math API: fma.

#### `sumprod`

Public Math API: sumprod.

#### `fabs`

Public Math exports: fabs, x.

#### `prod`

Public Math API: prod.

#### `lgamma`

Public Math API: lgamma.

#### `gamma`

Public Math API: gamma.

#### `erf`

Public Math API: erf.

#### `erfc`

Public Math exports: erfc, x.

## Module `src/core/integer.js`

### Exports

- `comb`
- `factorial`
- `gcd`
- `isqrt`
- `lcm`
- `perm`

### Documented symbols (from JSDoc)

#### `factorial`

Return n factorial for safe integers or BigInt.

#### `gcd`

Return the greatest common divisor of integer arguments.

#### `lcm`

Return the least common multiple of integer arguments.

#### `isqrt`

Return the integer square root of a nonnegative integer.

#### `comb`

Return the number of k-combinations of n items.

#### `perm`

Return the number of ordered k-permutations of n items.

## Module `src/core/floating.js`

Accurately sum an iterable of numbers.

### Exports

- `dist`
- `fmod`
- `fsum`
- `hypot`
- `isclose`
- `modf`

### Documented symbols (from JSDoc)

#### `fsum`

Accurately sum an iterable of numbers.

#### `hypot`

Return the Euclidean norm of the supplied coordinates.

#### `dist`

Return the Euclidean distance between two points.

#### `isclose`

Compare numbers using relative and absolute tolerances.

#### `modf`

Split a number into fractional and integral parts.

#### `fmod`

Return the floating-point remainder.

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
