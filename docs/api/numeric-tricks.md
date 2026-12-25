# Numeric tricks API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/numeric_tricks.js`.

Bit ops, approx math, PRNGs, hashing, RingBuffer, SoA, array pool.

## Module `src/science/numeric_tricks.js`

Bit-twiddling, approximate math, PRNGs, hashing, and layout helpers for high-throughput numerical code in JS / WASM targets. Inspired by Hacker's Delight, PCG/SplitMix, Lemire range reduction, and SoA patterns — adapted to portable JavaScript (no UB pointer tricks). Benchmark on your target runtime; JITs and WASM may already auto-vectorize simple loops, and branchless forms are not always faster.

### Exports

- `RingBuffer`
- `absFast`
- `addOverflowsInt32`
- `approxExp`
- `approxLog`
- `approxLog2`
- `approxSigmoid`
- `bitReverse32`
- `clamp`
- `clz`
- `createArrayPool`
- `ctz`
- `fastInvSqrt`
- `fastRange`
- `fastRange32`
- `fastSqrt`
- `float01`
- `fromSoA`
- `fxhash32`
- `fxhashStr`
- `isPow2`
- `lowestSetBit`
- `mapSoA`
- `max2`
- `min2`
- `nextPow2`
- `normal01`
- `numericTricks`
- `pcg32`
- `popcount`
- `signum`
- `splitmix64`
- `toSoA`
- `wyhash32`
- `xorshift32`

### Documented symbols (from JSDoc)

#### `popcount`

Bit-twiddling, approximate math, PRNGs, hashing, and layout helpers for high-throughput numerical code in JS / WASM targets. Inspired by Hacker's Delight, PCG/SplitMix, Lemire range reduction, and SoA patterns — adapted to portable JavaScript (no UB pointer tricks). Benchmark on your target runtime; JITs and WASM may already auto-vectorize simple loops, and branchless forms are not always faster. / // --------------------------------------------------------------------------- // Bit operations (32-bit integer domain unless noted) // --------------------------------------------------------------------------- /** Population count (Hamming weight) for 32-bit int.

#### `clz`

Count leading zeros (32-bit).

#### `ctz`

Count trailing zeros (32-bit).

#### `lowestSetBit`

Isolate lowest set bit.

#### `bitReverse32`

Bit reverse (32-bit).

#### `nextPow2`

Next power of two >= x (x > 0).

#### `isPow2`

Check power of two.

#### `min2`

Branchless min for numbers (NaN-unsafe).

#### `max2`

Branchless max for numbers (integer-friendly; for floats prefer Math.max).

#### `clamp`

Clamp without branching on comparison chains.

#### `signum`

Sign as -1, 0, +1.

#### `absFast`

Branchless absolute value for 32-bit signed int pattern on floats via Math.

#### `addOverflowsInt32`

True if a+b would overflow signed 32-bit range (Hacker's Delight style).

#### `fastRange32`

Map 32-bit random x into [0, n) without modulo. Lemire: (x * n) >>> 32  (using 53-bit mul approximation in JS). For cryptographic use, prefer rejection sampling; this is for sim/hash tables.

#### `fastRange`

64-bit-ish range reduction using JS number (53-bit mantissa). Good when n * x fits comfortably in float precision.

#### `fastInvSqrt`

Quake-style fast inverse square root (1 Newton iteration).

#### `approxExp`

Approximate exp for moderate range via range reduction + polynomial. Accurate to ~1e-5 relative for x in [-5, 5]; outside clamps.

#### `approxLog`

Approximate log for x > 0 via frexp-style exponent extract + poly.

#### `approxSigmoid`

Approximate sigmoid via clamp + poly (audio/ML-friendly).

#### `pcg32`

PCG XSH RR 32/64 (simplified 32-bit state for JS speed).

#### `float01`

Uniform float in [0, 1) from a uint32 generator.

#### `normal01`

Box-Muller normal using provided uint32 generator.

#### `fxhash32`

FxHash-style mix for 32-bit integers.

#### `fxhashStr`

Hash a string with FxHash-like rolling mix.

#### `wyhash32`

Wyhash-inspired 32-bit mix for byte arrays / typed arrays. Not the full Wyhash-64 algorithm — a compact non-crypto mixer.

#### `RingBuffer`

Fixed-capacity ring buffer of numbers or objects. Single-threaded by default; capacity forced to power of two for mask indexing.

#### `toSoA`

Build a Structure-of-Arrays from an array of objects and field names. Returns { field: Float64Array | Array, length }.

#### `fromSoA`

Convert SoA back to array of row objects.

#### `mapSoA`

Apply a kernel to aligned SoA columns (lane-oriented). kernel(i, cols...) writes results into out columns if provided.

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
