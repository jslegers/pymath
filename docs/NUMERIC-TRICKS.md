# Numeric tricks & low-level helpers

`import { popcount, approxExp, pcg32, RingBuffer, toSoA } from 'pymath/numeric-tricks'`

Portable JavaScript adaptations of patterns from *Hacker's Delight*, PCG/SplitMix, Lemire range reduction, and SoA layouts.

## Bit-twiddling
| API | Notes |
|-----|--------|
| `popcount` / `clz` / `ctz` | 32-bit |
| `lowestSetBit` / `bitReverse32` | |
| `nextPow2` / `isPow2` | |

## Branchless / arithmetic
`min2`, `max2`, `clamp`, `signum`, `addOverflowsInt32` (limited)

## Approximate math
`fastInvSqrt` (Quake + 1 Newton), `fastSqrt`, `approxExp`, `approxLog`, `approxLog2`, `approxSigmoid`

## PRNGs
`xorshift32`, `splitmix64`, `pcg32`, helpers `float01`, `normal01`

## Hashing (non-crypto)
`fxhash32`, `fxhashStr`, `wyhash32` (compact mixer)

## Range reduction
`fastRange32` / `fastRange` — Lemire-style multiply-high (prefer over `%` on hot paths)

## Layout
| API | Notes |
|-----|--------|
| `RingBuffer` | Power-of-two capacity, mask indexing |
| `toSoA` / `fromSoA` / `mapSoA` | Structure-of-arrays for numeric fields |
| `createArrayPool` | Small typed-array pool |

## Caveat
Modern JS engines, WASM, and WebGPU already optimize many straightforward loops. Measure before replacing clear code with bit tricks. These helpers avoid undefined-behavior pointer games and stay within safe JS semantics.
