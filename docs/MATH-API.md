# Math API reference

Generated from the public numerical helper modules. The main package entry point also exposes JavaScript's standard `Math` functions, constants `e`, `pi`, `tau`, `inf`, and `nan`, plus degree/radian conversion and floating-point predicates.

## Integer helpers

| API | Kind | Description |
|---|---|---|
| `comb` | Function | Return the number of k-combinations of n items. |
| `factorial` | Function | Return n factorial; accepts safe integers and BigInt. |
| `gcd` | Function | Return the greatest common divisor of the supplied integers. |
| `isqrt` | Function | Return the integer square root of a nonnegative integer. |
| `lcm` | Function | Return the least common multiple of the supplied integers. |
| `perm` | Function | Return the number of ordered k-permutations of n items. |

## Floating-point helpers

| API | Kind | Description |
|---|---|---|
| `dist` | Function | Return the Euclidean distance between two points. |
| `fmod` | Function | Return the remainder using JavaScript remainder semantics. |
| `fsum` | Function | Accurately sum an iterable of JavaScript numbers. |
| `hypot` | Function | Return the Euclidean norm of the supplied coordinates. |
| `isclose` | Function | Compare two numbers using relative and absolute tolerances. |
| `modf` | Function | Split a number into fractional and integral parts. |

## Python-compatible math helpers

| API | Kind | Description |
|---|---|---|
| `acos` | Function | Return the inverse cosine. |
| `acosh` | Function | Return the inverse hyperbolic cosine. |
| `asin` | Function | Return the inverse sine. |
| `atanh` | Function | Return the inverse hyperbolic tangent. |
| `erf` | Function | Return the Gaussian error function. |
| `erfc` | Function | Return the complementary error function. |
| `exp2` | Function | Return 2 raised to x. |
| `fabs` | Function | Return the absolute value of a real number. |
| `fma` | Function | Return x*y+z, using Math.fma when available. |
| `frexp` | Function | Decompose a number into a fraction and a base-two exponent. |
| `gamma` | Function | Return the gamma function. |
| `ldexp` | Function | Multiply a number by a power of two. |
| `lgamma` | Function | Return the natural logarithm of the absolute gamma function. |
| `log10` | Function | Return the base-ten logarithm. |
| `log1p` | Function | Return log(1+x), preserving precision for small x. |
| `log2` | Function | Return the base-two logarithm. |
| `nextafter` | Function | Step toward y by a requested number of representable values. |
| `pow` | Function | Raise x to the power y with math-compatible domain checks. |
| `prod` | Function | Return the product of an iterable. |
| `remainder` | Function | Return the IEEE-style remainder using ties-to-even quotient rounding. |
| `sumprod` | Function | Return the sum of pairwise products from two iterables. |
| `ulp` | Function | Return the spacing to the next representable number at x. |

## Additional top-level Math exports

The package default export includes the native functions `acos`, `acosh`, `asin`, `asinh`, `atan`, `atan2`, `atanh`, `cbrt`, `ceil`, `cos`, `cosh`, `exp`, `expm1`, `floor`, `log`, `log10`, `log1p`, `log2`, `pow`, `sin`, `sinh`, `sqrt`, `tan`, `tanh`, `trunc`, and `abs`. It also provides `degrees`, `radians`, `copysign`, `isfinite`, `isinf`, `isnan`, and `backend` (WASM loading and batch operations).
