# Scalar Math & Scientific API

Back to [Core Features Reference](CORE-FEATURES.md).

## Python `math` Parity

- **Constants:** `e`, `pi`, `tau`, `inf`, `nan`.
- **Trigonometric & hyperbolic:** `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `degrees`, `radians`, `hypot`, `dist`.
- **Exponents, logs & powers:** `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `pow`, `sqrt`, `cbrt`.
- **Rounding, signs & IEEE-754 helpers:** `ceil`, `floor`, `trunc`, `fabs`, `copysign`, `fmod`, `remainder`, `modf`, `frexp`, `ldexp`, `isfinite`, `isinf`, `isnan`, `ulp`, `nextafter`, `fma`.
- **Summation & products:** `fsum` (Neumaier compensated summation), `sumprod`, `prod`.
- **Special functions:** `erf`, `erfc`, `gamma`, `lgamma` (approximations; verify precision for sensitive workloads).

## Integer Combinatorics (`Number` & `BigInt`)

- `factorial`, `gcd`, `lcm`, `isqrt`, `comb`, `perm` (with explicit guards against mixing `BigInt` and `Number` where disallowed).

## Scientific Modules

- **`Matrix` (`src/science/matrix.js`):** Dense row-major matrices, `from`, `zeros`, `identity`, `transpose`, `multiply`, `determinant`, and `solve` (partial-pivoting Gaussian elimination).
- **`Complex` (`src/science/complex.js`):** Immutable complex arithmetic (`add`, `sub`, `mul`, `div`, `abs`, `arg`, `conj`, `exp`, `log`, `sqrt`, `pow`).
- **Quadrature (`src/science/integration.js`):** `integrate` (adaptive Simpson) and `trapezoid`.
- **Interpolation (`src/science/interpolation.js`):** `linear`, `linearTable`, and `cubicHermite`.
- **Statistics (`src/science/statistics.js`):** `mean`, `median`, `variance`, `stdev`, `quantile`, `covariance`, `correlation`, `mode`.
- **FFT (`src/science/fft.js`):** Radix-2 Cooley-Tukey `fft` and `ifft` (requires power-of-two lengths).
