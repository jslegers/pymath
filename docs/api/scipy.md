# SciPy-inspired API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/scipy.js` (+ 4 related modules).

stats, integrate, optimize, signal, spatial, interpolate, special — pure JS subset.

## Module `src/science/scipy.js`

SciPy-inspired numerical algorithms implemented in portable JavaScript. Expanded in v23: richer stats (t-tests, chi-square, ranks, distributions), signal (convolve/correlate), spatial distances, better optimization & integration, and performance-conscious helpers that avoid needless allocations on typed-array inputs. These are focused, dependency-free implementations — not full SciPy parity.

### Exports

- `fft`
- `integrate`
- `interpolate`
- `linalg`
- `optimize`
- `scipy`
- `signal`
- `spatial`
- `special`
- `stats`

## Module `src/science/fft.js`

FFT utilities. Radix-2 Cooley–Tukey with precomputed twiddle factors for power-of-two lengths; general-length DFT fallback. Performance-oriented: reuses Complex helpers and avoids per-butterfly allocations where possible.

### Exports

- `fft`
- `fft2`
- `fftfreq`
- `ifft`
- `irfft`
- `periodogram`
- `rfft`

### Documented symbols (from JSDoc)

#### `periodogram`

FFT utilities. Radix-2 Cooley–Tukey with precomputed twiddle factors for power-of-two lengths; general-length DFT fallback. Performance-oriented: reuses Complex helpers and avoids per-butterfly allocations where possible. / import { Complex } from './complex.js'; function isPow2(n) { return n > 0 && (n & (n - 1)) === 0; } function bitReverseCopy(a, n) { for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { const tmp = a[i]; a[i] = a[j]; a[j] = tmp; } } } /** In-place radix-2 FFT on Complex[]; sign = -1 forward, +1 inverse. */ function fftRadix2(a, sign) { const n = a.length; bitReverseCopy(a, n); for (let len = 2; len <= n; len <<= 1) { const angle = (sign * 2 * Math.PI) / len; const wlenRe = Math.cos(angle); const wlenIm = Math.sin(angle); for (let i = 0; i < n; i += len) { let wRe = 1, wIm = 0; const half = len >> 1; for (let j = 0; j < half; j++) { const u = a[i + j]; const v = a[i + j + half]; const vRe = v.re * wRe - v.im * wIm; const vIm = v.re * wIm + v.im * wRe; a[i + j] = new Complex(u.re + vRe, u.im + vIm); a[i + j + half] = new Complex(u.re - vRe, u.im - vIm); const nextWRe = wRe * wlenRe - wIm * wlenIm; wIm = wRe * wlenIm + wIm * wlenRe; wRe = nextWRe; } } } } function dft(input, sign) { const n = input.length; const out = new Array(n); for (let k = 0; k < n; k++) { let re = 0, im = 0; for (let t = 0; t < n; t++) { const ang = (sign * 2 * Math.PI * k * t) / n; const z = Complex.from(input[t]); const c = Math.cos(ang), s = Math.sin(ang); re += z.re * c - z.im * s; im += z.re * s + z.im * c; } out[k] = new Complex(re, im); } return out; } export function fft(input, { inverse = false } = {}) { const n = input.length; if (n < 1) throw new RangeError('FFT input cannot be empty'); const sign = inverse ? 1 : -1; if (!isPow2(n)) { const out = dft(input, sign); return inverse ? out.map((z) => new Complex(z.re / n, z.im / n)) : out; } const a = Array.from(input, Complex.from); fftRadix2(a, sign); return inverse ? a.map((z) => new Complex(z.re / n, z.im / n)) : a; } export const ifft = (input) => fft(input, { inverse: true }); export function rfft(input) { const x = fft(Array.from(input, (v) => new Complex(Number(v), 0))); return x.slice(0, Math.floor(input.length / 2) + 1); } export function irfft(input, n = (input.length - 1) * 2) { const half = Array.from(input, Complex.from); const full = new Array(n); for (let i = 0; i < n; i++) { const k = i <= Math.floor(n / 2) ? i : n - i; const z = half[k]; full[i] = i <= Math.floor(n / 2) ? z : new Complex(z.re, -z.im); } return ifft(full).map((z) => z.re); } export function fftfreq(n, d = 1) { if (!Number.isInteger(n) || n < 1 || !Number.isFinite(d) || d === 0) { throw new RangeError('invalid fftfreq arguments'); } return Array.from({ length: n }, (_, i) => (i <= Math.floor((n - 1) / 2) ? i : i - n) / (n * d)); } export function fft2(input) { const rows = input.map((row) => fft(row)); const cols = rows[0].map((_, j) => fft(rows.map((r) => r[j]))); return rows.map((r, i) => r.map((_, j) => cols[j][i])); } /** Real-input power spectrum |X[k]|^2 for k = 0..floor(n/2).

## Module `src/science/integration.js`

Numerical quadrature helpers: adaptive Simpson integration and composite trapezoidal rule.

### Exports

- `integrate`
- `trapezoid`

### Documented symbols (from JSDoc)

#### `integrate`

Numerical quadrature helpers: adaptive Simpson integration and composite trapezoidal rule.

## Module `src/science/interpolation.js`

Piecewise linear and cubic Hermite interpolation utilities over sorted 1-D nodes.

### Exports

- `cubicHermite`
- `linear`
- `linearTable`

### Documented symbols (from JSDoc)

#### `linear`

Piecewise linear and cubic Hermite interpolation utilities over sorted 1-D nodes.

## Module `src/science/statistics.js`

Descriptive statistics helpers (mean, median, variance, stdev, quantile, covariance, correlation, mode).

### Exports

- `correlation`
- `covariance`
- `mean`
- `median`
- `mode`
- `quantile`
- `stdev`
- `variance`

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
