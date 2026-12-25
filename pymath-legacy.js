/**
 * pymath.js — Python math module compatibility layer for browser JavaScript.
 *
 * Pure ES module. No dependencies, Python runtime, Node APIs, or network access.
 * Targets IEEE-754 binary64 Number semantics. Python's arbitrary-precision
 * integer behaviour cannot be reproduced by Number; BigInt is supported by
 * selected integer functions (factorial, comb, perm, gcd, lcm, isqrt, prod).
 *
 * Python-style domain/range errors are represented by RangeError and
 * TypeError. JavaScript cannot exactly reproduce every CPython exception,
 * rounding, or platform-libm result.
 */

export const e = Math.E;
export const pi = Math.PI;
export const tau = 2 * Math.PI;
export const inf = Infinity;
export const nan = NaN;

const isBig = x => typeof x === "bigint";
const num = x => Number(x);
const finite = x => Number.isFinite(num(x));
const integer = x => Number.isInteger(num(x));
const requireNumber = (x, name = "number") => {
  if (typeof x !== "number" && typeof x !== "bigint") {
    throw new TypeError(`${name} must be a real number`);
  }
  return num(x);
};
const domain = message => { throw new RangeError(message); };
const overflow = message => { throw new RangeError(message || "math range error"); };
const checkFiniteResult = (x, input) => {
  if (Number.isNaN(x)) domain("math domain error");
  if (!Number.isFinite(x) && Number.isFinite(input)) overflow();
  return x;
};

export function acos(x) { x = requireNumber(x); if (Math.abs(x) > 1) domain("math domain error"); return Math.acos(x); }
export function acosh(x) { x = requireNumber(x); if (x < 1) domain("math domain error"); return Math.acosh(x); }
export function asin(x) { x = requireNumber(x); if (Math.abs(x) > 1) domain("math domain error"); return Math.asin(x); }
export function asinh(x) { return Math.asinh(requireNumber(x)); }
export function atan(x) { return Math.atan(requireNumber(x)); }
export function atan2(y, x) { return Math.atan2(requireNumber(y, "y"), requireNumber(x, "x")); }
export function atanh(x) { x = requireNumber(x); if (Math.abs(x) > 1) domain("math domain error"); if (Math.abs(x) === 1) return x < 0 ? -Infinity : Infinity; return Math.atanh(x); }

export function cbrt(x) { return Math.cbrt(requireNumber(x)); }
export function ceil(x) { x = requireNumber(x); return isBig(x) ? x : Math.ceil(x); }
export function floor(x) { x = requireNumber(x); return isBig(x) ? x : Math.floor(x); }
export function trunc(x) { x = requireNumber(x); return isBig(x) ? x : Math.trunc(x); }
export function fabs(x) { return Math.abs(requireNumber(x)); }
export function copysign(x, y) {
  x = requireNumber(x, "x"); y = requireNumber(y, "y");
  return (y < 0 || Object.is(y, -0)) ? -Math.abs(x) : Math.abs(x);
}
export function degrees(x) { return requireNumber(x) * (180 / Math.PI); }
export function radians(x) { return requireNumber(x) * (Math.PI / 180); }

export function cos(x) { return Math.cos(requireNumber(x)); }
export function sin(x) { return Math.sin(requireNumber(x)); }
export function tan(x) { return Math.tan(requireNumber(x)); }
export function cosh(x) { x = requireNumber(x); return checkFiniteResult(Math.cosh(x), x); }
export function sinh(x) { x = requireNumber(x); return checkFiniteResult(Math.sinh(x), x); }
export function tanh(x) { return Math.tanh(requireNumber(x)); }

export function exp(x) { x = requireNumber(x); return checkFiniteResult(Math.exp(x), x); }
export function exp2(x) { x = requireNumber(x); return checkFiniteResult(2 ** x, x); }
export function expm1(x) { x = requireNumber(x); return checkFiniteResult(Math.expm1(x), x); }
export function log(x, base = undefined) {
  x = requireNumber(x);
  if (x < 0 || x === 0) domain("math domain error");
  if (base === undefined) return Math.log(x);
  base = requireNumber(base, "base");
  if (base <= 0 || base === 1) domain("math domain error");
  return Math.log(x) / Math.log(base);
}
export function log1p(x) { x = requireNumber(x); if (x < -1) domain("math domain error"); if (x === -1) return -Infinity; return Math.log1p(x); }
export function log2(x) { x = requireNumber(x); if (x <= 0) domain("math domain error"); return Math.log2(x); }
export function log10(x) { x = requireNumber(x); if (x <= 0) domain("math domain error"); return Math.log10(x); }
export function sqrt(x) { x = requireNumber(x); if (x < 0) domain("math domain error"); return Math.sqrt(x); }
export function pow(x, y) {
  x = requireNumber(x, "x"); y = requireNumber(y, "y");
  const r = x ** y;
  if (Number.isNaN(r)) domain("math domain error");
  if (!Number.isFinite(r) && Number.isFinite(x) && Number.isFinite(y)) overflow();
  return r;
}

export function fmod(x, y) {
  x = requireNumber(x, "x"); y = requireNumber(y, "y");
  if (y === 0) domain("math domain error");
  if (!Number.isFinite(x) || Number.isNaN(y)) domain("math domain error");
  return x % y;
}
export function remainder(x, y) {
  x = requireNumber(x, "x"); y = requireNumber(y, "y");
  if (y === 0 || !Number.isFinite(x) || !Number.isFinite(y)) domain("math domain error");
  const q = x / y;
  const lo = Math.floor(q), frac = q - lo;
  const nearest = frac < 0.5 ? lo : frac > 0.5 ? lo + 1 : (lo % 2 === 0 ? lo : lo + 1);
  return x - y * nearest;
}
export function modf(x) {
  x = requireNumber(x);
  if (!Number.isFinite(x)) return [x, x];
  const i = Math.trunc(x);
  return [x - i, i];
}
export function frexp(x) {
  x = requireNumber(x);
  if (x === 0 || !Number.isFinite(x)) return [x, 0];
  const sign = x < 0 ? -1 : 1;
  let a = Math.abs(x), exp = 0;
  if (a < 2 ** -1022) { a *= 2 ** 54; exp -= 54; }
  let bits = new DataView(new ArrayBuffer(8));
  bits.setFloat64(0, a);
  let exponent = (bits.getUint32(0) >>> 20) & 0x7ff;
  exp += exponent - 1022;
  return [sign * (a / (2 ** exp)), exp];
}
export function ldexp(x, i) {
  x = requireNumber(x, "x");
  if (!Number.isInteger(i)) throw new TypeError("i must be an integer");
  const r = x * (2 ** i);
  if (!Number.isFinite(r) && Number.isFinite(x)) overflow();
  return r;
}

export function factorial(n) {
  if (isBig(n)) {
    if (n < 0n) domain("factorial() not defined for negative values");
    let r = 1n; for (let i = 2n; i <= n; i++) r *= i; return r;
  }
  if (!Number.isInteger(n)) throw new TypeError("factorial() only accepts integral values");
  if (n < 0) domain("factorial() not defined for negative values");
  if (n > 170) overflow("factorial() result too large");
  let r = 1; for (let i = 2; i <= n; i++) r *= i; return r;
}
export function gcd(...values) {
  if (values.length === 0) return 0;
  const big = values.some(isBig);
  let g = 0n;
  for (let v of values) {
    if (!isBig(v) && !Number.isSafeInteger(v)) throw new TypeError("gcd() arguments must be integers");
    v = BigInt(v); if (v < 0n) v = -v;
    while (v) [g, v] = [v, g % v];
  }
  return big ? g : Number(g);
}
export function lcm(...values) {
  if (values.length === 0) return 1;
  const big = values.some(isBig);
  let r = 1n;
  for (let v of values) {
    if (!isBig(v) && !Number.isSafeInteger(v)) throw new TypeError("lcm() arguments must be integers");
    v = BigInt(v);
    if (r === 0n || v === 0n) r = 0n;
    else { let a = r < 0n ? -r : r, b = v < 0n ? -v : v; while (b) [a, b] = [b, a % b]; r = (r / a) * (v < 0n ? -v : v); if (r < 0n) r = -r; }
  }
  return big ? r : Number(r);
}
export function isqrt(n) {
  if (!isBig(n) && (!Number.isSafeInteger(n) || n < 0)) {
    if (Number.isInteger(n) && n < 0) domain("isqrt() argument must be nonnegative");
    throw new TypeError("isqrt() argument must be a nonnegative integer");
  }
  n = BigInt(n); if (n < 0n) domain("isqrt() argument must be nonnegative");
  if (n < 2n) return typeof arguments[0] === "bigint" ? n : Number(n);
  let x = n, y = (x + 1n) >> 1n;
  while (y < x) { x = y; y = (x + n / x) >> 1n; }
  return typeof arguments[0] === "bigint" ? x : Number(x);
}
export function comb(n, k) {
  const big = isBig(n) || isBig(k);
  n = BigInt(n); k = BigInt(k);
  if (n < 0n || k < 0n) domain("n and k must be nonnegative");
  if (k > n) return big ? 0n : 0;
  if (k > n - k) k = n - k;
  let r = 1n;
  for (let i = 1n; i <= k; i++) r = (r * (n - k + i)) / i;
  return big ? r : (r <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(r) : Number(r));
}
export function perm(n, k = undefined) {
  const big = isBig(n) || isBig(k);
  n = BigInt(n); k = k === undefined ? n : BigInt(k);
  if (n < 0n || k < 0n) domain("n and k must be nonnegative");
  if (k > n) return big ? 0n : 0;
  let r = 1n; for (let i = 0n; i < k; i++) r *= n - i;
  return big ? r : Number(r);
}
export function prod(iterable, start = 1) {
  let r = start;
  for (const v of iterable) r = (isBig(r) || isBig(v)) ? BigInt(r) * BigInt(v) : r * v;
  return r;
}
export function fsum(iterable) {
  // Neumaier compensated summation; improves on ordinary reduce().
  let sum = 0, c = 0;
  for (const value of iterable) {
    const x = requireNumber(value);
    const t = sum + x;
    if (Math.abs(sum) >= Math.abs(x)) c += (sum - t) + x;
    else c += (x - t) + sum;
    sum = t;
  }
  return sum + c;
}
export function sumprod(p, q) {
  const a = Array.from(p), b = Array.from(q);
  if (a.length !== b.length) throw new RangeError("Inputs are not the same length");
  return fsum(a.map((x, i) => requireNumber(x) * requireNumber(b[i])));
}

export function hypot(...coordinates) {
  const xs = coordinates.map(x => Math.abs(requireNumber(x)));
  const max = Math.max(0, ...xs);
  if (max === Infinity) return Infinity;
  if (max === 0) return 0;
  return max * Math.sqrt(xs.reduce((s, x) => s + (x / max) ** 2, 0));
}
export function dist(p, q) {
  if (p.length !== q.length) throw new TypeError("both points must have the same dimension");
  return hypot(...Array.from(p, (v, i) => requireNumber(v) - requireNumber(q[i])));
}
export function isclose(a, b, { rel_tol = 1e-9, abs_tol = 0 } = {}) {
  a = requireNumber(a, "a"); b = requireNumber(b, "b");
  if (rel_tol < 0 || abs_tol < 0) throw new RangeError("tolerances must be non-negative");
  return a === b || Math.abs(a - b) <= Math.max(rel_tol * Math.max(Math.abs(a), Math.abs(b)), abs_tol);
}
export function isfinite(x) { return Number.isFinite(requireNumber(x)); }
export function isinf(x) { return Math.abs(requireNumber(x)) === Infinity; }
export function isnan(x) { return Number.isNaN(requireNumber(x)); }
export function ulp(x) {
  x = requireNumber(x);
  if (Number.isNaN(x)) return x;
  if (!Number.isFinite(x)) return Infinity;
  if (x === 0) return Number.MIN_VALUE;
  const a = Math.abs(x);
  if (a >= 2 ** 52) return 2 ** (Math.floor(Math.log2(a)) - 52);
  let dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, a);
  let hi = dv.getUint32(0), lo = dv.getUint32(4);
  if (lo === 0xffffffff) { lo = 0; hi++; } else lo++;
  dv.setUint32(0, hi); dv.setUint32(4, lo);
  return dv.getFloat64(0) - a;
}
export function nextafter(x, y, steps = 1) {
  x = requireNumber(x, "x"); y = requireNumber(y, "y");
  if (!Number.isInteger(steps) || steps < 0) throw new TypeError("steps must be a nonnegative integer");
  if (steps === 0 || x === y) return x;
  if (Number.isNaN(x) || Number.isNaN(y)) return NaN;
  if (x === 0) return (y < 0 ? -1 : 1) * Number.MIN_VALUE;
  const dv = new DataView(new ArrayBuffer(8));
  for (let i = 0; i < steps; i++) {
    if (x === y) break;
    dv.setFloat64(0, x);
    let hi = dv.getUint32(0), lo = dv.getUint32(4);
    const upward = (y > x) === (x > 0);
    if (upward) { if (lo === 0xffffffff) { lo = 0; hi++; } else lo++; }
    else { if (lo === 0) { lo = 0xffffffff; hi--; } else lo--; }
    dv.setUint32(0, hi); dv.setUint32(4, lo);
    x = dv.getFloat64(0);
  }
  return x;
}

// Error function and gamma family (Lanczos approximation).
const erfCoeffs = [0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429];
export function erf(x) {
  x = requireNumber(x);
  if (!Number.isFinite(x)) return Math.sign(x);
  const sign = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((erfCoeffs[4]*t + erfCoeffs[3])*t + erfCoeffs[2])*t + erfCoeffs[1])*t + erfCoeffs[0])*t) * Math.exp(-x*x);
  return sign * y;
}
export function erfc(x) { return 1 - erf(x); }

const lanczos = [676.5203681218851, -1259.1392167224028, 771.3234287776531,
  -176.6150291621406, 12.507343278686905, -0.13857109526572012,
  9.9843695780195716e-6, 1.5056327351493116e-7];
function logGamma(z) {
  if (z <= 0 && Number.isInteger(z)) return Infinity;
  if (z < 0.5) return Math.log(Math.PI) - Math.log(Math.abs(Math.sin(Math.PI*z))) - logGamma(1-z);
  z -= 1;
  let x = 0.99999999999980993;
  for (let i=0; i<lanczos.length; i++) x += lanczos[i] / (z+i+1);
  const t = z + lanczos.length - 0.5;
  return 0.5*Math.log(2*Math.PI) + (z+0.5)*Math.log(t) - t + Math.log(x);
}
export function lgamma(x) {
  x = requireNumber(x);
  if (x === Infinity) return Infinity;
  if (x <= 0 && Number.isInteger(x)) domain("math domain error");
  return logGamma(x);
}
export function gamma(x) {
  x = requireNumber(x);
  if (x <= 0 && Number.isInteger(x)) domain("math domain error");
  if (x === Infinity) return Infinity;
  const lg = logGamma(x);
  const sign = x < 0 && Math.sin(Math.PI*x) < 0 ? -1 : 1;
  return checkFiniteResult(sign * Math.exp(lg));
}

/** Feature detection for optional newer Python math APIs. */
export const supports = Object.freeze({
  fma: typeof Math.fma === "function",
  nextafterSteps: true,
  bigintIntegers: true
});

/** Fused multiply-add. Falls back to ordinary arithmetic when unavailable. */
export function fma(x, y, z) {
  x = requireNumber(x, "x"); y = requireNumber(y, "y"); z = requireNumber(z, "z");
  return typeof Math.fma === "function" ? Math.fma(x, y, z) : x*y+z;
}

const api = {
  e, pi, tau, inf, nan, acos, acosh, asin, asinh, atan, atan2, atanh,
  cbrt, ceil, comb, copysign, cos, cosh, degrees, dist, erf, erfc, exp,
  exp2, expm1, fabs, factorial, floor, fmod, frexp, fsum, gamma, gcd,
  hypot, isclose, isfinite, isinf, isqrt, isnan, lcm, ldexp, lgamma, log,
  log10, log1p, log2, modf, nextafter, perm, pow, prod, radians,
  remainder, sin, sinh, sqrt, sumprod, tan, tanh, trunc, ulp, fma, supports
};
export default Object.freeze(api);
