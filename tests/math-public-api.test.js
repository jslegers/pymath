import test from "node:test";
import assert from "node:assert/strict";
import pymath, { e, pi, tau, inf, nan } from "../src/index.js";
import * as pythonMath from "../src/core/python-math.js";

test("math constants and default export freeze", () => {
  assert.equal(e, Math.E);
  assert.equal(pi, Math.PI);
  assert.equal(tau, 2 * Math.PI);
  assert.equal(inf, Infinity);
  assert.ok(Number.isNaN(nan));
  assert.equal(Object.isFrozen(pymath), true);
  assert.equal(Object.isFrozen(pymath.backend), true);
});

test("integer functions: factorial, gcd, lcm, isqrt, comb, perm", () => {
  assert.equal(pymath.factorial(0), 1);
  assert.equal(pymath.factorial(5), 120);
  assert.equal(pymath.factorial(20n), 2432902008176640000n);
  assert.throws(() => pymath.factorial(-1), RangeError);
  assert.throws(() => pymath.factorial(1.5), TypeError);
  assert.throws(() => pymath.factorial(171), RangeError);
  assert.throws(() => pymath.factorial(-1n), RangeError);

  assert.equal(pymath.gcd(), 0);
  assert.equal(pymath.gcd(48, 18, 12), 6);
  assert.equal(pymath.gcd(-48, 18), 6);
  assert.equal(pymath.gcd(48n, 18), 6n);
  assert.throws(() => pymath.gcd(1.5, 3), TypeError);

  assert.equal(pymath.lcm(), 1);
  assert.equal(pymath.lcm(4, 6, 8), 24);
  assert.equal(pymath.lcm(4, 0, 8), 0);
  assert.equal(pymath.lcm(4n, 6), 12n);
  assert.throws(() => pymath.lcm(1.5, 3), TypeError);

  assert.equal(pymath.isqrt(0), 0);
  assert.equal(pymath.isqrt(1), 1);
  assert.equal(pymath.isqrt(17), 4);
  assert.equal(pymath.isqrt(100n), 10n);
  assert.throws(() => pymath.isqrt(-1), RangeError);
  assert.throws(() => pymath.isqrt(2.5), TypeError);

  assert.equal(pymath.comb(5, 2), 10);
  assert.equal(pymath.comb(5, 0), 1);
  assert.equal(pymath.comb(5, 6), 0);
  assert.equal(pymath.comb(5n, 2), 10n);
  assert.throws(() => pymath.comb(-1, 2), RangeError);

  assert.equal(pymath.perm(5, 2), 20);
  assert.equal(pymath.perm(5), 120);
  assert.equal(pymath.perm(5, 6), 0);
  assert.equal(pymath.perm(5n, 2), 20n);
  assert.throws(() => pymath.perm(5, -1), RangeError);
});

test("floating functions: fsum, hypot, dist, isclose, modf, fmod", () => {
  assert.equal(pymath.fsum([1e100, 1, -1e100]), 1);
  assert.throws(() => pymath.fsum(["a"]), TypeError);

  assert.equal(pymath.hypot(3, 4), 5);
  assert.equal(pymath.hypot(), 0);
  assert.equal(pymath.hypot(Infinity, 1), Infinity);

  assert.equal(pymath.dist([0, 0], [3, 4]), 5);
  assert.throws(() => pymath.dist([1], [1, 2]), TypeError);

  assert.equal(pymath.isclose(1.0, 1.0 + 1e-10), true);
  assert.equal(pymath.isclose(1.0, 1.1, { rel_tol: 1e-3 }), false);
  assert.equal(pymath.isclose(0.0, 1e-10, { abs_tol: 1e-9 }), true);
  assert.throws(() => pymath.isclose(1, 1, { rel_tol: -1 }), RangeError);

  assert.deepEqual(pymath.modf(3.25), [0.25, 3]);
  assert.deepEqual(pymath.modf(-3.25), [-0.25, -3]);
  assert.deepEqual(pymath.modf(Infinity), [Infinity, Infinity]);

  assert.equal(pymath.fmod(5.5, 2), 1.5);
  assert.throws(() => pymath.fmod(5, 0), RangeError);
  assert.throws(() => pymath.fmod(Infinity, 2), RangeError);
});

test("python-math domain, range, and bit-level helpers", () => {
  assert.equal(pythonMath.exp2(3), 8);
  assert.throws(() => pythonMath.exp2(1024), RangeError);
  assert.equal(pythonMath.log2(8), 3);
  assert.throws(() => pythonMath.log2(0), RangeError);
  assert.equal(pythonMath.log10(100), 2);
  assert.throws(() => pythonMath.log10(-1), RangeError);
  assert.equal(pythonMath.log1p(0), 0);
  assert.throws(() => pythonMath.log1p(-2), RangeError);
  assert.equal(pythonMath.acosh(1), 0);
  assert.throws(() => pythonMath.acosh(0.5), RangeError);
  assert.equal(pythonMath.atanh(0), 0);
  assert.throws(() => pythonMath.atanh(2), RangeError);
  assert.equal(pythonMath.asin(0), 0);
  assert.throws(() => pythonMath.asin(2), RangeError);
  assert.equal(pythonMath.acos(1), 0);
  assert.throws(() => pythonMath.acos(2), RangeError);

  assert.equal(pythonMath.pow(2, 10), 1024);
  assert.throws(() => pythonMath.pow(-1, 0.5), RangeError);
  assert.throws(() => pythonMath.pow(10, 400), RangeError);

  assert.equal(pymath.remainder(5, 2), 1);
  assert.equal(pymath.remainder(3, 2), -1);
  assert.throws(() => pymath.remainder(5, 0), RangeError);

  assert.deepEqual(pymath.frexp(8), [0.5, 4]);
  assert.deepEqual(pymath.frexp(0), [0, 0]);
  assert.equal(pymath.ldexp(0.5, 4), 8);
  assert.throws(() => pymath.ldexp(1, 1.5), TypeError);

  assert.equal(pymath.ulp(0), Number.MIN_VALUE);
  assert.equal(pymath.ulp(1), Number.EPSILON);
  assert.equal(pymath.ulp(Infinity), Infinity);
  assert.ok(Number.isNaN(pymath.ulp(NaN)));

  assert.equal(pymath.nextafter(0, 1), Number.MIN_VALUE);
  assert.equal(pymath.nextafter(1, 1), 1);
  assert.equal(pymath.nextafter(1, 2, 0), 1);
  assert.throws(() => pymath.nextafter(1, 2, -1), TypeError);

  assert.equal(pymath.fma(2, 3, 4), 10);
  assert.equal(pymath.sumprod([1, 2, 3], [4, 5, 6]), 32);
  assert.throws(() => pymath.sumprod([1, 2], [1]), RangeError);

  assert.equal(pymath.fabs(-3.5), 3.5);
  assert.equal(pymath.prod([2, 3, 4]), 24);
  assert.equal(pymath.prod([2n, 3n]), 6n);
  assert.throws(() => pymath.prod([2n, 3]), TypeError);

  assert.ok(Math.abs(pymath.gamma(5) - 24) < 1e-9);
  assert.ok(Math.abs(pymath.lgamma(5) - Math.log(24)) < 1e-9);
  assert.throws(() => pymath.gamma(0), RangeError);
  assert.throws(() => pymath.lgamma(-1), RangeError);

  assert.equal(pymath.erf(0), 0);
  assert.equal(pymath.erf(Infinity), 1);
  assert.equal(pymath.erf(-Infinity), -1);
  assert.equal(pymath.erfc(0), 1);
});

test("utility wrappers on default export", () => {
  assert.equal(pymath.degrees(Math.PI), 180);
  assert.equal(pymath.radians(180), Math.PI);
  assert.equal(pymath.copysign(3, -1), -3);
  assert.equal(pymath.copysign(3, -0), -3);
  assert.equal(pymath.isfinite(1), true);
  assert.equal(pymath.isfinite(Infinity), false);
  assert.equal(pymath.isinf(-Infinity), true);
  assert.equal(pymath.isnan(NaN), true);
});
