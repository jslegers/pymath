/**
 * Accurately sum an iterable of numbers.
 * @public
 */
export function fsum(iterable) {
  // Neumaier compensated summation.
  let sum = 0;
  let correction = 0;
  for (const value of iterable) {
    if (typeof value !== "number") throw new TypeError("fsum() values must be Numbers");
    const next = sum + value;
    if (Math.abs(sum) >= Math.abs(value)) correction += (sum - next) + value;
    else correction += (value - next) + sum;
    sum = next;
  }
  return sum + correction;
}

/**
 * Return the Euclidean norm of the supplied coordinates.
 * @public
 */
export function hypot(...coordinates) {
  const values = coordinates.map(Number).map(Math.abs);
  const max = Math.max(0, ...values);
  if (max === Infinity) return Infinity;
  if (max === 0) return 0;
  return max * Math.sqrt(values.reduce((acc, value) => acc + (value / max) ** 2, 0));
}

/**
 * Return the Euclidean distance between two points.
 * @public
 */
export function dist(p, q) {
  if (p.length !== q.length) throw new TypeError("points must have equal dimensions");
  return hypot(...Array.from(p, (value, index) => Number(value) - Number(q[index])));
}

/**
 * Compare numbers using relative and absolute tolerances.
 * @public
 */
export function isclose(a, b, { rel_tol = 1e-9, abs_tol = 0 } = {}) {
  if (rel_tol < 0 || abs_tol < 0) throw new RangeError("tolerances must be nonnegative");
  return a === b || Math.abs(a - b) <= Math.max(
    rel_tol * Math.max(Math.abs(a), Math.abs(b)),
    abs_tol
  );
}

/**
 * Split a number into fractional and integral parts.
 * @public
 */
export function modf(x) {
  if (!Number.isFinite(x)) return [x, x];
  const integral = Math.trunc(x);
  return [x - integral, integral];
}

/**
 * Return the floating-point remainder.
 * @public
 */
export function fmod(x, y) {
  if (y === 0 || !Number.isFinite(x) || Number.isNaN(y))
    throw new RangeError("math domain error");
  return x % y;
}
