const isBigInt = x => typeof x === "bigint";

/**
 * Return n factorial for safe integers or BigInt.
 * @public
 */
export function factorial(n) {
  if (isBigInt(n)) {
    if (n < 0n) throw new RangeError("factorial() not defined for negative values");
    let r = 1n;
    for (let i = 2n; i <= n; i++) r *= i;
    return r;
  }
  if (!Number.isSafeInteger(n)) throw new TypeError("factorial() requires a safe integer or BigInt");
  if (n < 0) throw new RangeError("factorial() not defined for negative values");
  if (n > 170) throw new RangeError("factorial() result too large for Number; use BigInt");
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}

/**
 * Return the greatest common divisor of integer arguments.
 * @public
 */
export function gcd(...values) {
  const wantsBigInt = values.some(isBigInt);
  let result = 0n;
  for (let value of values) {
    if (!isBigInt(value) && !Number.isSafeInteger(value))
      throw new TypeError("gcd() arguments must be safe integers or BigInts");
    value = BigInt(value);
    if (value < 0n) value = -value;
    while (value !== 0n) [result, value] = [value, result % value];
  }
  return wantsBigInt ? result : Number(result);
}

/**
 * Return the least common multiple of integer arguments.
 * @public
 */
export function lcm(...values) {
  const wantsBigInt = values.some(isBigInt);
  let result = 1n;
  for (let value of values) {
    if (!isBigInt(value) && !Number.isSafeInteger(value))
      throw new TypeError("lcm() arguments must be safe integers or BigInts");
    value = BigInt(value);
    if (result === 0n || value === 0n) { result = 0n; continue; }
    let a = result < 0n ? -result : result;
    let b = value < 0n ? -value : value;
    while (b !== 0n) [a, b] = [b, a % b];
    result = (result / a) * (value < 0n ? -value : value);
    if (result < 0n) result = -result;
  }
  return wantsBigInt ? result : Number(result);
}

/**
 * Return the integer square root of a nonnegative integer.
 * @public
 */
export function isqrt(n) {
  const wasBigInt = isBigInt(n);
  if (!wasBigInt && !Number.isSafeInteger(n))
    throw new TypeError("isqrt() requires an integer or BigInt");
  n = BigInt(n);
  if (n < 0n) throw new RangeError("isqrt() argument must be nonnegative");
  if (n < 2n) return wasBigInt ? n : Number(n);
  let x = n;
  let y = (x + 1n) >> 1n;
  while (y < x) {
    x = y;
    y = (x + n / x) >> 1n;
  }
  return wasBigInt ? x : Number(x);
}

/**
 * Return the number of k-combinations of n items.
 * @public
 */
export function comb(n, k) {
  const wasBigInt = isBigInt(n) || isBigInt(k);
  n = BigInt(n); k = BigInt(k);
  if (n < 0n || k < 0n) throw new RangeError("n and k must be nonnegative");
  if (k > n) return wasBigInt ? 0n : 0;
  if (k > n - k) k = n - k;
  let result = 1n;
  for (let i = 1n; i <= k; i++) result = result * (n - k + i) / i;
  return wasBigInt ? result : Number(result);
}

/**
 * Return the number of ordered k-permutations of n items.
 * @public
 */
export function perm(n, k = undefined) {
  const wasBigInt = isBigInt(n) || isBigInt(k);
  n = BigInt(n);
  k = k === undefined ? n : BigInt(k);
  if (n < 0n || k < 0n) throw new RangeError("n and k must be nonnegative");
  if (k > n) return wasBigInt ? 0n : 0;
  let result = 1n;
  for (let i = 0n; i < k; i++) result *= n - i;
  return wasBigInt ? result : Number(result);
}
