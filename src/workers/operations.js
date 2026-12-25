/**
 * Shared operation protocol for browser and Node.js compute workers.
 *
 * Keep this module free of platform-specific imports so both worker adapters
 * execute exactly the same numerical operations.
 */

function asFloat64Array(value, name) {
  if (value == null || typeof value.length !== "number") {
    throw new TypeError(`${name} must be an array or typed array`);
  }
  return value instanceof Float64Array ? value : Float64Array.from(value);
}

function hypotBatch(values) {
  const input = asFloat64Array(values, "values");
  let norm = 0;
  // Iterative hypot avoids argument-count limits and overflow/underflow from
  // a naive sum of squares.
  for (let i = 0; i < input.length; i += 1) norm = Math.hypot(norm, input[i]);
  return norm;
}

function polynomialBatch(coefficients, xs) {
  const c = asFloat64Array(coefficients, "coefficients");
  const x = asFloat64Array(xs, "xs");
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i += 1) {
    let value = 0;
    for (let j = c.length - 1; j >= 0; j -= 1) value = value * x[i] + c[j];
    out[i] = value;
  }
  return out;
}

function matmulBatch(a, b, rows, inner, columns) {
  const left = asFloat64Array(a, "a");
  const right = asFloat64Array(b, "b");
  if (![rows, inner, columns].every(Number.isSafeInteger) ||
      rows < 0 || inner < 0 || columns < 0 ||
      left.length !== rows * inner || right.length !== inner * columns) {
    throw new RangeError("matmulBatch dimensions do not match input lengths");
  }
  const out = new Float64Array(rows * columns);
  for (let i = 0; i < rows; i += 1) {
    for (let k = 0; k < inner; k += 1) {
      const aik = left[i * inner + k];
      for (let j = 0; j < columns; j += 1) {
        out[i * columns + j] += aik * right[k * columns + j];
      }
    }
  }
  return out;
}

const operations = Object.freeze({
  hypotBatch: ({ values }) => hypotBatch(values),
  polynomialBatch: ({ coefficients, xs }) => polynomialBatch(coefficients, xs),
  matmulBatch: ({ a, b, m, k, n }) => matmulBatch(a, b, m, k, n)
});

export async function executeWorkerOperation(message = {}) {
  const { operation, ...payload } = message;
  const handler = operations[operation];
  if (!handler) throw new Error(`Unknown worker operation: ${String(operation)} (unknown operation)`);
  return handler(payload);
}

/** Return a transfer list only when explicitly requested and safely transferable. */
export function transferableResult(result, enabled = false) {
  if (!enabled || result == null) return [];
  if (result instanceof ArrayBuffer) return [result];
  if (ArrayBuffer.isView(result) && result.buffer instanceof ArrayBuffer) {
    return [result.buffer];
  }
  return [];
}
