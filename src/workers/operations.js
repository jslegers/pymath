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


function groupByPartial(values, keys, aggregations) {
  if (!Array.isArray(values)) throw new TypeError("groupByPartial values must be an array");
  if (!Array.isArray(keys) || keys.length === 0) throw new TypeError("groupByPartial keys must be a non-empty array");
  if (!aggregations || typeof aggregations !== "object" || Array.isArray(aggregations)) {
    throw new TypeError("groupByPartial aggregations must be an object");
  }

  const groups = new Map();
  for (const row of values) {
    if (row == null || typeof row !== "object") {
      throw new TypeError("groupByPartial rows must be objects");
    }
    const key = keys.map((column) => row[column]);
    const id = JSON.stringify(key);
    let group = groups.get(id);
    if (!group) {
      group = { key, metrics: {} };
      for (const [column, requested] of Object.entries(aggregations)) {
        const ops = Array.isArray(requested) ? requested : [requested];
        for (const op of ops) {
          group.metrics[`${column}:${op}`] = {
            sum: 0, count: 0, min: Infinity, max: -Infinity
          };
        }
      }
      groups.set(id, group);
    }

    for (const [column, requested] of Object.entries(aggregations)) {
      const value = row[column];
      if (value == null || !Number.isFinite(Number(value))) continue;
      const number = Number(value);
      const ops = Array.isArray(requested) ? requested : [requested];
      for (const op of ops) {
        const metric = group.metrics[`${column}:${op}`];
        metric.sum += number;
        metric.count += 1;
        metric.min = Math.min(metric.min, number);
        metric.max = Math.max(metric.max, number);
      }
    }
  }
  return [...groups.values()];
}

const operations = Object.freeze({
  hypotBatch: ({ values }) => hypotBatch(values),
  polynomialBatch: ({ coefficients, xs }) => polynomialBatch(coefficients, xs),
  matmulBatch: ({ a, b, m, k, n }) => matmulBatch(a, b, m, k, n),
  groupByPartial: ({ values, keys, aggregations }) => groupByPartial(values, keys, aggregations)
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
