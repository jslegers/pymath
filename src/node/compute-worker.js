import { parentPort } from "node:worker_threads";
import { hypotBatch, polynomialBatch } from "../wasm/backend.js";

if (!parentPort) throw new Error("This module must run inside a Node.js Worker thread");

parentPort.on("message", async (message) => {
  const { id, operation, values, coefficients, xs } = message ?? {};
  try {
    let result;
    switch (operation) {
      case "hypotBatch":
        result = await hypotBatch(values ?? []);
        break;
      case "polynomialBatch":
        result = await polynomialBatch(coefficients ?? [], xs ?? []);
        break;
      case "groupByPartial": {
        const groups = new Map();
        for (const row of values ?? []) {
          const key = (message.keys ?? []).map(k => row[k]);
          const id = JSON.stringify(key);
          let g = groups.get(id);
          if (!g) { g = { key, metrics: {} }; for (const [col, ops] of Object.entries(message.aggregations ?? {})) for (const op of (Array.isArray(ops) ? ops : [ops])) g.metrics[`${col}:${op}`] = { sum: 0, count: 0, min: Infinity, max: -Infinity }; groups.set(id, g); }
          for (const [col, ops] of Object.entries(message.aggregations ?? {})) { const v = row[col]; if (v == null || !Number.isFinite(Number(v))) continue; for (const op of (Array.isArray(ops) ? ops : [ops])) { const m = g.metrics[`${col}:${op}`], n = Number(v); m.sum += n; m.count++; m.min = Math.min(m.min,n); m.max = Math.max(m.max,n); } }
        }
        result = [...groups.values()]; break;
      }
      default:
        throw new TypeError(`Unknown worker operation: ${String(operation)}`);
    }
    parentPort.postMessage({ id, result });
  } catch (error) {
    parentPort.postMessage({
      id,
      error: { name: error?.name ?? "Error", message: error?.message ?? String(error) }
    });
  }
});
