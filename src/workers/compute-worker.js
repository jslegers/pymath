/** Browser Web Worker message handler dispatching hypotBatch and polynomialBatch operations. */
import { hypotBatch, polynomialBatch } from "../wasm/backend.js";

self.onmessage = async e => {
  const { id, operation, values, coefficients, xs, transferResult = false } = e.data;
  try {
    let result;
    if (operation === "hypotBatch") {
      result = await hypotBatch(values);
    } else if (operation === "polynomialBatch") {
      result = await polynomialBatch(coefficients, xs);
    } else if (operation === "groupByPartial") {
      const groups = new Map();
      for (const row of values ?? []) {
        const key = (e.data.keys ?? []).map(k => row[k]), id = JSON.stringify(key);
        let g = groups.get(id);
        if (!g) { g = { key, metrics: {} }; for (const [col, ops] of Object.entries(e.data.aggregations ?? {})) for (const op of (Array.isArray(ops) ? ops : [ops])) g.metrics[`${col}:${op}`] = { sum: 0, count: 0, min: Infinity, max: -Infinity }; groups.set(id, g); }
        for (const [col, ops] of Object.entries(e.data.aggregations ?? {})) { const v=row[col]; if(v==null||!Number.isFinite(Number(v)))continue; for(const op of(Array.isArray(ops)?ops:[ops])){const m=g.metrics[`${col}:${op}`],n=Number(v);m.sum+=n;m.count++;m.min=Math.min(m.min,n);m.max=Math.max(m.max,n);} }
      }
      result = [...groups.values()];
    } else {
      throw new Error("unknown operation");
    }
    if (transferResult && ArrayBuffer.isView(result) && result.buffer instanceof ArrayBuffer) {
      self.postMessage({ id, result }, [result.buffer]);
    } else {
      self.postMessage({ id, result });
    }
  } catch (err) {
    self.postMessage({ id, error: { message: err.message, name: err.name } });
  }
};
