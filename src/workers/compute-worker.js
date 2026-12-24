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
