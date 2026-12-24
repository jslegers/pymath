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
