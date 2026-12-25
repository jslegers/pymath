import { parentPort } from "node:worker_threads";
import { executeWorkerOperation, transferableResult } from "../workers/operations.js";

if (!parentPort) {
  throw new Error("This module must run inside a Node.js Worker thread");
}

parentPort.on("message", async (message) => {
  const { id, transferResult = false } = message ?? {};
  try {
    const result = await executeWorkerOperation(message);
    parentPort.postMessage(
      { id, result },
      transferableResult(result, transferResult)
    );
  } catch (error) {
    parentPort.postMessage({
      id,
      error: {
        name: error?.name ?? "Error",
        message: error?.message ?? String(error)
      }
    });
  }
});
