/** Browser Worker transport adapter. Computation lives in operations.js. */
import { executeWorkerOperation, transferableResult } from "./operations.js";

self.onmessage = async ({ data }) => {
  const { id, transferResult = false } = data ?? {};
  try {
    const result = await executeWorkerOperation(data);
    self.postMessage({ id, result }, transferableResult(result, transferResult));
  } catch (error) {
    self.postMessage({
      id,
      error: {
        name: error?.name ?? "Error",
        message: error?.message ?? String(error)
      }
    });
  }
};
