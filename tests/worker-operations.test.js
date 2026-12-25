import test from "node:test";
import assert from "node:assert/strict";
import { executeWorkerOperation, transferableResult } from "../src/workers/operations.js";

test("shared worker operations execute numerical batches", async () => {
  assert.equal(await executeWorkerOperation({ operation: "hypotBatch", values: [3, 4] }), 5);
  assert.deepEqual(
    Array.from(await executeWorkerOperation({
      operation: "polynomialBatch",
      coefficients: [1, 2, 3],
      xs: [0, 1, 2]
    })),
    [1, 6, 17]
  );
});

test("shared worker operations validate unknown operations and dimensions", async () => {
  await assert.rejects(
    executeWorkerOperation({ operation: "notAnOperation" }),
    /Unknown worker operation/
  );
  await assert.rejects(
    executeWorkerOperation({ operation: "matmulBatch", a: [1], b: [1], m: 2, k: 2, n: 1 }),
    /dimensions do not match/
  );
});

test("transfer helper only transfers explicitly requested ArrayBuffers", () => {
  const values = new Float64Array([1, 2]);
  assert.deepEqual(transferableResult(values), []);
  assert.deepEqual(transferableResult(values, true), [values.buffer]);
  assert.deepEqual(transferableResult(new ArrayBuffer(8), true).length, 1);
});
