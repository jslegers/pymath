import test from "node:test";
import assert from "node:assert/strict";
import { executeWorkerOperation, transferableResult } from "../src/workers/operations.js";
import { NodeWorkerPool } from "../src/node/worker-pool.js";

test("shared worker operations", async (t) => {
  await t.test("partial group aggregation handles repeated keys and invalid values", async () => {
    const result = await executeWorkerOperation({
      operation: "groupByPartial",
      keys: ["team"],
      aggregations: { score: ["sum", "min", "max"] },
      values: [
        { team: "a", score: 2 },
        { team: "a", score: 4 },
        { team: "a", score: null },
        { team: "b", score: 7 }
      ]
    });
    assert.deepEqual(result, [
      { key: ["a"], metrics: {
        "score:sum": { sum: 6, count: 2, min: 2, max: 4 },
        "score:min": { sum: 6, count: 2, min: 2, max: 4 },
        "score:max": { sum: 6, count: 2, min: 2, max: 4 }
      }},
      { key: ["b"], metrics: {
        "score:sum": { sum: 7, count: 1, min: 7, max: 7 },
        "score:min": { sum: 7, count: 1, min: 7, max: 7 },
        "score:max": { sum: 7, count: 1, min: 7, max: 7 }
      }}
    ]);
  });

  await t.test("partition join preserves duplicate matches and supports outer rows", async () => {
    const result = await executeWorkerOperation({
      operation: "partitionJoin",
      values: [{ id: 1, left: "a" }, { id: 3, left: "c" }],
      right: [{ id: 1, right: "x" }, { id: 1, right: "y" }, { id: 2, right: "z" }],
      leftOn: ["id"], rightOn: ["id"], leftColumns: ["id", "left"],
      how: "outer", indicator: true
    });
    assert.deepEqual(result, [
      { id: 1, left: "a", right: "x", _merge: "both" },
      { id: 1, left: "a", right: "y", _merge: "both" },
      { id: 3, left: "c", _merge: "left_only" },
      { id: null, left: null, right: "z", _merge: "right_only" }
    ]);
  });

  await t.test("partition join rejects invalid join configuration", async () => {
    await assert.rejects(
      executeWorkerOperation({ operation: "partitionJoin", leftOn: ["id"], rightOn: [] }),
      /same non-zero number/
    );
    await assert.rejects(
      executeWorkerOperation({ operation: "partitionJoin", leftOn: ["id"], rightOn: ["id"], how: "cross" }),
      /Unsupported join type/
    );
  });

  await t.test("unknown operations fail with a useful error", async () => {
    await assert.rejects(
      executeWorkerOperation({ operation: "not-real" }),
      /Unknown worker operation/
    );
  });

  await t.test("transfer helper only transfers typed-array buffers when requested", () => {
    const values = new Float64Array([1, 2]);
    assert.deepEqual(transferableResult(values, true), [values.buffer]);
    assert.deepEqual(transferableResult(values, false), []);
    assert.deepEqual(transferableResult([1, 2], true), []);
  });
});


test("Node worker transport uses the shared operation implementation", async () => {
  const pool = new NodeWorkerPool({ size: 1 });
  try {
    const result = await pool.run(
      "polynomialBatch",
      { coefficients: [1, 2, 3], xs: [0, 1, 2] },
      { transferResult: true }
    );
    assert.ok(result instanceof Float64Array);
    assert.deepEqual(Array.from(result), [1, 6, 17]);
    assert.equal(pool.pendingCount, 0);
  } finally {
    await pool.close();
  }
});
