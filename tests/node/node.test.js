import test from "node:test";
import assert from "node:assert/strict";
import math, { Matrix } from "../../src/node/index.js";
import { NodeWorkerPool } from "../../src/node/worker-pool.js";

test("Node entry point exposes the math and scientific APIs", () => {
  assert.equal(math.hypot(3, 4), 5);
  assert.equal(Matrix.from([[1, 0], [0, 1]]).determinant(), 1);
});

test("Node worker pool runs batch operations", async (t) => {
  const pool = new NodeWorkerPool({ size: 2 });
  t.after(() => pool.close());

  const norm = await pool.run("hypotBatch", { values: [3, 4] });
  assert.equal(norm, 5);

  const polynomial = await pool.run("polynomialBatch", {
    coefficients: [1, 2, 3],
    xs: [0, 1, 2]
  });
  assert.deepEqual(Array.from(polynomial), [1, 6, 17]);
});

test("Node worker pool rejects unknown operations and use after close", async () => {
  const pool = new NodeWorkerPool({ size: 1 });
  await assert.rejects(pool.run("notAnOperation"), /Unknown worker operation/);
  await pool.close();
  await assert.rejects(pool.run("hypotBatch"), /closed/);
});
