import { test, expect } from "@playwright/test";

const fixtureUrl = "http://127.0.0.1:4173/tests/browser/fixture.html";

test.beforeEach(async ({ page }) => {
  await page.goto(fixtureUrl);
});

test("browser entry point exposes scalar and scientific APIs", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const math = await import("/src/index.js");
    return {
      hypot: math.default.hypot(3, 4),
      matrixDeterminant: math.Matrix.from([[2, 1], [5, 3]]).determinant(),
      hasBrowserWorkerPool: typeof math.WorkerPool === "function"
    };
  });

  expect(result.hypot).toBe(5);
  // LU elimination uses binary64 arithmetic; allow normal rounding noise.
  expect(result.matrixDeterminant).toBeCloseTo(1, 12);
  expect(result.hasBrowserWorkerPool).toBe(true);
});

test("browser worker pool executes batch operations", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const { WorkerPool } = await import("/src/index.js");
    const pool = new WorkerPool(new URL("/src/workers/compute-worker.js", location.origin), 2);
    try {
      const norm = await pool.run("hypotBatch", { values: [3, 4] });
      const polynomial = await pool.run("polynomialBatch", {
        coefficients: [1, 2, 3],
        xs: [0, 1, 2]
      });
      return { norm, polynomial: Array.from(polynomial) };
    } finally {
      pool.close();
    }
  });

  expect(result).toEqual({ norm: 5, polynomial: [1, 6, 17] });
});

test("browser worker pool reports unsupported operations", async ({ page }) => {
  const message = await page.evaluate(async () => {
    const { WorkerPool } = await import("/src/index.js");
    const pool = new WorkerPool(new URL("/src/workers/compute-worker.js", location.origin), 1);
    try {
      await pool.run("notAnOperation");
      return null;
    } catch (error) {
      return error.message;
    } finally {
      pool.close();
    }
  });

  expect(message).toMatch(/unknown operation/i);
});
