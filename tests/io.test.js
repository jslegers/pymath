import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { files, np, DataFrame } from "../src/index.js";
import * as nodeIO from "../src/node/io.js";

test("in-memory/browser file helpers round-trip JSON, NPY, and CSV", async () => {
  const jsonText = files.dumpJSON({ a: 1, b: [2, 3] });
  assert.deepEqual(await files.loadJSON(jsonText), { a: 1, b: [2, 3] });

  const arr = np.array([[1, 2], [3, 4]], { dtype: "int32" });
  const npyBytes = files.saveNPY(arr);
  const restored = await files.loadNPY(npyBytes);
  assert.deepEqual(restored.toArray(), [[1, 2], [3, 4]]);

  const df = new DataFrame([{ k: "x", v: 10 }, { k: "y", v: 20 }]);
  const csvText = files.saveCSV(df);
  const df2 = await files.loadCSV(csvText);
  assert.deepEqual(df2.toRecords(), [{ k: "x", v: 10 }, { k: "y", v: 20 }]);
});

test("Node filesystem helpers round-trip JSON, NPY, and CSV files", async () => {
  const dir = await mkdtemp(join(tmpdir(), "pymath-io-"));
  try {
    const jsonPath = join(dir, "sample.json");
    await nodeIO.saveJSONFile(jsonPath, { hello: "world", n: 42 });
    assert.deepEqual(await nodeIO.loadJSONFile(jsonPath), { hello: "world", n: 42 });

    const npyPath = join(dir, "matrix.npy");
    const arr = np.array([[1, 2, 3], [4, 5, 6]], { dtype: "float64" });
    await nodeIO.saveNPYFile(npyPath, arr);
    const loadedArr = await nodeIO.loadNPYFile(npyPath);
    assert.deepEqual(loadedArr.toArray(), [[1, 2, 3], [4, 5, 6]]);

    const csvPath = join(dir, "table.csv");
    const df = new DataFrame([{ a: 1, b: 2 }, { a: 3, b: 4 }]);
    await nodeIO.saveCSVFile(csvPath, df);
    const loadedDf = await nodeIO.loadCSVFile(csvPath);
    assert.deepEqual(loadedDf.toRecords(), [{ a: 1, b: 2 }, { a: 3, b: 4 }]);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
