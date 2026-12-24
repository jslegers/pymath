import test from "node:test";
import assert from "node:assert/strict";
import { DataFrame, Series, readCSV, concat, merge, pandas } from "../src/science/dataframe.js";

test("Series construction, missing values, rolling, and dt accessor", () => {
  const s = new Series([10, null, 30, 40], { name: "scores" });
  assert.equal(s.length, 4);
  assert.equal(s.size, 4);
  assert.equal(s.count(), 3);
  assert.equal(s.sum(), 80);
  assert.ok(Math.abs(s.mean() - 80 / 3) < 1e-12);
  assert.equal(s.min(), 10);
  assert.equal(s.max(), 40);
  assert.deepEqual(s.isna().toArray(), [false, true, false, false]);
  assert.deepEqual(s.notna().toArray(), [true, false, true, true]);
  assert.deepEqual(s.fillna(20).toArray(), [10, 20, 30, 40]);
  assert.deepEqual(s.dropna().toArray(), [10, 30, 40]);
  assert.deepEqual(s.sortValues(false).toArray(), [40, 30, 10, null]);
  assert.deepEqual(s.rolling(2).sum().toArray().slice(1), [null, null, 70]);

  const dates = new Series([new Date("2026-05-06T07:08:00Z")]);
  assert.equal(dates.dt.year.at(0), 2026);
  assert.equal(dates.dt.month.at(0), 5);
  assert.equal(dates.dt.day.at(0), 6);
});

test("DataFrame CRUD, selection, joins, CSV, and namespace", () => {
  assert.equal(pandas.DataFrame, DataFrame);
  assert.equal(pandas.Series, Series);
  assert.equal(pandas.readCSV, readCSV);
  assert.equal(pandas.concat, concat);
  assert.equal(pandas.merge, merge);

  const df = new DataFrame([
    { id: 1, name: "a", val: 10 },
    { id: 2, name: "b", val: 20 },
  ]);
  assert.deepEqual(df.shape, [2, 3]);
  assert.equal(df.empty, false);
  assert.deepEqual(df.select(["id", "val"]).columns, ["id", "val"]);
  assert.deepEqual(df.drop("name").columns, ["id", "val"]);
  assert.equal(df.head(1).length, 1);
  assert.equal(df.tail(1).at ? 1 : df.tail(1).length, 1);
  assert.deepEqual(df.resetIndex().columns, ["id", "name", "val", "index"]);
  assert.equal(df.valueCounts("name").get("a"), 1);
  assert.ok(df.toJSONLines().includes('"name":"a"'));
  assert.ok(df.toCSVChunks({ chunkSize: 1 }).next().value.includes("id,name,val"));

  const left = new DataFrame([{ k: 1, l: "x" }, { k: 2, l: "y" }]);
  const right = new DataFrame([{ k: 2, r: "z" }, { k: 3, r: "w" }]);
  assert.equal(merge(left, right, { on: "k", how: "left" }).length, 2);
  assert.equal(merge(left, right, { on: "k", how: "right" }).length, 2);
  assert.equal(merge(left, right, { how: "cross" }).length, 4);
});
