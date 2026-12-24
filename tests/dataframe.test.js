import test from 'node:test';
import assert from 'node:assert/strict';
import {DataFrame,readCSV,concat,merge} from '../src/science/dataframe.js';
import np from '../src/science/ndarray.js';
test('pandas-style DataFrame selection, filtering, sorting and describe',()=>{const d=new DataFrame([{name:'a',x:1},{name:'b',x:3},{name:'c',x:2}]);assert.deepEqual(d.get('x').toArray(),[1,3,2]);assert.deepEqual(d.filter(r=>r.x>1).get('name').toArray(),['b','c']);assert.deepEqual(d.sortValues('x').get('x').toArray(),[1,2,3]);assert.equal(d.describe().get('mean').at(0),2);});
test('pandas-style groupby, merge, concat and CSV',()=>{const a=new DataFrame([{k:'a',v:2},{k:'b',v:4},{k:'a',v:6}]);assert.deepEqual(a.groupBy('k').sum().toRecords(),[{k:'a',v_sum:8},{k:'b',v_sum:4}]);assert.equal(merge(a,new DataFrame([{k:'a',z:9}]),{on:'k'}).length,2);assert.equal(concat([a,a]).length,6);assert.deepEqual(readCSV('x,y\n1,2\n3,4').get('x').toArray(),[1,3]);});
test('expanded NumPy helpers',()=>{assert.deepEqual(np.stack([[1,2],[3,4]]).toArray(),[[1,2],[3,4]]);assert.deepEqual(np.cumsum([1,2,3]).toArray(),[1,3,6]);assert.deepEqual(np.diag([1,2]).toArray(),[[1,0],[0,2]]);assert.equal(np.quantile([1,2,3,4],.5),2.5);assert.deepEqual(np.where([1,0],[4,4],[9,9]).toArray(),[4,9]);});

test('missing values, date accessors, pivot, resampling and rolling windows', () => {
  const d = new DataFrame([
    { day: new Date('2026-01-01T10:00:00Z'), team: 'a', amount: 2 },
    { day: new Date('2026-01-01T12:00:00Z'), team: 'a', amount: NaN },
    { day: new Date('2026-01-02T10:00:00Z'), team: 'b', amount: 6 },
  ]);
  assert.deepEqual(d.dropna().get('amount').toArray(), [2, 6]);
  assert.deepEqual(d.fillna({ amount: 0 }).get('amount').toArray(), [2, 0, 6]);
  assert.equal(d.get('day').dt.year.at(0), 2026);
  assert.equal(d.pivotTable({ index: 'team', columns: 'team', values: 'amount', aggfunc: 'sum' }).length, 2);
  assert.equal(d.resample('1D', { on: 'day' }).sum().length, 2);
  assert.deepEqual(new DataFrame([{ x: 1 }, { x: 2 }, { x: 3 }]).get('x').rolling(2).mean().toArray().slice(1), [1.5, 2.5]);
});
test('multi-key joins, right/outer join and columnar interchange', () => {
  const l = new DataFrame([{ a: 1, b: 'x', v: 4 }, { a: 2, b: 'y', v: 5 }]);
  const r = new DataFrame([{ a: 1, b: 'x', w: 8 }, { a: 3, b: 'z', w: 9 }]);
  assert.equal(merge(l, r, { on: ['a', 'b'], how: 'outer', indicator: true }).length, 3);
  const exchanged = DataFrame.fromArrowTable(l.toArrowTable());
  assert.deepEqual(exchanged.toRecords(), l.toRecords());
});

test('JSON serialization preserves dates and NaN in numeric arrays', async () => {
  const { encodeDataFrameJSON, decodeDataFrameJSON, encodeArrayJSON, decodeArrayJSON } = await import('../src/science/serialization.js');
  const frame = new DataFrame([{ at: new Date('2026-03-04T00:00:00Z'), x: 1 }]);
  const restored = decodeDataFrameJSON(encodeDataFrameJSON(frame));
  assert.ok(restored.get('at').at(0) instanceof Date);
  const values = decodeArrayJSON(encodeArrayJSON(np.array([NaN, Infinity, -Infinity])));
  assert.ok(Number.isNaN(values.get(0)));
  assert.equal(values.get(1), Infinity);
  assert.equal(values.get(2), -Infinity);
});
