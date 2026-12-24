import test from 'node:test';
import assert from 'node:assert/strict';
import {DataFrame,readCSV,concat,merge} from '../src/science/dataframe.js';
import np from '../src/science/ndarray.js';
test('pandas-style DataFrame selection, filtering, sorting and describe',()=>{const d=new DataFrame([{name:'a',x:1},{name:'b',x:3},{name:'c',x:2}]);assert.deepEqual(d.get('x').toArray(),[1,3,2]);assert.deepEqual(d.filter(r=>r.x>1).get('name').toArray(),['b','c']);assert.deepEqual(d.sortValues('x').get('x').toArray(),[1,2,3]);assert.equal(d.describe().get('mean').at(0),2);});
test('pandas-style groupby, merge, concat and CSV',()=>{const a=new DataFrame([{k:'a',v:2},{k:'b',v:4},{k:'a',v:6}]);assert.deepEqual(a.groupBy('k').sum().toRecords(),[{k:'a',v_sum:8},{k:'b',v_sum:4}]);assert.equal(merge(a,new DataFrame([{k:'a',z:9}]),{on:'k'}).length,2);assert.equal(concat([a,a]).length,6);assert.deepEqual(readCSV('x,y\n1,2\n3,4').get('x').toArray(),[1,3]);});
test('expanded NumPy helpers',()=>{assert.deepEqual(np.stack([[1,2],[3,4]]).toArray(),[[1,2],[3,4]]);assert.deepEqual(np.cumsum([1,2,3]).toArray(),[1,3,6]);assert.deepEqual(np.diag([1,2]).toArray(),[[1,0],[0,2]]);assert.equal(np.quantile([1,2,3,4],.5),2.5);assert.deepEqual(np.where([1,0],[4,4],[9,9]).toArray(),[4,9]);});
