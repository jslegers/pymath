import test from 'node:test';
import assert from 'node:assert/strict';
import { NDArray } from '../src/science/ndarray.js';
import { DataFrame, MultiIndex, Categorical } from '../src/science/dataframe.js';
import { readCSVChunks } from '../src/science/out_of_core.js';
import { webgpuMatmul } from '../src/science/webgpu.js';
import { NodeWorkerPool } from '../src/node/worker-pool.js';
import { distributedMap } from '../src/science/performance.js';

test('paired advanced indexing and assignment',()=>{
 const a=NDArray.array([[10,11,12],[20,21,22],[30,31,32]]);
 assert.deepEqual(a.advancedIndex([[0,2],[1,0]]).toArray(),[11,30]);
 a.setAdvanced([[0,2],[1,0]],[7,8]); assert.equal(a.get(0,1),7); assert.equal(a.get(2,0),8);
});
test('MultiIndex level selection, prefix slicing and sorting',()=>{
 const ix=new MultiIndex([['b',2],['a',1],['b',1]],['group','id']);
 assert.deepEqual(ix.getLevelValues('group'),['b','a','b']);
 assert.deepEqual(ix.sliceByPrefix(['b']).toArray(),[['b',2],['b',1]]);
 assert.deepEqual(ix.sort().toArray(),[['a',1],['b',1],['b',2]]);
 assert.deepEqual(ix.droplevel('group').toArray(),[[2],[1],[1]]);
});
test('categorical dictionary encoding preserves missing values',()=>{
 const c=new Categorical(['red','blue','red',null],{categories:['blue','red'],ordered:true});
 assert.deepEqual([...c.toCodes()],[1,0,1,-1]); assert.deepEqual(c.toArray(),['red','blue','red',null]); assert.equal(c.valueCounts().get('red'),2);
});
test('DataFrame categorical and setIndex',()=>{
 const df=new DataFrame([{region:'west',year:2024,v:2},{region:'east',year:2025,v:3}]);
 assert.deepEqual(df.categorical('region').getCategories(),['west','east']);
 const indexed=df.setIndex(['region','year']); assert.ok(indexed.index instanceof MultiIndex); assert.deepEqual(indexed.index.getLoc(['west',2024]),[0]);
});
test('out-of-core CSV reader emits bounded chunks',async()=>{
 const chunks=[]; for await(const df of readCSVChunks((async function*(){yield 'a,b\n1,x\n';yield '2,y\n3,z\n';})(),{chunkSize:2})) chunks.push(df.toRecords());
 assert.equal(chunks.length,2); assert.deepEqual(chunks[0],[{a:1,b:'x'},{a:2,b:'y'}]);
});
test('WebGPU reports unavailable instead of pretending to accelerate',async()=>{
 if(!globalThis.navigator?.gpu) await assert.rejects(()=>webgpuMatmul([1],[1],1,1,1),/WebGPU is not available/);
});

test('distributedMap dispatches serializable work to Node workers',async()=>{
 const pool=new NodeWorkerPool({size:2});
 try { const results=await distributedMap('polynomialBatch',[{coefficients:[1,2],xs:[1,2]},{coefficients:[0,3],xs:[2,4]}],{workerPool:pool,payloadForChunk:x=>x});
  assert.deepEqual(results.map(x=>Array.from(x)),[[3,5],[6,12]]);
 } finally { await pool.close(); }
});
