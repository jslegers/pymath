import test from 'node:test';
import assert from 'node:assert/strict';
import { NDArray } from '../src/science/ndarray.js';
import { DataFrame } from '../src/science/dataframe.js';
import { distributedGroupBy, chooseExecutionBackend } from '../src/index.js';
import { NodeWorkerPool } from '../src/node/worker-pool.js';
import { webgpuFFT, createGPUResidentBuffer } from '../src/science/webgpu.js';

test('mixed advanced indices broadcast and obey separated-index placement',()=>{
 const a=NDArray.array([[[0,1],[2,3]],[[4,5],[6,7]],[[8,9],[10,11]]]);
 assert.deepEqual(a.getitem([0,2],[1,0],null).toArray(),[[2,3],[8,9]]);
 const b=NDArray.array([[0,1,2],[3,4,5],[6,7,8]]);
 const ix=NDArray.array([[0],[2]],{dtype:'int32'});
 assert.deepEqual(b.getitem(ix,[1,2]).shape,[2,2]);
 assert.deepEqual(b.getitem(ix,[1,2]).toArray(),[[1,2],[7,8]]);
 assert.deepEqual(a.getitem([0,2],null,[0,1]).shape,[2,2]);
 assert.deepEqual(b.getitem(NDArray.ELLIPSIS,[2,0]).toArray(),[[2,0],[5,3],[8,6]]);
});

test('backend policy is explicit and capability-aware',()=>{
 assert.equal(chooseExecutionBackend({size:1e7,gpuAvailable:true}).backend,'gpu');
 assert.equal(chooseExecutionBackend({size:1e7,wasmAvailable:true}).backend,'wasm');
 assert.equal(chooseExecutionBackend({size:1}).backend,'cpu');
 assert.throws(()=>chooseExecutionBackend({prefer:'gpu'}),/unavailable/);
});

test('distributed groupby merges worker partial aggregates',async()=>{
 const df=new DataFrame({team:['a','b','a','b','a'],score:[1,2,3,4,5]});
 const local=await distributedGroupBy(df,'team',{score:['sum','mean','count']},{partitions:2});
 assert.deepEqual(local.toRecords(),[{team:'a',score_sum:9,score_mean:3,score_count:3},{team:'b',score_sum:6,score_mean:3,score_count:2}]);
 const pool=new NodeWorkerPool({size:2});
 try { const remote=await distributedGroupBy(df,'team',{score:['sum','count']},{workerPool:pool,partitions:3}); assert.deepEqual(remote.toRecords(),[{team:'a',score_sum:9,score_count:3},{team:'b',score_sum:6,score_count:2}]); }
 finally { await pool.close(); }
});

test('GPU APIs fail explicitly when WebGPU is unavailable',async()=>{
 if(!globalThis.navigator?.gpu){await assert.rejects(()=>webgpuFFT([1,2,3]),/WebGPU is not available/);assert.throws(()=>createGPUResidentBuffer(null,16),/device/);}
});
