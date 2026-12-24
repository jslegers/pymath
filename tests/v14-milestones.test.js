import test from 'node:test';
import assert from 'node:assert/strict';
import { NDArray } from '../src/science/ndarray.js';
import { DataFrame } from '../src/science/dataframe.js';
import { distributedMerge, runWithRecovery } from '../src/science/distributed.js';
import { NodeWorkerPool } from '../src/node/worker-pool.js';
import { registerParquetAdapter, clearParquetAdapter, readParquetBatches, writeParquetBatches } from '../src/science/parquet.js';
import { toArrowRecordBatches } from '../src/science/arrow.js';
import { webgpuFFTOptimized, webgpuGemm } from '../src/science/webgpu.js';

test('NumPy-like mixed advanced assignment broadcasts values into selected coordinates',()=>{
 const a=NDArray.array([[0,1,2],[3,4,5],[6,7,8]]);
 a.setitem([0,2],[9,8,7]);
 assert.deepEqual(a.toArray(),[[9,8,7],[3,4,5],[9,8,7]]);
 const b=NDArray.array([[[0,1],[2,3]],[[4,5],[6,7]],[[8,9],[10,11]]]);
 b.setitem([0,2],null,[[-1,-2],[-3,-4]]);
 assert.deepEqual(b.getitem([0,2],null).toArray(),[[[-1,-2],[-3,-4]],[[-1,-2],[-3,-4]]]);
 assert.throws(()=>a.setitem([0,1],[[1,2,3],[4,5,6],[7,8,9]]),/cannot broadcast/);
});

test('distributed hash join supports differently named keys and local recovery',async()=>{
 const left=new DataFrame({id:[1,2,3,4],a:['a','b','c','d']});
 const right=new DataFrame({key:[3,1,4],b:['C','A','D']});
 const result=await distributedMerge(left,right,{leftOn:'id',rightOn:'key',how:'left',partitions:3});
 assert.deepEqual(result.toRecords().sort((x,y)=>x.id-y.id),[
  {id:1,a:'a',key:1,b:'A'},{id:2,a:'b',key:null,b:null},{id:3,a:'c',key:3,b:'C'},{id:4,a:'d',key:4,b:'D'}
 ]);
 let calls=0;const recovered=await runWithRecovery(['x'],async()=>{calls++;throw Error('worker lost');},{retries:1,fallback:()=>['local']});
 assert.equal(calls,2);assert.deepEqual(recovered,[['local']]);
});

test('distributed hash join executes partition tasks in Node workers',async()=>{
 const pool=new NodeWorkerPool({size:2});
 try{
  const left=new DataFrame({id:[1,2,3],v:[10,20,30]});const right=new DataFrame({id:[2,3],w:[200,300]});
  const out=await distributedMerge(left,right,{on:'id',partitions:2,workerPool:pool});
  assert.deepEqual(out.toRecords().sort((a,b)=>a.id-b.id),[{id:2,v:20,w:200},{id:3,v:30,w:300}]);
 }finally{await pool.close();}
});

test('Parquet adapter contract streams batches and writes through registered engine',async()=>{
 registerParquetAdapter({async *readBatches(){yield [{x:1},{x:2}];},async writeBatches(batches){const out=[];for await(const b of batches)out.push(b);return out.length;}});
 try{const frames=[];for await(const f of readParquetBatches('fixture.parquet'))frames.push(f);assert.equal(frames[0].length,2);assert.equal(await writeParquetBatches(frames),1);}finally{clearParquetAdapter();}
});

test('optional Arrow RecordBatch and GPU kernels fail with actionable environment errors',async()=>{
 await assert.rejects(()=>webgpuFFTOptimized([1,2,3]),/power-of-two/);
 if(!globalThis.navigator?.gpu){await assert.rejects(()=>webgpuFFTOptimized([1,2]),/WebGPU is not available/);await assert.rejects(()=>webgpuGemm([1],[1],1,1,1),/WebGPU is not available/);}
 await assert.rejects(async()=>{for await(const _ of toArrowRecordBatches([])){}},/apache-arrow/);
});
