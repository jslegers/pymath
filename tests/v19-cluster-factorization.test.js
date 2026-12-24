import test from 'node:test';
import assert from 'node:assert/strict';
import { createQuorumClusterRegistry } from '../src/science/distributed-runtime.js';
import { blockedLU, blockedQR, blockedCholesky } from '../src/science/blocked-factorization.js';
const stores=()=>Array.from({length:3},()=>{const m=new Map();return {async get(k){return m.get(k)},async set(k,v){m.set(k,v)},async delete(k){m.delete(k)},async list(prefix){return [...m].filter(([k])=>k.startsWith(prefix)).map(([,v])=>v)}}});
const mul=(A,B)=>A.map((r,i)=>B[0].map((_,j)=>r.reduce((s,x,k)=>s+x*B[k][j],0)));
const transpose=A=>A[0].map((_,j)=>A.map(r=>r[j]));
const near=(A,B,tol=1e-8)=>A.every((r,i)=>r.every((x,j)=>Math.abs(x-B[i][j])<tol));
test('quorum registry replicates membership and rejects loss of write quorum',async()=>{
 const replicas=stores(),reg=createQuorumClusterRegistry({replicas,writeQuorum:2,now:()=>1000});
 await reg.register({id:'worker-a',endpoint:'http://127.0.0.1:8001',labels:{gpu:'yes'}});
 assert.equal((await reg.discover({labels:{gpu:'yes'}})).length,1);
 await reg.heartbeat('worker-a');assert.equal((await reg.discover()).length,1);
 replicas[0].set=async()=>{throw new Error('offline')};replicas[1].set=async()=>{throw new Error('offline')};
 await assert.rejects(()=>reg.register({id:'worker-b',endpoint:'http://127.0.0.1:8002'}),/quorum unavailable/);
});
test('blocked LU reconstructs pivoted matrix',()=>{
 const A=[[0,2,1],[1,1,0],[2,0,1]],{L,U,pivots}=blockedLU(A,{blockSize:2});
 assert.ok(near(mul(L,U),pivots.map(i=>A[i])));
});
test('blocked Householder QR reconstructs input and Q is orthogonal',()=>{
 const A=[[2,1,0],[1,3,1],[0,1,2]],{Q,R}=blockedQR(A,{blockSize:2});
 assert.ok(near(mul(Q,R),A));assert.ok(near(mul(transpose(Q),Q),[[1,0,0],[0,1,0],[0,0,1]]));
});
test('tiled Cholesky reconstructs SPD input',()=>{
 const A=[[4,2,2],[2,5,1],[2,1,3]],{L}=blockedCholesky(A,{blockSize:2});
 assert.ok(near(mul(L,transpose(L)),A));
});
