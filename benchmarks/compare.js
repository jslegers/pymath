import {performance} from 'node:perf_hooks';
import {NDArray, matmul, DataFrame, mergeAsOf} from '../src/index.js';
const N=Number(process.env.BENCH_N??256), R=Number(process.env.BENCH_REPEATS??5);
const a=NDArray.array(Array.from({length:N},(_,i)=>Array.from({length:N},(_,j)=>Math.sin(i+j))));
const b=NDArray.array(Array.from({length:N},(_,i)=>Array.from({length:N},(_,j)=>Math.cos(i-j))));
const rows=Array.from({length:N*16},(_,i)=>({key:i%100,value:Math.sin(i)}));const df=new DataFrame(rows);
function bench(name,fn){fn();const samples=[];for(let i=0;i<R;i++){const t=performance.now();fn();samples.push(performance.now()-t);}samples.sort((x,y)=>x-y);return {name,median_ms:+samples[Math.floor(samples.length/2)].toFixed(3),min_ms:+samples[0].toFixed(3),repeats:R};}
const results=[bench('pymath.matmul',()=>matmul(a,b)),bench('javascript.reference.matmul',()=>{const out=Array(N*N).fill(0);for(let i=0;i<N;i++)for(let k=0;k<N;k++){const x=a.get(i,k);for(let j=0;j<N;j++)out[i*N+j]+=x*b.get(k,j);}}),bench('pymath.groupby-multi',()=>df.groupBy(['key']).sum()),bench('pymath.asof-join',()=>mergeAsOf(df,df,{leftOn:'value',rightOn:'value',direction:'nearest',tolerance:0.00001}))];
console.log(JSON.stringify({environment:{node:process.version,n:N,repeats:R,externalPythonLibraries:'run benchmarks/compare.py for NumPy/pandas'},results},null,2));
