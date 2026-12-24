import {performance} from 'node:perf_hooks';
import {readFileSync} from 'node:fs';
import {NDArray, matmul, DataFrame, mergeAsOf} from '../src/index.js';
const N=Number(process.env.BENCH_N??256), R=Number(process.env.BENCH_REPEATS??5);
const a=NDArray.array(Array.from({length:N},(_,i)=>Array.from({length:N},(_,j)=>Math.sin(i+j))));
const b=NDArray.array(Array.from({length:N},(_,i)=>Array.from({length:N},(_,j)=>Math.cos(i-j))));
const rows=Array.from({length:N*16},(_,i)=>({key:i%100,value:Math.sin(i)}));const df=new DataFrame(rows);
function bench(name,fn){fn();const samples=[];for(let i=0;i<R;i++){const t=performance.now();fn();samples.push(performance.now()-t);}samples.sort((x,y)=>x-y);return {name,median_ms:+samples[Math.floor(samples.length/2)].toFixed(3),min_ms:+samples[0].toFixed(3),repeats:R};}
const results=[bench('pymath.matmul',()=>matmul(a,b)),bench('javascript.reference.matmul',()=>{const out=Array(N*N).fill(0);for(let i=0;i<N;i++)for(let k=0;k<N;k++){const x=a.get(i,k);for(let j=0;j<N;j++)out[i*N+j]+=x*b.get(k,j);}}),bench('pymath.groupby-multi',()=>df.groupBy(['key']).sum()),bench('pymath.asof-join',()=>mergeAsOf(df,df,{leftOn:'value',rightOn:'value',direction:'nearest',tolerance:0.00001}))];
const report={environment:{node:process.version,n:N,repeats:R,externalPythonLibraries:'run benchmarks/production-compare.py for NumPy/pandas/SciPy/Polars'},results};
const baselinePath=process.env.PYMATH_BENCH_BASELINE;
if(baselinePath){
 const baseline=JSON.parse(readFileSync(baselinePath,'utf8'));
 const limit=Number(process.env.PYMATH_MAX_SLOWDOWN??1.20);
 const failures=[];
 for(const result of results){const prior=baseline.results?.find(x=>x.name===result.name);if(prior&&Number.isFinite(prior.median_ms)&&prior.median_ms>0&&result.median_ms>prior.median_ms*limit)failures.push({name:result.name,current:result.median_ms,baseline:prior.median_ms,limit});}
 report.regressions=failures;
 console.log(JSON.stringify(report,null,2));
 if(failures.length)process.exitCode=1;
}else console.log(JSON.stringify(report,null,2));
