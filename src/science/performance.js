/** Optional acceleration hooks. Core remains dependency-free and always has a JS fallback. */
let blasBackend=null,simdBackend=null;
export function registerAccelerationBackend({blas=null,simd=null}={}){if(blas!==null&&typeof blas!=='function')throw new TypeError('blas must be a function');if(simd!==null&&typeof simd!=='function')throw new TypeError('simd must be a function');blasBackend=blas;simdBackend=simd;return getAccelerationInfo();}
export function clearAccelerationBackends(){blasBackend=null;simdBackend=null;}
export function acceleratedGemm(args){const backend=blasBackend??simdBackend;if(!backend)return null;const result=backend({...args,a:args.a,b:args.b});if(result&&typeof result.then==='function')throw new TypeError('acceleration backend must be synchronous');if(result==null)return null;return result instanceof Float64Array?result:Float64Array.from(result);}
/** Cache-blocked Float64 GEMM fallback for large row-major matrices. */
export function blockedGemm({a,b,m,k,n,blockSize=32}){if(a.length!==m*k||b.length!==k*n)throw new RangeError('matrix dimensions do not match buffers');const out=new Float64Array(m*n);for(let ii=0;ii<m;ii+=blockSize)for(let pp=0;pp<k;pp+=blockSize)for(let jj=0;jj<n;jj+=blockSize){const iEnd=Math.min(ii+blockSize,m),pEnd=Math.min(pp+blockSize,k),jEnd=Math.min(jj+blockSize,n);for(let i=ii;i<iEnd;i++)for(let p=pp;p<pEnd;p++){const v=a[i*k+p],base=i*n;for(let j=jj;j<jEnd;j++)out[base+j]+=v*b[p*n+j];}}return out;}

export function getAccelerationInfo(){return Object.freeze({backend:blasBackend?'blas':simdBackend?'simd':'javascript',blas:!!blasBackend,simd:!!simdBackend,storage:'columnar-js-arrays',fallback:'pure-javascript'});}

/** Reusable typed-array pool. Call release(buffer) when ownership ends. */
const pools = new Map();
export const memoryPool = Object.freeze({
  acquire(Type, length) { if(typeof Type!=='function'||!Number.isInteger(length)||length<0)throw new TypeError('acquire expects a typed-array constructor and non-negative length');const key=`${Type.name}:${length}`,bucket=pools.get(key);return bucket?.pop()??new Type(length); },
  release(view) { if(!ArrayBuffer.isView(view)||view instanceof DataView)throw new TypeError('release expects a typed array');const key=`${view.constructor.name}:${view.length}`;if(!pools.has(key))pools.set(key,[]);const bucket=pools.get(key);if(bucket.length<16){view.fill(0);bucket.push(view);} },
  clear(){pools.clear();},
  stats(){let buffers=0,bytes=0;for(const bucket of pools.values())for(const view of bucket){buffers++;bytes+=view.byteLength;}return Object.freeze({buffers,bytes,buckets:pools.size});}
});

/** Register optional WASM/SIMD kernels; unsupported kernels transparently fall back to JS. */
export function registerWasmKernels(kernels={}) { const allowed=['matmul','add','multiply','sum'];for(const key of Object.keys(kernels))if(!allowed.includes(key)||typeof kernels[key]!=='function')throw new TypeError(`invalid WASM kernel: ${key}`);wasmKernels={...kernels};return Object.keys(wasmKernels); }
let wasmKernels={};
export function runKernel(name,args,fallback){const fn=wasmKernels[name];if(fn){const value=fn(args);if(value!=null)return value;}return fallback();}

/** Chunked parallel map using workers when supplied, with deterministic local fallback. */
export async function parallelMap(values,mapper,{workerPool=null,chunkSize=16384}={}){const input=Array.from(values);if(!Number.isInteger(chunkSize)||chunkSize<1)throw new RangeError('chunkSize must be positive');if(workerPool?.map)return workerPool.map(input,mapper);const chunks=[];for(let i=0;i<input.length;i+=chunkSize)chunks.push(input.slice(i,i+chunkSize).map((v,j)=>mapper(v,i+j)));return chunks.flat();}

/** Dispatch serializable operations to a browser WorkerPool or NodeWorkerPool. */
export async function distributedMap(operation,chunks,{workerPool,payloadForChunk=(chunk)=>({values:chunk})}={}){if(!workerPool||typeof workerPool.run!=='function')throw new TypeError('distributedMap requires a worker pool with run()');if(!Array.isArray(chunks))throw new TypeError('chunks must be an array');return Promise.all(chunks.map(chunk=>workerPool.run(operation,payloadForChunk(chunk))));}

/** Small deferred computation graph. Operations run once, on evaluate(). */
export class LazyArray {
  constructor(shape,evaluator){this.shape=Object.freeze([...shape]);this._evaluator=evaluator;this._cache=null;}
  static from(value){return new LazyArray(value.shape??[value.length],()=>value);}
  map(fn){return new LazyArray(this.shape,()=>{const a=this.evaluate();return a.map? a.map(fn):Array.from(a,fn);});}
  zip(other,fn){other=other instanceof LazyArray?other:LazyArray.from(other);return new LazyArray(this.shape,()=>{const a=this.evaluate(),b=other.evaluate();return Array.from(a,(v,i)=>fn(v,b[i]));});}
  evaluate(){if(this._cache===null)this._cache=this._evaluator();return this._cache;}
  clear(){this._cache=null;return this;}
}

/** Distributed groupby using worker-side partial aggregation and deterministic coordinator merge. */
export async function distributedGroupBy(frame, by, aggregations = {}, { workerPool, partitions = 4 } = {}) {
  const keys=Array.isArray(by)?by:[by];
  for(const key of keys) if(!frame.columns.includes(key)) throw new RangeError(`unknown group key ${key}`);
  if(!Number.isInteger(partitions)||partitions<1) throw new RangeError('partitions must be positive');
  const records=frame.toRecords(), size=Math.ceil(records.length/partitions)||1, chunks=[];
  for(let i=0;i<records.length;i+=size) chunks.push(records.slice(i,i+size));
  const partial=async rows=>{
    const groups=new Map();
    for(const row of rows){const values=keys.map(k=>row[k]),id=JSON.stringify(values);let g=groups.get(id);if(!g){g={key:values,metrics:{}};for(const [col,ops] of Object.entries(aggregations))for(const op of(Array.isArray(ops)?ops:[ops]))g.metrics[`${col}:${op}`]={sum:0,count:0,min:Infinity,max:-Infinity};groups.set(id,g);}for(const [col,ops] of Object.entries(aggregations)){const v=row[col];if(v==null||!Number.isFinite(Number(v)))continue;for(const op of(Array.isArray(ops)?ops:[ops])){const m=g.metrics[`${col}:${op}`],n=Number(v);m.sum+=n;m.count++;m.min=Math.min(m.min,n);m.max=Math.max(m.max,n);}}}
    return [...groups.values()];
  };
  const parts=workerPool?.run?await Promise.all(chunks.map(rows=>workerPool.run('groupByPartial',{values:rows,keys,aggregations}))):await Promise.all(chunks.map(partial));
  const merged=new Map();for(const part of parts.flat()){const id=JSON.stringify(part.key);let g=merged.get(id);if(!g){g={key:part.key,metrics:{}};merged.set(id,g);}for(const [name,m] of Object.entries(part.metrics)){const t=g.metrics[name]??={sum:0,count:0,min:Infinity,max:-Infinity};t.sum+=m.sum;t.count+=m.count;t.min=Math.min(t.min,m.min);t.max=Math.max(t.max,m.max);}}
  const out=[];for(const g of merged.values()){const row=Object.fromEntries(keys.map((k,i)=>[k,g.key[i]]));for(const [name,m] of Object.entries(g.metrics)){const [col,op]=name.split(':');row[`${col}_${op}`]=op==='sum'?m.sum:op==='count'?m.count:op==='min'?(m.count?m.min:NaN):op==='max'?(m.count?m.max:NaN):(m.count?m.sum/m.count:NaN);}out.push(row);}const {DataFrame}=await import('./dataframe.js');return new DataFrame(out);
}


/** Shared CPU matmul used by WASM/WebGPU fallbacks (row-major, Float64). */
export function matmulCpu(a, b, m, k, n, { blockSize = 32 } = {}) {
  if (a.length !== m * k || b.length !== k * n) throw new RangeError("matrix dimensions do not match buffers");
  if (m * k * n >= 64 * 64 * 64) return blockedGemm({ a, b, m, k, n, blockSize });
  const out = new Float64Array(m * n);
  for (let i = 0; i < m; i++) {
    for (let p = 0; p < k; p++) {
      const v = a[i * k + p];
      const base = i * n;
      const brow = p * n;
      for (let j = 0; j < n; j++) out[base + j] += v * b[brow + j];
    }
  }
  return out;
}
