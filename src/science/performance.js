/** Optional acceleration hooks. Core remains dependency-free and always has a JS fallback. */
let blasBackend=null,simdBackend=null;
export function registerAccelerationBackend({blas=null,simd=null}={}){if(blas!==null&&typeof blas!=='function')throw new TypeError('blas must be a function');if(simd!==null&&typeof simd!=='function')throw new TypeError('simd must be a function');blasBackend=blas;simdBackend=simd;return getAccelerationInfo();}
export function clearAccelerationBackends(){blasBackend=null;simdBackend=null;}
export function acceleratedGemm(args){const backend=blasBackend??simdBackend;if(!backend)return null;const result=backend({...args,a:args.a,b:args.b});if(result&&typeof result.then==='function')throw new TypeError('acceleration backend must be synchronous');if(result==null)return null;return result instanceof Float64Array?result:Float64Array.from(result);}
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

/** Small deferred computation graph. Operations run once, on evaluate(). */
export class LazyArray {
  constructor(shape,evaluator){this.shape=Object.freeze([...shape]);this._evaluator=evaluator;this._cache=null;}
  static from(value){return new LazyArray(value.shape??[value.length],()=>value);}
  map(fn){return new LazyArray(this.shape,()=>{const a=this.evaluate();return a.map? a.map(fn):Array.from(a,fn);});}
  zip(other,fn){other=other instanceof LazyArray?other:LazyArray.from(other);return new LazyArray(this.shape,()=>{const a=this.evaluate(),b=other.evaluate();return Array.from(a,(v,i)=>fn(v,b[i]));});}
  evaluate(){if(this._cache===null)this._cache=this._evaluator();return this._cache;}
  clear(){this._cache=null;return this;}
}
