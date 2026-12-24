/** Optional acceleration hooks. Core remains dependency-free and always has a JS fallback. */
let blasBackend=null,simdBackend=null;
export function registerAccelerationBackend({blas=null,simd=null}={}){if(blas!==null&&typeof blas!=='function')throw new TypeError('blas must be a function');if(simd!==null&&typeof simd!=='function')throw new TypeError('simd must be a function');blasBackend=blas;simdBackend=simd;return getAccelerationInfo();}
export function clearAccelerationBackends(){blasBackend=null;simdBackend=null;}
export function acceleratedGemm(args){const backend=blasBackend??simdBackend;if(!backend)return null;const result=backend({...args,a:args.a,b:args.b});if(result&&typeof result.then==='function')throw new TypeError('acceleration backend must be synchronous');if(result==null)return null;return result instanceof Float64Array?result:Float64Array.from(result);}
export function getAccelerationInfo(){return Object.freeze({backend:blasBackend?'blas':simdBackend?'simd':'javascript',blas:!!blasBackend,simd:!!simdBackend,storage:'columnar-js-arrays',fallback:'pure-javascript'});}
