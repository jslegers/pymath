let wasmPromise;
export async function loadWasm(){if(!wasmPromise)wasmPromise=import("./pkg/pymath_rust.js").then(async m=>{await m.default();return m}).catch(()=>null);return wasmPromise}
function stableHypot(values){let scale=0,ssq=1;for(const value of values){const a=Math.abs(Number(value));if(Number.isNaN(a))return NaN;if(a===Infinity)return Infinity;if(a!==0){if(scale<a){ssq=1+ssq*(scale/a)**2;scale=a}else ssq+=(a/scale)**2}}return scale===0?0:scale*Math.sqrt(ssq)}
export async function hypotBatch(values){const m=await loadWasm();if(m?.hypot_batch)return m.hypot_batch(Float64Array.from(values));return stableHypot(values)}
export async function polynomialBatch(coefficients,xs){const m=await loadWasm();if(m?.polynomial_batch)return m.polynomial_batch(Float64Array.from(coefficients),Float64Array.from(xs));return Float64Array.from(xs,x=>{let y=0;for(let i=coefficients.length-1;i>=0;i--)y=y*x+coefficients[i];return y})}

/** Async Rust/WASM matrix multiplication. SIMD is selected when the built module exposes it. */
export async function matmulBatch(a,b,m,k,n){const mod=await loadWasm();if(mod?.matmul_simd)return mod.matmul_simd(Float64Array.from(a),Float64Array.from(b),m,k,n);if(mod?.matmul_batch)return mod.matmul_batch(Float64Array.from(a),Float64Array.from(b),m,k,n);const out=new Float64Array(m*n);for(let i=0;i<m;i++)for(let p=0;p<k;p++)for(let j=0;j<n;j++)out[i*n+j]+=a[i*k+p]*b[p*n+j];return out}
