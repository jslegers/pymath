let wasmPromise;
export async function loadWasm(){if(!wasmPromise)wasmPromise=import("./pkg/pymath_rust.js").then(async m=>{await m.default();return m}).catch(()=>null);return wasmPromise}
function stableHypot(values){let scale=0,ssq=1;for(const value of values){const a=Math.abs(Number(value));if(Number.isNaN(a))return NaN;if(a===Infinity)return Infinity;if(a!==0){if(scale<a){ssq=1+ssq*(scale/a)**2;scale=a}else ssq+=(a/scale)**2}}return scale===0?0:scale*Math.sqrt(ssq)}
export async function hypotBatch(values){const m=await loadWasm();if(m?.hypot_batch)return m.hypot_batch(Float64Array.from(values));return stableHypot(values)}
export async function polynomialBatch(coefficients,xs){const m=await loadWasm();if(m?.polynomial_batch)return m.polynomial_batch(Float64Array.from(coefficients),Float64Array.from(xs));return Float64Array.from(xs,x=>{let y=0;for(let i=coefficients.length-1;i>=0;i--)y=y*x+coefficients[i];return y})}
