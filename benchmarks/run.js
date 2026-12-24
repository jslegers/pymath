import {selectBackend} from "../src/runtime/adaptive.js";import {hypotBatch} from "../src/wasm/backend.js";
const values=Float64Array.from({length:250000},(_,i)=>Math.sin(i/17));
function stableHypot(a){let scale=0,ssq=1;for(const v of a){const x=Math.abs(v);if(x===Infinity)return Infinity;if(x!==0){if(scale<x){ssq=1+ssq*(scale/x)**2;scale=x}else ssq+=(x/scale)**2}}return scale===0?0:scale*Math.sqrt(ssq)}
const candidates={javascript:async a=>stableHypot(a),wasm_or_fallback:async a=>hypotBatch(a)};
console.log(JSON.stringify(await selectBackend(candidates,values),null,2));
