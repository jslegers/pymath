/** Browser Web Worker message handler dispatching hypotBatch and polynomialBatch operations. */
import {hypotBatch,polynomialBatch} from "../wasm/backend.js";
self.onmessage=async e=>{const{id,operation,values,coefficients,xs}=e.data;try{const result=operation==="hypotBatch"?await hypotBatch(values):operation==="polynomialBatch"?await polynomialBatch(coefficients,xs):(()=>{throw new Error("unknown operation")})();self.postMessage({id,result})}catch(err){self.postMessage({id,error:{message:err.message,name:err.name}})}};
