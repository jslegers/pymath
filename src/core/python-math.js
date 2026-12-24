const n=(x,k="x")=>{if(typeof x!=="number")throw new TypeError(`${k} must be a real number`);return x};
const domain=()=>{throw new RangeError("math domain error")};
/**
 * Public Math exports: exp2, x, x, r, r.
 * @public
 */
export const exp2=x=>{x=n(x);let r=2**x;if(r===Infinity&&Number.isFinite(x))throw new RangeError("math range error");return r};
/**
 * Public Math exports: log2, x, x.
 * @public
 */
export const log2=x=>{x=n(x);if(x<=0)domain();return Math.log2(x)};
/**
 * Public Math exports: log10, x, x.
 * @public
 */
export const log10=x=>{x=n(x);if(x<=0)domain();return Math.log10(x)};
/**
 * Public Math exports: log1p, x, x.
 * @public
 */
export const log1p=x=>{x=n(x);if(x< -1)domain();return Math.log1p(x)};
/**
 * Public Math exports: acosh, x, x.
 * @public
 */
export const acosh=x=>{x=n(x);if(x<1)domain();return Math.acosh(x)};
/**
 * Public Math exports: atanh, x, x.
 * @public
 */
export const atanh=x=>{x=n(x);if(Math.abs(x)>1)domain();return Math.atanh(x)};
/**
 * Public Math exports: asin, x, x.
 * @public
 */
export const asin=x=>{x=n(x);if(Math.abs(x)>1)domain();return Math.asin(x)};
/**
 * Public Math exports: acos, x, x.
 * @public
 */
export const acos=x=>{x=n(x);if(Math.abs(x)>1)domain();return Math.acos(x)};
/**
 * Public Math API: pow.
 * @public
 */
export function pow(x,y){x=n(x);y=n(y);const r=x**y;if(Number.isNaN(r))domain();if(r===Infinity&&Number.isFinite(x)&&Number.isFinite(y))throw new RangeError("math range error");return r}
/**
 * Public Math API: remainder.
 * @public
 */
export function remainder(x,y){x=n(x);y=n(y);if(!Number.isFinite(x)||!Number.isFinite(y)||y===0)domain();const q=x/y,l=Math.floor(q),f=q-l,k=f<.5?l:f>.5?l+1:(l%2===0?l:l+1);return x-y*k}
/**
 * Public Math API: frexp.
 * @public
 */
export function frexp(x){x=n(x);if(x===0||!Number.isFinite(x))return[x,0];const sign=x<0?-1:1;let a=Math.abs(x),adj=0;if(a<2**-1022){a*=2**54;adj=-54}const d=new DataView(new ArrayBuffer(8));d.setFloat64(0,a);const e=((d.getUint32(0)>>>20)&2047)-1022+adj;return[sign*a/2**e,e]}
/**
 * Public Math API: ldexp.
 * @public
 */
export function ldexp(x,i){x=n(x);if(!Number.isInteger(i))throw new TypeError("i must be an integer");const r=x*2**i;if(r===Infinity&&Number.isFinite(x))throw new RangeError("math range error");return r}
/**
 * Public Math API: ulp.
 * @public
 */
export function ulp(x){x=n(x);if(Number.isNaN(x))return x;if(!Number.isFinite(x))return Infinity;if(x===0)return Number.MIN_VALUE;const a=Math.abs(x);if(a>=2**52)return 2**(Math.floor(Math.log2(a))-52);const d=new DataView(new ArrayBuffer(8));d.setFloat64(0,a);let h=d.getUint32(0),l=d.getUint32(4);if(l===0xffffffff){l=0;h++}else l++;d.setUint32(0,h);d.setUint32(4,l);return d.getFloat64(0)-a}
/**
 * Public Math API: nextafter.
 * @public
 */
export function nextafter(x,y,steps=1){x=n(x);y=n(y);if(!Number.isInteger(steps)||steps<0)throw new TypeError("steps must be nonnegative integer");if(steps===0||x===y)return x;if(Number.isNaN(x)||Number.isNaN(y))return NaN;if(x===0)return(y<0?-1:1)*Number.MIN_VALUE;const d=new DataView(new ArrayBuffer(8));for(let i=0;i<steps&&x!==y;i++){d.setFloat64(0,x);let h=d.getUint32(0),l=d.getUint32(4);const up=(y>x)===(x>0);if(up){if(l===0xffffffff){l=0;h++}else l++}else{if(l===0){l=0xffffffff;h--}else l--}d.setUint32(0,h);d.setUint32(4,l);x=d.getFloat64(0)}return x}
/**
 * Public Math API: fma.
 * @public
 */
export function fma(x,y,z){x=n(x);y=n(y);z=n(z);return typeof Math.fma==="function"?Math.fma(x,y,z):x*y+z}
/**
 * Public Math API: sumprod.
 * @public
 */
export function sumprod(p,q){const a=Array.from(p),b=Array.from(q);if(a.length!==b.length)throw new RangeError("Inputs are not the same length");let s=0,c=0;for(let i=0;i<a.length;i++){const v=n(a[i])*n(b[i]),t=s+v;c+=Math.abs(s)>=Math.abs(v)?(s-t)+v:(v-t)+s;s=t}return s+c}

// Additional CPython math names. These are binary64 implementations; gamma/erf
// are approximations and should not be used where correctly-rounded results matter.
/**
 * Public Math exports: fabs, x.
 * @public
 */
export const fabs = x => Math.abs(n(x));
/**
 * Public Math API: prod.
 * @public
 */
export function prod(iterable, start = 1) {
  let result = start;
  for (const value of iterable) {
    if (typeof value === "bigint" && typeof result === "number" && result === 1) result = 1n;
    if (typeof result === "bigint" || typeof value === "bigint") {
      if (typeof result !== "bigint" || typeof value !== "bigint")
        throw new TypeError("prod() cannot mix BigInt and Number");
    }
    result *= value;
  }
  return result;
}
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7
];
/**
 * Public Math API: lgamma.
 * @public
 */
export function lgamma(z) {
  z = n(z);
  if (Number.isNaN(z)) return NaN;
  if (z === Infinity) return Infinity;
  if (z === -Infinity || (z <= 0 && Number.isInteger(z))) throw new RangeError("math domain error");
  if (z < 0.5) return Math.log(Math.PI) - Math.log(Math.abs(Math.sin(Math.PI*z))) - lgamma(1-z);
  z -= 1;
  let x = LANCZOS[0];
  for (let i=1;i<LANCZOS.length;i++) x += LANCZOS[i]/(z+i);
  const t = z + 7.5;
  return 0.9189385332046727 + (z+0.5)*Math.log(t)-t+Math.log(x);
}
/**
 * Public Math API: gamma.
 * @public
 */
export function gamma(z) {
  z = n(z);
  if (z > 0) { const g=lgamma(z); return g > Math.log(Number.MAX_VALUE) ? Infinity : Math.exp(g); }
  if (z <= 0 && Number.isInteger(z)) throw new RangeError("math domain error");
  const sign = Math.sin(Math.PI*z) < 0 ? -1 : 1;
  const g = lgamma(z);
  return sign * (g > Math.log(Number.MAX_VALUE) ? Infinity : Math.exp(g));
}
/**
 * Public Math API: erf.
 * @public
 */
export function erf(x) {
  x=n(x); if (Number.isNaN(x)) return NaN; if (x===0) return 0; if (x===Infinity) return 1; if (x===-Infinity) return -1;
  const sign=x<0?-1:1, a=Math.abs(x), t=1/(1+0.3275911*a);
  const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-a*a);
  return sign*y;
}
/**
 * Public Math exports: erfc, x.
 * @public
 */
export const erfc = x => 1-erf(x);
