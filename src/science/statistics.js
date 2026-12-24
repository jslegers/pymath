/** Descriptive statistics helpers (mean, median, variance, stdev, quantile, covariance, correlation, mode). */
const dataOf=d=>{const a=Array.from(d,Number);if(!a.length||a.some(Number.isNaN))throw new RangeError("nonempty numeric data required");return a};
export const mean=d=>{const a=dataOf(d);return a.reduce((s,x)=>s+x,0)/a.length};
export function median(d){const a=dataOf(d).sort((x,y)=>x-y),m=a.length>>1;return a.length%2?a[m]:(a[m-1]+a[m])/2}
export function variance(d,{sample=true}={}){const a=dataOf(d);if(sample&&a.length<2)throw new RangeError("sample variance needs >=2 values");const m=mean(a);return a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-(sample?1:0))}
export const stdev=(d,o)=>Math.sqrt(variance(d,o));
export function quantile(d,q){if(q<0||q>1)throw new RangeError("q must be in [0,1]");const a=dataOf(d).sort((x,y)=>x-y),p=(a.length-1)*q,l=Math.floor(p),h=Math.ceil(p);return a[l]+(a[h]-a[l])*(p-l)}
export function covariance(x,y,{sample=true}={}){const a=dataOf(x),b=dataOf(y);if(a.length!==b.length||sample&&a.length<2)throw new RangeError("invalid lengths");const ma=mean(a),mb=mean(b);return a.reduce((s,v,i)=>s+(v-ma)*(b[i]-mb),0)/(a.length-(sample?1:0))}
export const correlation=(x,y)=>covariance(x,y)/(stdev(x)*stdev(y));
export function mode(d){const c=new Map();for(const x of dataOf(d))c.set(x,(c.get(x)||0)+1);let max=0,out=[];for(const [x,n]of c){if(n>max){max=n;out=[x]}else if(n===max)out.push(x)}if(max===1)throw new RangeError("no repeated mode");return out.length===1?out[0]:out}
