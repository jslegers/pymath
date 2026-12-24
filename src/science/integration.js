/** Numerical quadrature helpers: adaptive Simpson integration and composite trapezoidal rule. */
export function integrate(f,a,b,{absTol=1e-10,maxDepth=20}={}){
 if(typeof f!=="function")throw new TypeError("f must be a function");if(a===b)return 0;if(b<a)return-integrate(f,b,a,{absTol,maxDepth});
 const fa=f(a),fb=f(b),m=(a+b)/2,fm=f(m),whole=(b-a)*(fa+4*fm+fb)/6;
 function rec(l,r,fl,fr,fc,est,tol,depth){const mid=(l+r)/2,lm=(l+mid)/2,rm=(mid+r)/2,f1=f(lm),f2=f(rm),left=(mid-l)*(fl+4*f1+fc)/6,right=(r-mid)*(fc+4*f2+fr)/6,delta=left+right-est;if(depth<=0||Math.abs(delta)<=15*tol)return left+right+delta/15;return rec(l,mid,fl,fc,f1,left,tol/2,depth-1)+rec(mid,r,fc,fr,f2,right,tol/2,depth-1)}
 return rec(a,b,fa,fb,fm,whole,absTol,maxDepth)
}
export function trapezoid(f,a,b,n=1000){if(!Number.isInteger(n)||n<1)throw new RangeError("n must be positive");const h=(b-a)/n;let s=(f(a)+f(b))/2;for(let i=1;i<n;i++)s+=f(a+i*h);return s*h}
