/**
 * SciPy-inspired numerical algorithms implemented in portable JavaScript.
 * API is intentionally focused on common stats, linear algebra, optimization,
 * integration, interpolation and special functions.
 */
import { asarray } from './ndarray.js';
import { linalg as npLinalg } from './advanced.js';
const finite=a=>Array.from(a).map(Number).filter(Number.isFinite);
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:NaN;
const variance=(a,ddof=0)=>{const m=mean(a);return a.length>ddof?a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-ddof):NaN;};
const erf=x=>{const s=x<0?-1:1,a=Math.abs(x),t=1/(1+0.3275911*a);return s*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-a*a));};
const normalCDF=x=>0.5*(1+erf(x/Math.SQRT2));
const normalPDF=x=>Math.exp(-x*x/2)/Math.sqrt(2*Math.PI);
export const stats=Object.freeze({
 describe(data){const a=finite(data).sort((x,y)=>x-y);if(!a.length)return {n:0,min:NaN,max:NaN,mean:NaN,variance:NaN,skewness:NaN,kurtosis:NaN};const m=mean(a),v=variance(a),sd=Math.sqrt(v),m3=mean(a.map(x=>(x-m)**3)),m4=mean(a.map(x=>(x-m)**4));return {n:a.length,min:a[0],max:a.at(-1),mean:m,variance:v,skewness:sd?m3/sd**3:NaN,kurtosis:v?m4/v**2-3:NaN};},
 median_abs_deviation(data){const a=finite(data),m=[...a].sort((x,y)=>x-y),med=m.length%2?m[(m.length-1)/2]:(m[m.length/2-1]+m[m.length/2])/2,d=a.map(x=>Math.abs(x-med)).sort((x,y)=>x-y);return d.length%2?d[(d.length-1)/2]:(d[d.length/2-1]+d[d.length/2])/2;},
 percentileofscore(data,score){const a=finite(data);if(!a.length)return NaN;return 100*a.filter(x=>x<=score).length/a.length;},
 linregress(x,y){if(x.length!==y.length||x.length<2)throw new RangeError('linregress requires equal arrays of length >= 2');const a=finite(x),b=finite(y);if(a.length!==x.length||b.length!==y.length)throw new TypeError('inputs must be finite');const mx=mean(a),my=mean(b),ssx=a.reduce((s,v)=>s+(v-mx)**2,0),sxy=a.reduce((s,v,i)=>s+(v-mx)*(b[i]-my),0),slope=sxy/ssx,intercept=my-slope*mx,r=this.pearsonr(a,b).statistic;return {slope,intercept,rvalue:r,pvalue:NaN,stderr:Math.sqrt(Math.max(0,(1-r*r)*b.reduce((s,v)=>s+(v-my)**2,0)/(x.length-2)/ssx))};},
 zscore(data,{ddof=0}={}){const a=finite(data),m=mean(a),sd=Math.sqrt(variance(a,ddof));return a.map(x=>(x-m)/sd);},
 pearsonr(x,y){if(x.length!==y.length||x.length<2)throw new RangeError('pearsonr requires equal arrays of length >= 2');const a=finite(x),b=finite(y);if(a.length!==b.length||a.length!==x.length)throw new TypeError('inputs must contain finite values');const ma=mean(a),mb=mean(b),num=a.reduce((s,v,i)=>s+(v-ma)*(b[i]-mb),0),den=Math.sqrt(a.reduce((s,v)=>s+(v-ma)**2,0)*b.reduce((s,v)=>s+(v-mb)**2,0));return {statistic:num/den,pvalue:NaN};},
 spearmanr(x,y){const rank=a=>{const ids=a.map((v,i)=>i).sort((i,j)=>a[i]-a[j]),r=Array(a.length);ids.forEach((id,k)=>{let l=k,h=k;while(h+1<ids.length&&a[ids[h+1]]===a[id])h++;for(let j=l;j<=h;j++)r[ids[j]]=(l+h)/2+1;k=h;});return r;};return this.pearsonr(rank(Array.from(x)),rank(Array.from(y)));},
 ttest1samp(data,popmean=0){const a=finite(data),m=mean(a),sd=Math.sqrt(variance(a,1));return {statistic:(m-popmean)/(sd/Math.sqrt(a.length)),pvalue:NaN,df:a.length-1};},
 norm:{pdf:normalPDF,cdf:normalCDF,ppf(p){if(!(p>0&&p<1))throw new RangeError('p must be in (0,1)');let lo=-10,hi=10;for(let i=0;i<80;i++){const m=(lo+hi)/2;if(normalCDF(m)<p)lo=m;else hi=m;}return (lo+hi)/2;}}
});
export const linalg=Object.freeze({...npLinalg,
 norm:(a,ord=2)=>npLinalg.norm(a,ord),
 lstsq(A,b){const x=asarray(A),y=asarray(b);if(x.ndim!==2||y.ndim!==1||x.shape[0]!==y.size)throw new RangeError('lstsq shape mismatch');const m=x.shape[0],n=x.shape[1],ata=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>{let s=0;for(let k=0;k<m;k++)s+=x.get(k,i)*x.get(k,j);return s;})),atb=Array.from({length:n},(_,i)=>{let s=0;for(let k=0;k<m;k++)s+=x.get(k,i)*y.get(k);return s;});const solution=npLinalg.solve(ata,atb);return {x:solution,residuals:[],rank:n,singularValues:[]};},
 eigvals(A){const x=asarray(A);if(x.ndim!==2||x.shape[0]!==x.shape[1])throw new RangeError('eigvals requires square matrix');const n=x.shape[0];if(n===1)return [x.get(0,0)];if(n===2){const a=x.get(0,0),b=x.get(0,1),c=x.get(1,0),d=x.get(1,1),tr=a+d,disc=(tr*tr-4*(a*d-b*c));return disc>=0?[(tr+Math.sqrt(disc))/2,(tr-Math.sqrt(disc))/2]:[{real:tr/2,imag:Math.sqrt(-disc)/2},{real:tr/2,imag:-Math.sqrt(-disc)/2}];}throw new RangeError('eigvals currently supports matrices up to 2x2');}
});
export const integrate=Object.freeze({
 trapezoid(y,x=null,dx=1){if(y.length<2)return 0;let s=0;for(let i=1;i<y.length;i++)s+=(Number(y[i])+Number(y[i-1]))*(x?(Number(x[i])-Number(x[i-1])):dx)/2;return s;},
 cumulative_trapezoid(y,x=null,dx=1,{initial=null}={}){const out=[];let acc=0;if(initial!==null)out.push(initial);for(let i=1;i<y.length;i++){acc+=(Number(y[i])+Number(y[i-1]))*(x?Number(x[i])-Number(x[i-1]):dx)/2;out.push(acc);}return out;},
 simpson(y,{dx=1}={}){if(y.length<2)return 0;if(y.length===2)return (y[0]+y[1])*dx/2;let n=y.length-1;if(n%2)n--;let s=Number(y[0])+Number(y[n]);for(let i=1;i<n;i++)s+=(i%2?4:2)*Number(y[i]);return s*dx/3+(n<y.length-1?(Number(y[n])+Number(y[n+1]))*dx/2:0);},
 quad(fn,a,b,{eps=1e-8,maxDepth=20}={}){const f=(x)=>Number(fn(x));const recurse=(l,r,fl,fm,fr,whole,depth)=>{const m=(l+r)/2,lm=(l+m)/2,rm=(m+r)/2,flm=f(lm),frm=f(rm),left=(m-l)*(fl+4*flm+fm)/6,right=(r-m)*(fm+4*frm+fr)/6;if(depth<=0||Math.abs(left+right-whole)<=15*eps)return left+right+(left+right-whole)/15;return recurse(l,m,fl,flm,fm,left,depth-1)+recurse(m,r,fm,frm,fr,right,depth-1);};const m=(a+b)/2,fa=f(a),fm=f(m),fb=f(b);return recurse(a,b,fa,fm,fb,(b-a)*(fa+4*fm+fb)/6,maxDepth);}
});
export const optimize=Object.freeze({
 minimize(fn,x0,{learningRate=0.01,maxIter=1000,tol=1e-8}={}){let x=Array.from(x0,Number),value=fn(x);for(let it=0;it<maxIter;it++){const g=x.map((_,i)=>{const h=1e-6*(1+Math.abs(x[i])),p=x.slice(),m=x.slice();p[i]+=h;m[i]-=h;return (fn(p)-fn(m))/(2*h);});const norm=Math.sqrt(g.reduce((s,v)=>s+v*v,0));if(norm<tol)return {x,fun:value,nit:it,success:true,message:'gradient tolerance reached'};let step=learningRate,accepted=false;for(let j=0;j<24;j++){const next=x.map((v,i)=>v-step*g[i]),nv=fn(next);if(nv<value){x=next;value=nv;accepted=true;break;}step*=0.5;}if(!accepted)break;}return {x,fun:value,nit:maxIter,success:false,message:'line search stopped'};},
 minimize_scalar(fn,{bracket=[-1,1],bounds=null,method='bounded',xatol=1e-8,maxIter=500}={}){let [a,b]=bounds??bracket;if(!(a<b))throw new RangeError('expected lower bound < upper bound');const gr=(Math.sqrt(5)-1)/2;let c=b-gr*(b-a),d=a+gr*(b-a),fc=fn(c),fd=fn(d),i=0;for(;i<maxIter&&Math.abs(b-a)>xatol;i++){if(fc<fd){b=d;d=c;fd=fc;c=b-gr*(b-a);fc=fn(c);}else{a=c;c=d;fc=fd;d=a+gr*(b-a);fd=fn(d);}}const x=(a+b)/2;return {x,fun:fn(x),nit:i,success:i<maxIter,message:'bounded search completed'};},
 brentq(fn,a,b,{xtol=1e-12,maxIter=100}={}){let fa=fn(a),fb=fn(b);if(fa*fb>0)throw new RangeError('root must be bracketed');for(let i=0;i<maxIter;i++){const m=(a+b)/2,fm=fn(m);if(Math.abs(fm)<xtol||Math.abs(b-a)<xtol)return m;if(fa*fm<=0){b=m;fb=fm;}else{a=m;fa=fm;}}return (a+b)/2;},
 root(fn,x0,{tol=1e-8,maxIter=100}={}){let x=Number(x0);for(let i=0;i<maxIter;i++){const y=fn(x);if(Math.abs(y)<tol)return {x,success:true,nit:i};const h=1e-6*(1+Math.abs(x)),d=(fn(x+h)-fn(x-h))/(2*h);if(!Number.isFinite(d)||d===0)break;x-=y/d;}return {x,success:false,nit:maxIter};}
});
export const interpolate=Object.freeze({
 interp1d(x,y,{kind='linear',fillValue=NaN}={}){if(x.length!==y.length||x.length<2)throw new RangeError('interp1d requires equal arrays with at least two points');const pairs=Array.from(x,(v,i)=>[Number(v),Number(y[i])]).sort((a,b)=>a[0]-b[0]);return q=>{q=Number(q);if(q<pairs[0][0]||q>pairs.at(-1)[0])return fillValue;let i=1;while(i<pairs.length&&pairs[i][0]<q)i++;const [x0,y0]=pairs[i-1],[x1,y1]=pairs[i];if(kind==='nearest')return q-x0<=x1-q?y0:y1;return y0+(y1-y0)*(q-x0)/(x1-x0);};}
});
export const special=Object.freeze({erf,erfc:x=>1-erf(x),gamma(z){const p=[676.5203681218851,-1259.1392167224028,771.3234287776531,-176.6150291621406,12.507343278686905,-0.13857109526572012,9.984369578019572e-6,1.5056327351493116e-7];if(z<0.5)return Math.PI/(Math.sin(Math.PI*z)*this.gamma(1-z));z-=1;let x=0.9999999999998099;for(let i=0;i<p.length;i++)x+=p[i]/(z+i+1);const t=z+p.length-0.5;return Math.sqrt(2*Math.PI)*t**(z+0.5)*Math.exp(-t)*x;}});
export const scipy=Object.freeze({stats,linalg,integrate,optimize,interpolate,special});
export default scipy;
