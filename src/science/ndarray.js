import { acceleratedGemm, blockedGemm } from './performance.js';
/** NumPy-inspired n-dimensional arrays. Basic indexing/reshape/transpose return shared-buffer views. */
const product = xs => xs.reduce((a,b)=>a*b,1);
const DTYPES = Object.freeze({float64:Float64Array,float32:Float32Array,int32:Int32Array,uint32:Uint32Array,int16:Int16Array,uint16:Uint16Array,int8:Int8Array,uint8:Uint8Array,bool:Uint8Array});
const DTYPE_NAMES = new Map(Object.entries(DTYPES).map(([k,v])=>[v,k]));
const dtypeCtor = dtype => { if(typeof dtype==='function' && DTYPE_NAMES.has(dtype)) return dtype; const C=DTYPES[String(dtype??'float64').toLowerCase()]; if(!C) throw new TypeError(`unsupported dtype: ${dtype}`); return C; };
const shapeOf = v => { if(!Array.isArray(v)&&!ArrayBuffer.isView(v))return []; if(!v.length)return [0];const c=shapeOf(v[0]);for(let i=1;i<v.length;i++){const s=shapeOf(v[i]);if(s.length!==c.length||s.some((x,j)=>x!==c[j]))throw new RangeError('array must be rectangular');}return [v.length,...c]; };
const flattenValues=(v,o=[])=>{if(Array.isArray(v)||ArrayBuffer.isView(v))for(const x of v)flattenValues(x,o);else o.push(v);return o;};
const stridesOf=s=>s.map((_,i)=>product(s.slice(i+1)));
const coords=(i,s)=>{const st=stridesOf(s),c=[];for(let d=0;d<s.length;d++)c[d]=Math.floor(i/st[d])%s[d];return c;};
const flatIndex=(c,s)=>c.reduce((n,x,i)=>n+x*stridesOf(s)[i],0);
const nested=(a,s,offset={i:0})=>!s.length?a[offset.i++]:Array.from({length:s[0]},()=>nested(a,s.slice(1),offset));
const dims=s=>{const a=Array.isArray(s)?[...s]:[s];if(a.some(x=>!Number.isInteger(x)||x<0))throw new RangeError('invalid shape');return a;};
const normAxis=(a,n)=>{if(a===undefined||a===null)return null;a=a<0?a+n:a;if(!Number.isInteger(a)||a<0||a>=n)throw new RangeError('axis out of bounds');return a;};
const bshape=(a,b)=>{const n=Math.max(a.length,b.length),s=[];for(let i=0;i<n;i++){const x=a[a.length-n+i]??1,y=b[b.length-n+i]??1;if(x!==y&&x!==1&&y!==1)throw new RangeError('operands could not be broadcast');s.push(Math.max(x,y));}return s;};
const isSlice=x=>x&&typeof x==='object'&&!Array.isArray(x)&&!(x instanceof Date)&&!ArrayBuffer.isView(x);
function sliceIndices(n,s={}){let step=s.step??1;if(!Number.isInteger(step)||step===0)throw new RangeError('slice step cannot be zero');let start=s.start??(step>0?0:n-1),stop=s.stop??(step>0?n:-1);if(start<0)start+=n;if(stop<0&&s.stop!==undefined)stop+=n;if(step>0){start=Math.max(0,Math.min(n,start));stop=Math.max(0,Math.min(n,stop));}else{start=Math.max(-1,Math.min(n-1,start));stop=Math.max(-1,Math.min(n-1,stop));}const a=[];if(step>0)for(let i=start;i<stop;i+=step)a.push(i);else for(let i=start;i>stop;i+=step)a.push(i);return a;}
const isSharedStorage = v => v && typeof v === 'object' && v.data && ArrayBuffer.isView(v.data) && typeof v.dtype === 'string';
const hasNullMask = m => { if (!m) return false; if (Array.isArray(m)) return m.some(Boolean); if (ArrayBuffer.isView(m)) { for (let i = 0; i < m.length; i++) if (m[i]) return true; return false; } return Boolean(m); };
/**
 * N-dimensional typed-array container with shape-aware operations.
 * @public
 */
export class NDArray {
 constructor(data,shape,options={}){const shared=isSharedStorage(data)?data:null;const nullMask=options.nullMask??shared?.nullMask??null;const rawData=shared?shared.data:data;const C=dtypeCtor(options.dtype??shared?.dtype??(ArrayBuffer.isView(rawData)?DTYPE_NAMES.get(rawData.constructor):'float64'));const values=(shared&&!hasNullMask(nullMask)&&rawData instanceof C)?rawData:(rawData instanceof C?rawData:C.from(rawData??[]));this.data=values;this.storage=shared&&!hasNullMask(nullMask)?shared:null;this.shape=Object.freeze([...shape]);this.ndim=shape.length;this.size=product(shape);this.dtype=DTYPE_NAMES.get(C);this.strides=Object.freeze([...(options.strides??stridesOf(shape))]);this.offset=options.offset??(this.storage?.offset??0);this.isView=!!options.isView;if(shape.some(x=>!Number.isInteger(x)||x<0)||this.strides.length!==shape.length)throw new RangeError('invalid shape/strides');if(this.size){let lo=this.offset,hi=this.offset;for(let i=0;i<shape.length;i++){const d=(shape[i]-1)*this.strides[i];if(d<0)lo+=d;else hi+=d;}if(lo<0||hi>=values.length)throw new RangeError('view exceeds backing storage');}}
 static array(v,options={}){return new NDArray(flattenValues(v),shapeOf(v),options);} static from(v,shape,options={}){return new NDArray(flattenValues(v),shape??[v.length],options);}
 static zeros(s,dtype='float64'){s=dims(s);const C=dtypeCtor(dtype);return new NDArray(new C(product(s)),s,{dtype});} static ones(s,dtype='float64'){const a=NDArray.zeros(s,dtype);a.data.fill(1);return a;} static full(s,v,dtype='float64'){const a=NDArray.zeros(s,dtype);a.data.fill(v);return a;}
 static arange(start,stop,step=1,dtype='float64'){if(stop===undefined){stop=start;start=0;}if(!Number.isFinite(step)||!step)throw new RangeError('step must be finite and non-zero');const n=Math.max(0,Math.ceil((stop-start)/step));return new NDArray(Float64Array.from({length:n},(_,i)=>start+i*step),[n],{dtype});}
 static linspace(a,b,n=50,endpoint=true){if(!Number.isInteger(n)||n<0)throw new RangeError('invalid num');const den=endpoint?Math.max(1,n-1):Math.max(1,n);return new NDArray(Float64Array.from({length:n},(_,i)=>n===1?a:a+(b-a)*i/den),[n]);}
 static eye(n,m=n,k=0,dtype='float64'){const a=NDArray.zeros([n,m],dtype);for(let i=0;i<n;i++){const j=i+k;if(j>=0&&j<m)a.set(i,j,1);}return a;}
 _offset(c){if(c.length!==this.ndim)throw new RangeError('one index per dimension required');let o=this.offset;for(let d=0;d<c.length;d++){let x=c[d];if(!Number.isInteger(x))throw new TypeError('indices must be integers');if(x<0)x+=this.shape[d];if(x<0||x>=this.shape[d])throw new RangeError('index out of bounds');o+=x*this.strides[d];}return o;}
 get(...c){return this.data[this._offset(c)];} set(...args){const v=args.pop();this.data[this._offset(args)]=v;return this;}
 toArray(){const out=new Float64Array(this.size);for(let i=0;i<this.size;i++)out[i]=this._valueAtFlat(i);return nested(out,this.shape);} tolist(){return this.toArray();} item(){if(this.size!==1)throw new RangeError('item requires one element');return this._valueAtFlat(0);} _valueAtFlat(i){if(this._isContiguousC())return this.data[this.offset+i];let rem=i,off=this.offset;for(let d=this.ndim-1;d>=0;d--){const c=rem%this.shape[d];rem=Math.floor(rem/this.shape[d]);off+=c*this.strides[d];}return this.data[off];} _isContiguousC(){let expected=1;for(let d=this.ndim-1;d>=0;d--){if(this.strides[d]!==expected)return false;expected*=this.shape[d];}return true;}
 copy(){const C=dtypeCtor(this.dtype),out=new C(this.size);if(this._isContiguousC&&this._isContiguousC()){out.set(this.data.subarray(this.offset,this.offset+this.size));}else{for(let i=0;i<this.size;i++)out[i]=this._valueAtFlat(i);}return new NDArray(out,this.shape,{dtype:this.dtype});}
 reshape(...r){let s=r.length===1&&Array.isArray(r[0])?[...r[0]]:r;const neg=s.indexOf(-1);if(neg>=0){const known=product(s.filter(x=>x!==-1));if(s.lastIndexOf(-1)!==neg||!known||this.size%known)throw new RangeError('cannot reshape');s[neg]=this.size/known;}if(product(s)!==this.size)throw new RangeError('cannot reshape');const contiguous=this.strides.every((x,i)=>x===stridesOf(this.shape)[i]);const a=contiguous?this:new NDArray(this.copy().data,this.shape,{dtype:this.dtype});return new NDArray(a.data,s,{dtype:this.dtype,offset:a.offset,strides:stridesOf(s),isView:true});}
 transpose(...axes){if(!axes.length)axes=this.shape.map((_,i)=>this.ndim-1-i);if(axes.length===1&&Array.isArray(axes[0]))axes=axes[0];if(axes.length!==this.ndim||new Set(axes).size!==this.ndim||axes.some(x=>!Number.isInteger(x)||x<0||x>=this.ndim))throw new RangeError('invalid axes');return new NDArray(this.data,axes.map(i=>this.shape[i]),{dtype:this.dtype,offset:this.offset,strides:axes.map(i=>this.strides[i]),isView:true});}
 T(){return this.transpose();}
 /** NumPy-like mixed advanced indexing. Advanced index arrays broadcast together and always return a copy. */
 getitem(...selectors){
  const ELLIPSIS=NDArray.ELLIPSIS, NEWAXIS=NDArray.NEWAXIS;
  if(selectors.length===1&&Array.isArray(selectors[0])&&selectors[0].__indexTuple)selectors=[...selectors[0]];
  const ell=selectors.indexOf(ELLIPSIS);if(ell>=0){if(selectors.lastIndexOf(ELLIPSIS)!==ell)throw new RangeError('an index can only have a single ellipsis');const consumed=selectors.filter(x=>x!==NEWAXIS&&x!==ELLIPSIS).length;selectors.splice(ell,1,...Array(Math.max(0,this.ndim-consumed)).fill(null));}
  const consumed=selectors.filter(x=>x!==NEWAXIS).length;if(consumed>this.ndim)throw new RangeError('too many indices');while(selectors.filter(x=>x!==NEWAXIS).length<this.ndim)selectors.push(null);
  const specs=[];let axis=0;for(const q of selectors){if(q===NEWAXIS){specs.push({kind:'newaxis'});continue;}const n=this.shape[axis];if(Number.isInteger(q)){let v=q<0?q+n:q;if(v<0||v>=n)throw new RangeError('index out of bounds');specs.push({kind:'scalar',value:v,axis:axis++});continue;}if(q==null||(isSlice(q)&&!(q instanceof NDArray))){const ix=sliceIndices(n,q??{});specs.push({kind:'basic',values:ix,axis:axis++});continue;}let vals,sh;if(q instanceof NDArray){vals=Array.from({length:q.size},(_,i)=>q._valueAtFlat(i));sh=[...q.shape];}else if(Array.isArray(q)||ArrayBuffer.isView(q)){vals=Array.from(q);sh=[vals.length];}else throw new TypeError('unsupported index selector');if(vals.length&&vals.every(v=>typeof v==='boolean')){if(vals.length!==n)throw new RangeError('boolean index shape mismatch');vals=vals.flatMap((v,i)=>v?[i]:[]);sh=[vals.length];}vals=vals.map(v=>{if(!Number.isInteger(v))throw new TypeError('advanced indices must be integers or booleans');v=v<0?v+n:v;if(v<0||v>=n)throw new RangeError('index out of bounds');return v;});specs.push({kind:'advanced',values:vals,shape:sh,axis:axis++});}
  const adv=specs.map((s,i)=>s.kind==='advanced'?i:-1).filter(i=>i>=0);let advShape=[];if(adv.length){advShape=[...specs[adv[0]].shape];for(const i of adv.slice(1))advShape=bshape(advShape,specs[i].shape);}
  const advContiguous=adv.length<2||adv.every((v,i)=>i===0||v===adv[i-1]+1);const firstAdv=adv[0]??-1;const basicBefore=specs.slice(0,firstAdv).filter(s=>s.kind==='basic'||s.kind==='newaxis').map(s=>s.kind==='newaxis'?1:s.values.length);const basicAfter=specs.slice(firstAdv+1).filter(s=>s.kind==='basic'||s.kind==='newaxis').map(s=>s.kind==='newaxis'?1:s.values.length);const basicAll=specs.filter(s=>s.kind==='basic'||s.kind==='newaxis').map(s=>s.kind==='newaxis'?1:s.values.length);const outShape=adv.length?(advContiguous?[...basicBefore,...advShape,...basicAfter]:[...advShape,...basicAll]):basicAll;
  const size=product(outShape),C=dtypeCtor(this.dtype),out=new C(size);const advOffset=advContiguous?basicBefore.length:0;const advRank=advShape.length;
  for(let z=0;z<size;z++){const oc=coords(z,outShape);const ac=advRank?oc.slice(advOffset,advOffset+advRank):[];const src=new Array(this.ndim);let basicPos=0;for(let si=0;si<specs.length;si++){const sp=specs[si];if(sp.kind==='newaxis'){basicPos++;continue;}if(sp.kind==='scalar'){src[sp.axis]=sp.value;continue;}if(sp.kind==='basic'){const outPos=adv.length?(advContiguous?(si<firstAdv?basicPos:advOffset+advRank+(basicPos-basicBefore.length)):(advRank+basicPos)):basicPos;const c=oc[outPos]??0;src[sp.axis]=sp.values[c];basicPos++;continue;}let idx=0;const pad=advRank-sp.shape.length;for(let d=0;d<sp.shape.length;d++){const c=sp.shape[d]===1?0:ac[pad+d];idx=idx*sp.shape[d]+c;}src[sp.axis]=sp.values[idx];}
   let off=this.offset;for(let d=0;d<src.length;d++)off+=src[d]*this.strides[d];out[z]=this.data[off];}
  return new NDArray(out,outShape,{dtype:this.dtype});
 }
 getItem(...selectors){return this.getitem(...selectors);}
 /** NumPy-style indexed assignment. The final argument is broadcast to the selected shape. */
 setitem(...args){
  if(args.length<2)throw new TypeError('setitem requires an index and a value');
  const value=args.pop();let selectors=args;
  if(selectors.length===1&&Array.isArray(selectors[0])&&selectors[0].__indexTuple)selectors=[...selectors[0]];
  const logical=NDArray.arange(this.size).reshape(this.shape), selected=logical.getitem(...selectors);
  const rhs=value instanceof NDArray?value:NDArray.array(value);
  const outShape=selected.shape, rhsShape=rhs.shape;
  let broadcast;try{broadcast=bshape(outShape,rhsShape);}catch{throw new RangeError(`assignment value shape [${rhsShape}] cannot broadcast to indexed shape [${outShape}]`);}
  if(broadcast.length!==outShape.length||broadcast.some((n,i)=>n!==outShape[i]))throw new RangeError(`assignment value shape [${rhsShape}] cannot broadcast to indexed shape [${outShape}]`);
  const outCoords=coords;const rank=outShape.length;
  for(let i=0;i<selected.size;i++){
   const target=selected._valueAtFlat(i), targetCoords=outCoords(i,outShape), srcCoords=new Array(rhs.ndim);
   const pad=rank-rhs.ndim;
   for(let d=0;d<rhs.ndim;d++){const od=pad+d;srcCoords[d]=rhs.shape[d]===1?0:(targetCoords[od]??0);}
   const logicalCoords=outCoords(target,this.shape);this.data[this._offset(logicalCoords)]=rhs.ndim?rhs.get(...srcCoords):rhs._valueAtFlat(0);
  }
  return this;
 }
 setItem(...args){return this.setitem(...args);}
 static indexTuple(...selectors){const tuple=[...selectors];Object.defineProperty(tuple,'__indexTuple',{value:true});return tuple;}
 static get ELLIPSIS(){return Symbol.for('pymath.ndarray.ellipsis');} static get NEWAXIS(){return Symbol.for('pymath.ndarray.newaxis');}
 /** Basic slicing returns a shared-buffer view; advanced integer/boolean indexing returns a copy. */
 slice(...selectors){while(selectors.length<this.ndim)selectors.push({});if(selectors.length!==this.ndim)throw new RangeError('too many indices');let off=this.offset,shape=[],strides=[],advanced=false,advancedValues=[];for(let d=0;d<this.ndim;d++){const q=selectors[d];if(Number.isInteger(q)){let x=q<0?q+this.shape[d]:q;if(x<0||x>=this.shape[d])throw new RangeError('index out of bounds');off+=x*this.strides[d];}else if(isSlice(q)||q==null){const ix=sliceIndices(this.shape[d],q??{});if(q&&q.indices){advanced=true;advancedValues.push(ix);}else{if(ix.length)off+=ix[0]*this.strides[d];shape.push(ix.length);strides.push(this.strides[d]*(q?.step??1));}}else if(Array.isArray(q)||ArrayBuffer.isView(q)){advanced=true;let ix=Array.from(q);if(ix.length&&ix.every(v=>typeof v==='boolean'))ix=ix.flatMap((v,i)=>v?[i]:[]);ix=ix.map(v=>{v=Number(v);if(v<0)v+=this.shape[d];if(!Number.isInteger(v)||v<0||v>=this.shape[d])throw new RangeError('index out of bounds');return v;});advancedValues.push(ix);}else throw new TypeError('unsupported index selector');}
 if(advanced){if(selectors.filter(q=>Array.isArray(q)||ArrayBuffer.isView(q)).length!==1)throw new RangeError('only one advanced index axis is supported');const axis=selectors.findIndex(q=>Array.isArray(q)||ArrayBuffer.isView(q));const ix=advancedValues[0],outShape=this.shape.map((n,d)=>d===axis?ix.length:(Number.isInteger(selectors[d])?null:(isSlice(selectors[d])?sliceIndices(n,selectors[d]).length:n))).filter(x=>x!==null);const out=new Float64Array(product(outShape));for(let z=0;z<out.length;z++){const oc=coords(z,outShape),src=[];let p=0;for(let d=0;d<this.ndim;d++){const q=selectors[d];if(Number.isInteger(q))src.push(q);else if(d===axis)src.push(ix[oc[p++]]);else{const si=isSlice(q)?sliceIndices(this.shape[d],q):Array.from({length:this.shape[d]},(_,i)=>i);src.push(si[oc[p++]]);}}out[z]=this.get(...src);}return new NDArray(out,outShape,{dtype:this.dtype});}
 return new NDArray(this.data,shape,{dtype:this.dtype,offset:off,strides,isView:true});}
 /** Paired advanced indexing: each index vector selects coordinates at the same broadcast position. */
 advancedIndex(indexArrays){
  if(!Array.isArray(indexArrays)||!indexArrays.length||indexArrays.length>this.ndim)throw new TypeError('advancedIndex expects one or more coordinate arrays');
  const vectors=indexArrays.map((v,d)=>{const a=Array.from(v);return a.map(x=>{x=Number(x);if(!Number.isInteger(x))throw new TypeError('advanced indices must be integers');if(x<0)x+=this.shape[d];if(x<0||x>=this.shape[d])throw new RangeError('advanced index out of bounds');return x;});});
  const n=Math.max(...vectors.map(v=>v.length));if(vectors.some(v=>v.length!==n&&v.length!==1))throw new RangeError('advanced index arrays could not be broadcast');
  const out=new Float64Array(n);for(let i=0;i<n;i++){const c=this.shape.map((_,d)=>d< vectors.length?vectors[d][vectors[d].length===1?0:i]:0);out[i]=this.get(...c);}return new NDArray(out,[n],{dtype:this.dtype});
 }
 setAdvanced(indexArrays, values){const ix=this.advancedIndex(indexArrays);const vals=typeof values==='number'?Array(ix.size).fill(values):Array.from(values);if(vals.length!==ix.size&&vals.length!==1)throw new RangeError('values cannot be broadcast to indexed shape');const vectors=indexArrays.map(v=>Array.from(v));for(let i=0;i<ix.size;i++){const c=this.shape.map((_,d)=>d<vectors.length?Number(vectors[d][vectors[d].length===1?0:i]):0);this.set(...c,vals[vals.length===1?0:i]);}return this;}
 take(indices,axis=0){const a=Array.from(indices),ax=normAxis(axis,this.ndim);const outShape=[...this.shape];outShape[ax]=a.length;const out=NDArray.zeros(outShape,this.dtype);for(let i=0;i<out.size;i++){const c=coords(i,outShape),src=[...c];src[ax]=a[c[ax]];out.data[i]=this.get(...src);}return out;}
 astype(dtype){const C=dtypeCtor(dtype),o=new C(this.size);for(let i=0;i<this.size;i++)o[i]=this._valueAtFlat(i);return new NDArray(o,this.shape,{dtype});}
 map(fn){const o=new Float64Array(this.size);if(this._isContiguousC()){for(let i=0;i<this.size;i++)o[i]=fn(this.data[this.offset+i],i);}else{for(let i=0;i<this.size;i++)o[i]=fn(this._valueAtFlat(i),i);}return new NDArray(o,this.shape);}
 sum(axis){return reduce(this,axis,(a,b)=>a+b,0);} mean(axis){return reduce(this,axis,(a,b)=>a+b,0,true);} min(axis){return reduce(this,axis,Math.min,Infinity);} max(axis){return reduce(this,axis,Math.max,-Infinity);} std(axis,ddof=0){return Math.sqrt(var_(this,axis,ddof));}
 [Symbol.iterator](){return this.toArray()[Symbol.iterator]();}
 toNpy(){return encodeNPY(this);} static fromNpy(buffer){return decodeNPY(buffer);}
}
function reduce(a,axis,fn,initial,avg=false){const ax=normAxis(axis,a.ndim);if(ax===null){let v=initial;for(let i=0;i<a.size;i++)v=fn(v,a._valueAtFlat(i));return avg?v/a.size:v;}const s=a.shape.filter((_,i)=>i!==ax),out=new Float64Array(product(s));out.fill(initial);for(let i=0;i<a.size;i++){const c=coords(i,a.shape),j=(c.splice(ax,1),s.length?flatIndex(c,s):0);out[j]=fn(out[j],a._valueAtFlat(i));}if(avg)for(let i=0;i<out.length;i++)out[i]/=a.shape[ax];return s.length?new NDArray(out,s):out[0];}
/**
 * Public NumPy API: asarray.
 * @public
 */
export function asarray(x,dtype){return x instanceof NDArray?(dtype?x.astype(dtype):x):NDArray.array(x,{dtype});}
function binary(a,b,fn){a=asarray(a);b=asarray(b);const s=bshape(a.shape,b.shape),o=new Float64Array(product(s)),outStrides=stridesOf(s),padA=s.length-a.ndim,padB=s.length-b.ndim;for(let i=0;i<o.length;i++){let rem=i,ia=a.offset,ib=b.offset;for(let d=0;d<s.length;d++){const c=Math.floor(rem/outStrides[d])%s[d];if(d>=padA&&a.shape[d-padA]!==1)ia+=c*a.strides[d-padA];if(d>=padB&&b.shape[d-padB]!==1)ib+=c*b.strides[d-padB];}o[i]=fn(a.data[ia],b.data[ib]);}return new NDArray(o,s);}
const unary=fn=>x=>asarray(x).map(fn);
/**
 * Public NumPy exports: add, subtract, multiply, divide, power, maximum, minimum.
 * @public
 */
export const add=(a,b)=>binary(a,b,(x,y)=>x+y),subtract=(a,b)=>binary(a,b,(x,y)=>x-y),multiply=(a,b)=>binary(a,b,(x,y)=>x*y),divide=(a,b)=>binary(a,b,(x,y)=>x/y),power=(a,b)=>binary(a,b,Math.pow),maximum=(a,b)=>binary(a,b,Math.max),minimum=(a,b)=>binary(a,b,Math.min);
/**
 * Public NumPy exports: exp, log, sqrt, sin, cos, tan, abs, floor, ceil, round, negative, x.
 * @public
 */
export const exp=unary(Math.exp),log=unary(Math.log),sqrt=unary(Math.sqrt),sin=unary(Math.sin),cos=unary(Math.cos),tan=unary(Math.tan),abs=unary(Math.abs),floor=unary(Math.floor),ceil=unary(Math.ceil),round=unary(Math.round),negative=unary(x=>-x);
/**
 * Public NumPy exports: sum, mean, std, min, max.
 * @public
 */
export const sum=(x,a)=>asarray(x).sum(a),mean=(x,a)=>asarray(x).mean(a),std=(x,a,d)=>asarray(x).std(a,d),min=(x,a)=>asarray(x).min(a),max=(x,a)=>asarray(x).max(a);
/**
 * Public NumPy exports: array, zeros, ones, full, arange, linspace, eye.
 * @public
 */
export const array=(x,o)=>NDArray.array(x,o),zeros=(s,d)=>NDArray.zeros(s,d),ones=(s,d)=>NDArray.ones(s,d),full=(s,v,d)=>NDArray.full(s,v,d),arange=(...a)=>NDArray.arange(...a),linspace=(...a)=>NDArray.linspace(...a),eye=(...a)=>NDArray.eye(...a);
/**
 * Public NumPy exports: var_, ddof, a, m, axis, s, i, ax, sh, o, i, c, j, mv, i.
 * @public
 */
export const var_=(x,axis,ddof=0)=>{const a=asarray(x),m=a.mean(axis);if(axis==null){let s=0;for(let i=0;i<a.size;i++)s+=(a._valueAtFlat(i)-m)**2;return s/(a.size-ddof);}const ax=normAxis(axis,a.ndim),sh=a.shape.filter((_,i)=>i!==ax),o=new Float64Array(product(sh));for(let i=0;i<a.size;i++){const c=coords(i,a.shape),j=(c.splice(ax,1),sh.length?flatIndex(c,sh):0),mv=sh.length?m._valueAtFlat(j):m;o[j]+=(a._valueAtFlat(i)-mv)**2;}for(let i=0;i<o.length;i++)o[i]/=a.shape[ax]-ddof;return sh.length?new NDArray(o,sh):o[0];};
/**
 * Public NumPy exports: prod, x, a, p, i.
 * @public
 */
export const prod=x=>{const a=asarray(x);let p=1;for(let i=0;i<a.size;i++)p*=a._valueAtFlat(i);return p;};
/**
 * Public NumPy exports: cumsum, x, a, o, s, i.
 * @public
 */
export const cumsum=x=>{const a=asarray(x),o=new Float64Array(a.size);let s=0;for(let i=0;i<a.size;i++)o[i]=s+=a._valueAtFlat(i);return new NDArray(o,[a.size]);};
/**
 * Public NumPy exports: diff, n, a, k, o, i, a.
 * @public
 */
export const diff=(x,n=1)=>{let a=asarray(x);if(a.ndim!==1)throw new RangeError('diff currently supports 1-D');for(let k=0;k<n;k++){const o=new Float64Array(Math.max(0,a.size-1));for(let i=0;i<o.length;i++)o[i]=a.get(i+1)-a.get(i);a=new NDArray(o,[o.length]);}return a;};
/**
 * Public NumPy exports: clip, v.
 * @public
 */
export const clip=(x,l,h)=>asarray(x).map(v=>Math.min(h,Math.max(l,v)));
/**
 * Public NumPy exports: where, cc, a, b, s, o, at, pad, k, d, i, co.
 * @public
 */
export const where=(c,x,y)=>{const cc=asarray(c),a=asarray(x),b=asarray(y),s=bshape(bshape(cc.shape,a.shape),b.shape),o=new Float64Array(product(s));const at=(v,co)=>{const pad=s.length-v.ndim;let k=v.offset;for(let d=0;d<v.ndim;d++)if(v.shape[d]!==1)k+=co[d+pad]*v.strides[d];return v.data[k];};for(let i=0;i<o.length;i++){const co=coords(i,s);o[i]=at(at(cc,co)?a:b,co);}return new NDArray(o,s);};
/**
 * Public NumPy exports: zerosLike, x, onesLike, x, isfinite, isnan, all, x, a, i, any, x, a, i.
 * @public
 */
export const zerosLike=x=>zeros(asarray(x).shape,asarray(x).dtype),onesLike=x=>ones(asarray(x).shape,asarray(x).dtype),isfinite=unary(Number.isFinite),isnan=unary(Number.isNaN),all=x=>{const a=asarray(x);for(let i=0;i<a.size;i++)if(!a._valueAtFlat(i))return false;return true;},any=x=>{const a=asarray(x);for(let i=0;i<a.size;i++)if(a._valueAtFlat(i))return true;return false;};
/**
 * Public NumPy exports: argmax, x, a, k, i, k, argmin, x, a, k, i, k.
 * @public
 */
export const argmax=x=>{const a=asarray(x);let k=-1;for(let i=0;i<a.size;i++)if(k<0||a._valueAtFlat(i)>a._valueAtFlat(k))k=i;return k;},argmin=x=>{const a=asarray(x);let k=-1;for(let i=0;i<a.size;i++)if(k<0||a._valueAtFlat(i)<a._valueAtFlat(k))k=i;return k;};
/**
 * Public NumPy exports: quantile, a, p, i, f, percentile.
 * @public
 */
const interpolateQuantile=(values,q)=>{if(!Number.isFinite(q)||q<0||q>1)throw new RangeError('q must be in [0,1]');if(!values.length)return NaN;values.sort((u,v)=>u-v);const p=(values.length-1)*q,i=Math.floor(p),f=p-i;return values[i]*(1-f)+values[Math.min(i+1,values.length-1)]*f;};
export const quantile=(x,q)=>{const a=asarray(x),values=Array.from({length:a.size},(_,i)=>a._valueAtFlat(i));if(values.some(Number.isNaN))return NaN;return interpolateQuantile(values,q);},percentile=(x,q)=>quantile(x,q/100);
export const nanquantile=(x,q)=>{const a=asarray(x),values=Array.from({length:a.size},(_,i)=>a._valueAtFlat(i)).filter(v=>!Number.isNaN(v));return interpolateQuantile(values,q);},nanmedian=x=>nanquantile(x,0.5);
/**
 * Public NumPy API: concatenate.
 * @public
 */
export function concatenate(arrays,axis=0){const xs=arrays.map(x=>asarray(x));if(!xs.length)throw new TypeError('need arrays');const r=xs[0].ndim,ax=normAxis(axis,r),s=[...xs[0].shape];s[ax]=0;for(const a of xs){if(a.ndim!==r||a.shape.some((v,i)=>i!==ax&&v!==xs[0].shape[i]))throw new RangeError('shape mismatch');s[ax]+=a.shape[ax];}const o=new Float64Array(product(s));let off=0;const inner=product(s.slice(ax+1)),outer=product(s.slice(0,ax));for(const a of xs){for(let z=0;z<outer;z++)for(let j=0;j<a.shape[ax]*inner;j++){const c=[...Array(r).keys()].map(d=>0);let q=z;for(let d=ax-1;d>=0;d--){c[d]=q%s[d];q=Math.floor(q/s[d]);}c[ax]=Math.floor(j/inner);let t=j%inner;for(let d=r-1;d>ax;d--){c[d]=t%s[d];t=Math.floor(t/s[d]);}o[flatIndex(c.map((v,d)=>d===ax?v+off:v),s)]=a.get(...c);}off+=a.shape[ax];}return new NDArray(o,s);}
/**
 * Public NumPy exports: stack, axis, a, x, r, ax, x, s, o, i, c, j, co.
 * @public
 */
export const stack=(xs,axis=0)=>{const a=xs.map(x=>asarray(x)),r=a[0].ndim,ax=axis<0?axis+r+1:axis;if(a.some(x=>x.shape.some((v,i)=>v!==a[0].shape[i])))throw new RangeError('shape mismatch');const s=[...a[0].shape];s.splice(ax,0,a.length);const o=new Float64Array(product(s));for(let i=0;i<a.length;i++){const c=[...s.keys()];for(let j=0;j<a[i].size;j++){const co=coords(j,a[i].shape);co.splice(ax,0,i);o[flatIndex(co,s)]=a[i]._valueAtFlat(j);}}return new NDArray(o,s);};
/**
 * Public NumPy exports: vstack, xs, x, ndim, hstack, xs, ndim.
 * @public
 */
export const vstack=xs=>concatenate(xs.map(x=>asarray(x).ndim===1?asarray(x).reshape(1,-1):x),0),hstack=xs=>asarray(xs[0]).ndim===1?concatenate(xs,0):concatenate(xs,1);
/**
 * Public NumPy API: diag.
 * @public
 */
export function diag(x,k=0){const a=asarray(x);if(a.ndim===1){const n=a.size+Math.abs(k),o=zeros([n,n]);for(let i=0;i<a.size;i++)o.set(k<0?i-k:i,k>0?i+k:i,a._valueAtFlat(i));return o;}if(a.ndim===2){const n=Math.max(0,Math.min(a.shape[0]+Math.min(k,0),a.shape[1]-Math.max(k,0))),o=zeros([n]);for(let i=0;i<n;i++)o.set(i,a.get(i+Math.max(0,-k),i+Math.max(0,k)));return o;}throw new RangeError('diag expects 1-D or 2-D');}
/**
 * Public NumPy exports: trace, x, a, s, i.
 * @public
 */
export const trace=x=>{const a=asarray(x);if(a.ndim!==2)throw new RangeError('trace expects 2-D');let s=0;for(let i=0;i<Math.min(...a.shape);i++)s+=a.get(i,i);return s;};
/** NumPy matmul semantics for vectors, matrices and broadcasted N-D batches. */
export function matmul(aa,bb){let a=asarray(aa),b=asarray(bb);if(!a.ndim||!b.ndim)throw new RangeError('matmul operands must have at least one dimension');const av=a.ndim===1,bv=b.ndim===1;if(av)a=a.reshape(1,a.shape[0]);if(bv)b=b.reshape(b.shape[0],1);const [m,k]=a.shape.slice(-2),[kb,n]=b.shape.slice(-2);if(k!==kb)throw new RangeError('matmul core dimensions mismatch');if(!av&&!bv&&a.ndim===2&&b.ndim===2){const aCont=a._isContiguousC&&a._isContiguousC();const bCont=b._isContiguousC&&b._isContiguousC();const aBuf=(aCont&&a.data instanceof Float64Array)?a.data.subarray(a.offset,a.offset+m*k):Float64Array.from(a.copy().data);const bBuf=(bCont&&b.data instanceof Float64Array)?b.data.subarray(b.offset,b.offset+k*n):Float64Array.from(b.copy().data);const fast=acceleratedGemm({a:aBuf,b:bBuf,m,n,k,alpha:1,beta:0});if(fast&&fast.length===m*n)return new NDArray(fast,[m,n]);return new NDArray(blockedGemm({a:aBuf,b:bBuf,m,k,n}),[m,n]);}const ba=a.shape.slice(0,-2),bbat=b.shape.slice(0,-2),batch=bshape(ba,bbat),outShape=[...batch,...(av?[]:[m]),...(bv?[]:[n])],batchN=product(batch),o=new Float64Array(batchN*m*n);const offset=(arr,bc)=>{const pad=batch.length-(arr.length-2);let z=arr.offset;for(let d=0;d<arr.length-2;d++)if(arr.shape[d]!==1)z+=bc[d+pad]*arr.strides[d];return z;};for(let q=0;q<batchN;q++){const bc=coords(q,batch),oa=offset(a,bc),ob=offset(b,bc);for(let i=0;i<m;i++)for(let p=0;p<k;p++){const x=a.data[oa+i*a.strides[a.ndim-2]+p*a.strides[a.ndim-1]];for(let j=0;j<n;j++)o[q*m*n+i*n+j]+=x*b.data[ob+p*b.strides[b.ndim-2]+j*b.strides[b.ndim-1]];}}const out=new NDArray(o,[...batch,m,n]);return outShape.length?out.reshape(outShape):out.item();}
/**
 * Public NumPy exports: dot.
 * @public
 */
export const dot=matmul;
/** Einstein summation for explicit labels, two operands, no ellipsis. */
export function einsum(spec,...operands){const [lhs,rhs]=String(spec).replaceAll(' ','').split('->'),terms=lhs.split(',');if(terms.length!==operands.length||operands.length<1||operands.length>2)throw new RangeError('einsum supports one or two operands');const arrays=operands.map(x=>asarray(x)),labels=terms.map((t,i)=>{if(t.length!==arrays[i].ndim)throw new RangeError('subscript rank mismatch');return [...t];}),out=rhs===undefined?null:[...rhs],dimsByLabel=new Map();labels.forEach((ls,i)=>ls.forEach((l,d)=>{const n=arrays[i].shape[d];if(dimsByLabel.has(l)&&dimsByLabel.get(l)!==n)throw new RangeError('dimension mismatch');dimsByLabel.set(l,n);}));const counts=new Map();labels.flat().forEach(l=>counts.set(l,(counts.get(l)||0)+1));const output=out??[...dimsByLabel.keys()].filter(l=>counts.get(l)===1),all=[...new Set(labels.flat())],os=output.map(l=>dimsByLabel.get(l)),red=all.filter(l=>!output.includes(l)),rs=red.map(l=>dimsByLabel.get(l)),result=zeros(os.length?os:[]);const total=product(os),rtotal=product(rs);for(let oi=0;oi<total;oi++){const oc=coords(oi,os),map={};output.forEach((l,j)=>map[l]=oc[j]);let sum=0;for(let ri=0;ri<rtotal;ri++){const rc=coords(ri,rs);red.forEach((l,j)=>map[l]=rc[j]);let v=1;arrays.forEach((a,i)=>{const ix=labels[i].map(l=>map[l]);v*=a.get(...ix);});sum+=v;}if(os.length)result.data[oi]=sum;else result.data[0]=sum;}return os.length?result:result.item();}
/** Deterministic PCG-style small PRNG; pass seed for reproducibility. */
export class Random {constructor(seed=Date.now()){this.state=BigInt.asUintN(64,(BigInt(seed)||1n)+0x9e3779b97f4a7c15n);this._u32();} _u32(){const old=this.state;this.state=BigInt.asUintN(64,old*6364136223846793005n+1442695040888963407n);const x=Number(BigInt.asUintN(32,((old>>18n)^old)>>27n));const r=Number(old>>59n)&31;return ((x>>>r)|(x<<((-r)&31)))>>>0;} random(shape=[]){const s=dims(shape),n=product(s),o=new Float64Array(n);for(let i=0;i<n;i++)o[i]=this._u32()/4294967296;return new NDArray(o,s);} uniform(low=0,high=1,shape=[]){return this.random(shape).map(x=>low+(high-low)*x);} normal(mean=0,std=1,shape=[]){const s=dims(shape),o=new Float64Array(product(s));for(let i=0;i<o.length;i+=2){const u=Math.max(Number.EPSILON,this._u32()/4294967296),v=this._u32()/4294967296,r=Math.sqrt(-2*Math.log(u));o[i]=mean+std*r*Math.cos(2*Math.PI*v);if(i+1<o.length)o[i+1]=mean+std*r*Math.sin(2*Math.PI*v);}return new NDArray(o,s);} integers(low,high,shape=[]){return this.random(shape).map(x=>Math.floor(low+x*(high-low))).astype('int32');} choice(a,size=[]){const vals=a instanceof NDArray?Array.from(a.data):Array.from(a),ix=this.integers(0,vals.length,size);return ix.map(i=>vals[i]);} permutation(n){const a=Array.from({length:n},(_,i)=>i);for(let i=n-1;i>0;i--){const j=this._u32()%(i+1);[a[i],a[j]]=[a[j],a[i]];}return a;} }
/**
 * Public NumPy exports: random, default_rng, seed.
 * @public
 */
export const random=new Random(),default_rng=seed=>new Random(seed);
/** NumPy .npy v1 little-endian serializer/parser (supported primitive dtypes). */
export function encodeNPY(a){a=asarray(a).copy();const descr={float64:'<f8',float32:'<f4',int32:'<i4',uint32:'<u4',int16:'<i2',uint16:'<u2',int8:'|i1',uint8:'|u1',bool:'|b1'}[a.dtype];const header=`{'descr': '${descr}', 'fortran_order': False, 'shape': (${a.shape.join(', ')}${a.ndim===1?',':''}), }`;const pad=(16-((10+header.length+1)%16))%16,h=header+' '.repeat(pad)+'\n',bytes=new TextEncoder().encode(h),out=new Uint8Array(10+bytes.length+a.data.byteLength);out.set([0x93,0x4e,0x55,0x4d,0x50,0x59,1,0],0);new DataView(out.buffer).setUint16(8,bytes.length,true);out.set(bytes,10);out.set(new Uint8Array(a.data.buffer,a.data.byteOffset,a.data.byteLength),10+bytes.length);return out;}
/**
 * Decode NumPy .npy bytes into an NDArray.
 * @public
 */
export function decodeNPY(input){const b=input instanceof Uint8Array?input:new Uint8Array(input);if(String.fromCharCode(...b.slice(1,6))!=='NUMPY')throw new TypeError('invalid NPY');const v=b[6],dv=new DataView(b.buffer,b.byteOffset,b.byteLength),hlen=v===1?dv.getUint16(8,true):dv.getUint32(8,true),start=v===1?10:12,head=new TextDecoder().decode(b.slice(start,start+hlen)),descr=head.match(/'descr':\s*'([^']+)'/)?.[1],shapeText=head.match(/'shape':\s*\(([^)]*)\)/)?.[1],fortran=/['\"]fortran_order['\"]\s*:\s*True/.test(head);if(!descr||shapeText===undefined)throw new TypeError('unsupported NPY header');const shape=shapeText.split(',').map(x=>x.trim()).filter(Boolean).map(Number),map={'<f8':'float64','|f8':'float64','=f8':'float64','>f8':'float64','<f4':'float32','>f4':'float32','<i4':'int32','>i4':'int32','<u4':'uint32','>u4':'uint32','<i2':'int16','>i2':'int16','<u2':'uint16','>u2':'uint16','|i1':'int8','|u1':'uint8','|b1':'bool'};const dtype=map[descr];if(!dtype)throw new TypeError(`unsupported NPY dtype ${descr}`);const C=dtypeCtor(dtype),n=product(shape),src=b.slice(start+hlen,start+hlen+n*C.BYTES_PER_ELEMENT),big=descr.startsWith('>');let values;if(big&&C.BYTES_PER_ELEMENT>1){const view=new DataView(src.buffer,src.byteOffset,src.byteLength);values=new C(n);const getters={float64:'getFloat64',float32:'getFloat32',int32:'getInt32',uint32:'getUint32',int16:'getInt16',uint16:'getUint16'};for(let i=0;i<n;i++)values[i]=view[getters[dtype]](i*C.BYTES_PER_ELEMENT,false);}else values=new C(src.slice().buffer);if(fortran&&shape.length>1){const out=new C(n),st=stridesOf(shape);for(let i=0;i<n;i++){const c=coords(i,shape);let f=0,m=1;for(let d=0;d<shape.length;d++){f+=c[d]*m;m*=shape[d];}out[i]=values[f];}values=out;}return new NDArray(values,shape,{dtype});}

/** Additional NumPy-style helpers: sort, argsort, unique, squeeze, expandDims, flatten, ravel, repeat, tile, flip, roll, nonzero, countNonzero, cumprod, median, allclose, isclose, arrayEqual, outer, inner, cross. */
export function sort(x, { axis = -1 } = {}) {
  const a = asarray(x);
  if (a.ndim === 1) {
    const vals = Array.from(a.toArray()).sort((u, v) => u - v);
    return asarray(vals, a.dtype);
  }
  const ax = normAxis(axis, a.ndim);
  const out = a.copy();
  const s = a.shape;
  const n = s[ax];
  const outer = product(s.slice(0, ax));
  const inner = product(s.slice(ax + 1));
  for (let o = 0; o < outer; o++) {
    for (let inn = 0; inn < inner; inn++) {
      const sliceVals = new Array(n);
      for (let k = 0; k < n; k++) {
        const idx = (o * n + k) * inner + inn;
        sliceVals[k] = out.data[idx];
      }
      sliceVals.sort((u, v) => u - v);
      for (let k = 0; k < n; k++) {
        const idx = (o * n + k) * inner + inn;
        out.data[idx] = sliceVals[k];
      }
    }
  }
  return out;
}

/**
 * Public NumPy API: argsort.
 * @public
 */
export function argsort(x) {
  const a = asarray(x);
  const vals = Array.from({ length: a.size }, (_, i) => [a._valueAtFlat(i), i]);
  vals.sort((u, v) => u[0] - v[0] || u[1] - v[1]);
  return new NDArray(Int32Array.from(vals, (p) => p[1]), [a.size], { dtype: "int32" });
}

/**
 * Public NumPy API: unique.
 * Bare call returns sorted unique values (backward compatible).
 * With any of return_counts / return_index / return_inverse, returns
 * `{ values, counts?, indices?, inverse? }` (intentional break when options used).
 * @public
 */
export function unique(x, { return_counts = false, return_index = false, return_inverse = false } = {}) {
  const a = asarray(x);
  const n = a.size;
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((i, j) => {
    const u = a._valueAtFlat(i), v = a._valueAtFlat(j);
    return u < v ? -1 : u > v ? 1 : i - j;
  });
  const values = [];
  const counts = return_counts ? [] : null;
  const indices = return_index ? [] : null;
  const inverse = return_inverse ? new Int32Array(n) : null;
  let k = -1;
  for (let t = 0; t < n; t++) {
    const i = order[t];
    const v = a._valueAtFlat(i);
    if (k < 0 || values[k] !== v) {
      values.push(v);
      k++;
      if (counts) counts.push(1);
      if (indices) indices.push(i);
    } else if (counts) {
      counts[k]++;
    }
    if (inverse) inverse[i] = k;
  }
  const uniq = asarray(values, a.dtype);
  if (!return_counts && !return_index && !return_inverse) return uniq;
  const out = { values: uniq };
  if (return_counts) out.counts = asarray(counts, 'int32');
  if (return_index) out.indices = asarray(indices, 'int32');
  if (return_inverse) out.inverse = asarray(Array.from(inverse), 'int32');
  return out;
}

/** 1-D discrete linear convolution (NumPy-compatible modes: full|same|valid). */
export function convolve(a, v, mode = 'full') {
  const x = asarray(a).toArray().flat(Infinity).map(Number);
  const h = asarray(v).toArray().flat(Infinity).map(Number);
  const n = x.length, m = h.length;
  const full = new Float64Array(n + m - 1);
  for (let i = 0; i < n; i++) {
    const xi = x[i];
    for (let j = 0; j < m; j++) full[i + j] += xi * h[j];
  }
  if (mode === 'full') return asarray(Array.from(full));
  if (mode === 'same') {
    const start = Math.floor((m - 1) / 2);
    return asarray(Array.from(full.subarray(start, start + n)));
  }
  if (mode === 'valid') {
    const start = m - 1;
    const len = Math.max(n - m + 1, 0);
    return asarray(Array.from(full.subarray(start, start + len)));
  }
  throw new RangeError(`convolve mode must be full|same|valid, got ${mode}`);
}

/** Moving average (box filter) over a 1-D sequence. */
export function moving_average(x, window = 3, { center = true } = {}) {
  if (!Number.isInteger(window) || window < 1) throw new RangeError('window must be a positive integer');
  const a = asarray(x);
  const flat = a.toArray().flat(Infinity).map(Number);
  const n = flat.length;
  const out = new Float64Array(n);
  const half = Math.floor(window / 2);
  for (let i = 0; i < n; i++) {
    let lo, hi;
    if (center) {
      lo = Math.max(0, i - half);
      hi = Math.min(n, i + (window % 2 === 0 ? half : half + 1));
    } else {
      lo = Math.max(0, i - window + 1);
      hi = i + 1;
    }
    let s = 0;
    for (let j = lo; j < hi; j++) s += flat[j];
    out[i] = s / Math.max(1, hi - lo);
  }
  return asarray(Array.from(out), a.dtype);
}

/**
 * Public NumPy API: squeeze.
 * @public
 */
export function squeeze(x) {
  const a = asarray(x);
  const newShape = a.shape.filter((d) => d !== 1);
  return a.reshape(newShape.length ? newShape : [1]);
}


/**
 * Public NumPy API: expandDims.
 * @public
 */
export function expandDims(x, axis = 0) {
  const a = asarray(x);
  const ax = axis < 0 ? axis + a.ndim + 1 : axis;
  if (!Number.isInteger(ax) || ax < 0 || ax > a.ndim) throw new RangeError("axis out of bounds");
  const s = [...a.shape];
  s.splice(ax, 0, 1);
  return a.reshape(s);
}

/**
 * Public NumPy API: flatten.
 * @public
 */
export function flatten(x) {
  return asarray(x).copy().reshape(-1);
}

/**
 * Public NumPy API: ravel.
 * @public
 */
export function ravel(x) {
  return asarray(x).reshape(-1);
}

/**
 * Public NumPy API: repeat.
 * @public
 */
export function repeat(x, repeats) {
  const a = asarray(x).copy();
  const out = [];
  for (let i = 0; i < a.size; i++) {
    const v = a._valueAtFlat(i);
    for (let r = 0; r < repeats; r++) out.push(v);
  }
  return asarray(out, a.dtype);
}

/**
 * Public NumPy API: tile.
 * @public
 */
export function tile(x, reps) {
  const a = asarray(x);
  const r = Math.max(0, Math.floor(reps));
  const flat = flatten(a).toArray();
  const out = [];
  for (let i = 0; i < r; i++) out.push(...flat);
  return asarray(out, a.dtype);
}

/**
 * Public NumPy API: flip.
 * @public
 */
export function flip(x) {
  const a = asarray(x).copy();
  const flat = Array.from({ length: a.size }, (_, i) => a._valueAtFlat(a.size - 1 - i));
  return asarray(flat, a.dtype).reshape(a.shape);
}

/**
 * Public NumPy API: roll.
 * @public
 */
export function roll(x, shift) {
  const a = asarray(x);
  const n = a.size;
  if (!n) return a.copy();
  const k = ((shift % n) + n) % n;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[(i + k) % n] = a._valueAtFlat(i);
  return asarray(out, a.dtype).reshape(a.shape);
}

/**
 * Public NumPy API: nonzero.
 * @public
 */
export function nonzero(x) {
  const a = asarray(x);
  const idx = [];
  for (let i = 0; i < a.size; i++) if (a._valueAtFlat(i)) idx.push(i);
  return new NDArray(Int32Array.from(idx), [idx.length], { dtype: "int32" });
}

/**
 * Public NumPy API: countNonzero.
 * @public
 */
export function countNonzero(x) {
  const a = asarray(x);
  let c = 0;
  for (let i = 0; i < a.size; i++) if (a._valueAtFlat(i)) c++;
  return c;
}

/**
 * Public NumPy API: cumprod.
 * @public
 */
export function cumprod(x) {
  const a = asarray(x);
  const out = new Float64Array(a.size);
  let p = 1;
  for (let i = 0; i < a.size; i++) out[i] = (p *= a._valueAtFlat(i));
  return new NDArray(out, [a.size]);
}

/**
 * Public NumPy API: median.
 * @public
 */
export function median(x) {
  return quantile(x, 0.5);
}

/**
 * Compare numbers using relative and absolute tolerances.
 * @public
 */
export function isclose(a, b, { rtol = 1e-5, atol = 1e-8 } = {}) {
  return binary(a, b, (u, v) => (Math.abs(u - v) <= atol + rtol * Math.abs(v) ? 1 : 0)).astype("bool");
}

/**
 * Public NumPy API: allclose.
 * @public
 */
export function allclose(a, b, opts = {}) {
  return all(isclose(a, b, opts));
}

/**
 * Public NumPy API: arrayEqual.
 * @public
 */
export function arrayEqual(a, b) {
  const xa = asarray(a);
  const xb = asarray(b);
  if (xa.ndim !== xb.ndim || xa.shape.some((d, i) => d !== xb.shape[i])) return false;
  for (let i = 0; i < xa.size; i++) {
    if (xa._valueAtFlat(i) !== xb._valueAtFlat(i)) return false;
  }
  return true;
}

/**
 * Public NumPy API: outer.
 * @public
 */
/** NaN-aware reductions over the flattened array. */
export function nansum(x){const a=asarray(x);let s=0;for(let i=0;i<a.size;i++){const v=a._valueAtFlat(i);if(!Number.isNaN(v))s+=v;}return s;}
export function nanmean(x){const a=asarray(x);let s=0,n=0;for(let i=0;i<a.size;i++){const v=a._valueAtFlat(i);if(!Number.isNaN(v)){s+=v;n++;}}return n?s/n:NaN;}
export function nanmin(x){const a=asarray(x);let v=Infinity,n=0;for(let i=0;i<a.size;i++){const x=a._valueAtFlat(i);if(!Number.isNaN(x)){v=Math.min(v,x);n++;}}return n?v:NaN;}
export function nanmax(x){const a=asarray(x);let v=-Infinity,n=0;for(let i=0;i<a.size;i++){const x=a._valueAtFlat(i);if(!Number.isNaN(x)){v=Math.max(v,x);n++;}}return n?v:NaN;}
export function nanstd(x,ddof=0){const a=asarray(x);const m=nanmean(a);let s=0,n=0;for(let i=0;i<a.size;i++){const v=a._valueAtFlat(i);if(!Number.isNaN(v)){s+=(v-m)**2;n++;}}return n>ddof?Math.sqrt(s/(n-ddof)):NaN;}

export function outer(a, b) {
  const xa = flatten(a);
  const xb = flatten(b);
  const out = new Float64Array(xa.size * xb.size);
  for (let i = 0; i < xa.size; i++) {
    for (let j = 0; j < xb.size; j++) out[i * xb.size + j] = xa._valueAtFlat(i) * xb._valueAtFlat(j);
  }
  return new NDArray(out, [xa.size, xb.size]);
}

/**
 * Public NumPy API: inner.
 * @public
 */
export function inner(a, b) {
  const xa = flatten(a);
  const xb = flatten(b);
  if (xa.size !== xb.size) throw new RangeError("inner requires equal-length vectors");
  let s = 0;
  for (let i = 0; i < xa.size; i++) s += xa._valueAtFlat(i) * xb._valueAtFlat(i);
  return s;
}

/**
 * Public NumPy API: cross.
 * @public
 */
export function cross(a, b) {
  const xa = flatten(a).toArray();
  const xb = flatten(b).toArray();
  if (xa.length !== 3 || xb.length !== 3) throw new RangeError("cross currently supports 3-D vectors");
  return asarray([
    xa[1] * xb[2] - xa[2] * xb[1],
    xa[2] * xb[0] - xa[0] * xb[2],
    xa[0] * xb[1] - xa[1] * xb[0],
  ]);
}

/**
 * Public NumPy exports: numpy.
 * @public
 */
export function meshgrid(x, y, { indexing = 'xy' } = {}) {
  x = Array.from(asarray(x));
  y = Array.from(asarray(y));
  if (!['xy', 'ij'].includes(indexing)) throw new TypeError('indexing must be xy or ij');
  const rows = indexing === 'xy' ? y.length : x.length;
  const cols = indexing === 'xy' ? x.length : y.length;
  const gx = Array.from({ length: rows }, () => new Array(cols));
  const gy = Array.from({ length: rows }, () => new Array(cols));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      if (indexing === 'ij') {
        gx[i][j] = x[i];
        gy[i][j] = y[j];
      } else {
        gx[i][j] = x[j];
        gy[i][j] = y[i];
      }
    }
  }
  return [asarray(gx), asarray(gy)];
}

/** Histogram with typed counts buffer (faster for large inputs). */
export function histogram(x, { bins = 10, range = null, density = false } = {}) {
  const src = asarray(x);
  const a = [];
  for (let i = 0; i < src.size; i++) {
    const v = Number(src._valueAtFlat(i));
    if (Number.isFinite(v)) a.push(v);
  }
  if (!Number.isInteger(bins) || bins < 1) throw new RangeError('bins must be a positive integer');
  let lo = range?.[0], hi = range?.[1];
  if (lo == null || hi == null) {
    if (!a.length) { lo = 0; hi = 1; }
    else {
      lo = a[0]; hi = a[0];
      for (let i = 1; i < a.length; i++) {
        if (a[i] < lo) lo = a[i];
        if (a[i] > hi) hi = a[i];
      }
    }
  }
  if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
  const width = hi - lo;
  const edges = new Float64Array(bins + 1);
  for (let i = 0; i <= bins; i++) edges[i] = lo + (width * i) / bins;
  const counts = new Float64Array(bins);
  const inv = bins / width;
  for (let i = 0; i < a.length; i++) {
    const v = a[i];
    if (v < lo || v > hi) continue;
    let k = Math.floor((v - lo) * inv);
    if (k >= bins) k = bins - 1;
    if (k < 0) k = 0;
    counts[k]++;
  }
  if (density) {
    const n = a.length || 1;
    for (let i = 0; i < bins; i++) counts[i] /= n * (edges[i + 1] - edges[i]);
  }
  return [asarray(Array.from(counts)), asarray(Array.from(edges))];
}

/** Integer bincount with typed accumulator. */
export function bincount(x, { weights = null, minlength = 0 } = {}) {
  const src = asarray(x);
  const nIn = src.size;
  let maxId = -1;
  const ids = new Int32Array(nIn);
  for (let i = 0; i < nIn; i++) {
    const v = src._valueAtFlat(i);
    if (!Number.isInteger(v) || v < 0) throw new RangeError('bincount inputs must be non-negative integers');
    ids[i] = v;
    if (v > maxId) maxId = v;
  }
  const n = Math.max(minlength, maxId + 1);
  const out = new Float64Array(n);
  if (weights) {
    const w = asarray(weights);
    for (let i = 0; i < nIn; i++) out[ids[i]] += Number(w._valueAtFlat(i));
  } else {
    for (let i = 0; i < nIn; i++) out[ids[i]]++;
  }
  return asarray(Array.from(out));
}

export function gradient(x, spacing = 1) {
  const a = asarray(x);
  if (a.ndim !== 1) throw new RangeError('gradient currently supports 1-D arrays');
  if (a.size < 2) return asarray(Array(a.size).fill(NaN));
  const h = typeof spacing === 'number' ? null : Array.from(spacing);
  const out = new Float64Array(a.size);
  for (let i = 0; i < a.size; i++) {
    if (i === 0) out[i] = (a.get(1) - a.get(0)) / (h ? h[1] - h[0] : spacing);
    else if (i === a.size - 1) out[i] = (a.get(i) - a.get(i - 1)) / (h ? h[i] - h[i - 1] : spacing);
    else out[i] = (a.get(i + 1) - a.get(i - 1)) / (h ? h[i + 1] - h[i - 1] : 2 * spacing);
  }
  return asarray(out);
}

/** log-spaced values (NumPy logspace). */
export function logspace(start, stop, num = 50, { endpoint = true, base = 10 } = {}) {
  const n = Math.max(0, num | 0);
  if (!n) return asarray([]);
  const out = new Float64Array(n);
  const step = endpoint && n > 1 ? (stop - start) / (n - 1) : (stop - start) / n;
  for (let i = 0; i < n; i++) out[i] = base ** (start + step * i);
  return asarray(Array.from(out));
}

/** Geometric sequence from start to stop. */
export function geomspace(start, stop, num = 50, { endpoint = true } = {}) {
  start = Number(start); stop = Number(stop);
  if (start === 0 || stop === 0) throw new RangeError('geomspace endpoints must be nonzero');
  const sign = Math.sign(start);
  if (Math.sign(stop) !== sign) throw new RangeError('geomspace endpoints must share sign');
  const logStart = Math.log(Math.abs(start));
  const logStop = Math.log(Math.abs(stop));
  const ls = logspace(logStart, logStop, num, { endpoint, base: Math.E });
  const vals = ls.toArray().map((v) => sign * v);
  return asarray(vals);
}

/** Ensure at least 1-D / 2-D shape. */
export function atleast_1d(...arrays) {
  const out = arrays.map((x) => {
    const a = asarray(x);
    return a.ndim === 0 ? a.reshape([1]) : a;
  });
  return out.length === 1 ? out[0] : out;
}
export function atleast_2d(...arrays) {
  const out = arrays.map((x) => {
    const a = asarray(x);
    if (a.ndim === 0) return a.reshape([1, 1]);
    if (a.ndim === 1) return a.reshape([1, a.size]);
    return a;
  });
  return out.length === 1 ? out[0] : out;
}

/** Broadcast a 1-D array to a target shape (simple cases). */
export function broadcast_to(x, shape) {
  const a = asarray(x);
  const target = Array.from(shape, Number);
  if (target.some((d) => !Number.isInteger(d) || d < 0)) throw new RangeError('invalid shape');
  // scalar / 1-element
  if (a.size === 1) {
    const val = a._valueAtFlat(0);
    const total = target.reduce((p, d) => p * d, 1);
    return asarray(Array.from({ length: total }, () => val)).reshape(target);
  }
  // 1-D length matches last dim
  if (a.ndim === 1 && a.size === target[target.length - 1]) {
    const rows = target.slice(0, -1).reduce((p, d) => p * d, 1) || 1;
    const row = a.toArray().flat(Infinity);
    const data = [];
    for (let r = 0; r < rows; r++) data.push(...row);
    return asarray(data).reshape(target);
  }
  throw new RangeError('broadcast_to: unsupported shape combination');
}

/** Trapezoidal integration (NumPy trapz / trapezoid alias). */
export function trapz(y, x = null, dx = 1) {
  const yy = Array.from(asarray(y).toArray().flat(Infinity), Number);
  if (yy.length < 2) return 0;
  if (x != null) {
    const xx = Array.from(asarray(x).toArray().flat(Infinity), Number);
    if (xx.length !== yy.length) throw new RangeError('x and y length mismatch');
    let s = 0;
    for (let i = 1; i < yy.length; i++) s += (yy[i] + yy[i - 1]) * (xx[i] - xx[i - 1]) * 0.5;
    return s;
  }
  let s = 0;
  for (let i = 1; i < yy.length; i++) s += (yy[i] + yy[i - 1]) * 0.5;
  return s * dx;
}
export const trapezoid = trapz;

/** nanpercentile — percentile ignoring NaNs. */
export function nanpercentile(x, q) {
  const a = Array.from(asarray(x).toArray().flat(Infinity), Number).filter(Number.isFinite).sort((u, v) => u - v);
  if (!a.length) return NaN;
  const qs = Array.isArray(q) ? q : [q];
  const out = qs.map((qi) => {
    const p = qi / 100;
    if (p <= 0) return a[0];
    if (p >= 1) return a[a.length - 1];
    const pos = (a.length - 1) * p;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    if (lo === hi) return a[lo];
    return a[lo] * (hi - pos) + a[hi] * (pos - lo);
  });
  return Array.isArray(q) ? asarray(out) : out[0];
}


/**
 * Binary search insertion indices into a sorted 1-D array (NumPy searchsorted).
 * side: 'left' | 'right'
 */
export function searchsorted(a, v, side = 'left') {
  const arr = Array.from(asarray(a).toArray().flat(Infinity), Number);
  const vals = Array.isArray(v) || ArrayBuffer.isView(v) || (v && typeof v === 'object' && v.toArray)
    ? Array.from(asarray(v).toArray().flat(Infinity), Number)
    : [Number(v)];
  const out = new Int32Array(vals.length);
  const right = side === 'right';
  for (let t = 0; t < vals.length; t++) {
    const x = vals[t];
    let lo = 0, hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (right ? arr[mid] <= x : arr[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    out[t] = lo;
  }
  return Array.isArray(v) || ArrayBuffer.isView(v) || (v && v.toArray) ? asarray(Array.from(out), 'int32') : out[0];
}

/** Bin data into indices given bin edges (NumPy digitize). */
export function digitize(x, bins, right = false) {
  const edges = Array.from(asarray(bins).toArray().flat(Infinity), Number);
  // assume edges sorted ascending
  const src = asarray(x);
  const out = new Int32Array(src.size);
  for (let i = 0; i < src.size; i++) {
    const val = Number(src._valueAtFlat(i));
    let lo = 0, hi = edges.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (right ? edges[mid] < val : edges[mid] <= val) lo = mid + 1;
      else hi = mid;
    }
    out[i] = lo;
  }
  return asarray(Array.from(out), 'int32');
}


/** Indices where condition is nonzero (flattened). */
export function argwhere(x) {
  const a = asarray(x);
  const out = [];
  // return list of coordinate tuples for True/nonzero entries
  const shape = a.shape;
  const ndim = a.ndim;
  for (let flat = 0; flat < a.size; flat++) {
    const v = a._valueAtFlat(flat);
    if (v) {
      const coords = [];
      let rem = flat;
      for (let d = ndim - 1; d >= 0; d--) {
        const s = shape[d];
        coords.unshift(rem % s);
        rem = Math.floor(rem / s);
      }
      out.push(coords);
    }
  }
  return out.length ? asarray(out) : asarray([]).reshape([0, Math.max(ndim, 1)]);
}

/** full_like — new array with same shape filled with fill_value. */
export function full_like(x, fill_value, dtype = null) {
  const a = asarray(x);
  const total = a.size;
  const data = Array.from({ length: total }, () => fill_value);
  const out = asarray(data, dtype || a.dtype);
  return out.reshape(a.shape);
}

export function zeros_like(x) { return full_like(x, 0); }
export function ones_like(x) { return full_like(x, 1); }

/**
 * Least-squares polynomial fit of degree `deg`.
 * Returns coefficients highest-power first (NumPy style).
 */
export function polyfit(x, y, deg) {
  const xs = Array.from(asarray(x).toArray().flat(Infinity), Number);
  const ys = Array.from(asarray(y).toArray().flat(Infinity), Number);
  if (xs.length !== ys.length) throw new RangeError('x and y length mismatch');
  const n = xs.length;
  const d = deg | 0;
  if (d < 0 || d >= n) throw new RangeError('invalid polynomial degree');
  // Vandermonde (n x (d+1)), columns x^d ... x^0
  const cols = d + 1;
  const V = Array.from({ length: n }, (_, i) => {
    const row = new Float64Array(cols);
    let p = 1;
    for (let j = cols - 1; j >= 0; j--) { row[j] = p; p *= xs[i]; }
    return row;
  });
  // Normal equations V^T V c = V^T y
  const ATA = Array.from({ length: cols }, () => new Float64Array(cols));
  const ATy = new Float64Array(cols);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < cols; j++) {
      ATy[j] += V[i][j] * ys[i];
      for (let k = 0; k < cols; k++) ATA[j][k] += V[i][j] * V[i][k];
    }
  }
  // Gaussian elimination
  const aug = ATA.map((row, j) => [...row, ATy[j]]);
  for (let col = 0; col < cols; col++) {
    let piv = col;
    for (let r = col + 1; r < cols; r++) if (Math.abs(aug[r][col]) > Math.abs(aug[piv][col])) piv = r;
    [aug[col], aug[piv]] = [aug[piv], aug[col]];
    const div = aug[col][col] || 1e-15;
    for (let c = col; c <= cols; c++) aug[col][c] /= div;
    for (let r = 0; r < cols; r++) {
      if (r === col) continue;
      const f = aug[r][col];
      for (let c = col; c <= cols; c++) aug[r][c] -= f * aug[col][c];
    }
  }
  return asarray(aug.map((row) => row[cols]));
}

/** Evaluate polynomial (highest-power first coeffs) at x. */
export function polyval(p, x) {
  const c = Array.from(asarray(p).toArray().flat(Infinity), Number);
  const evaluate = (t) => {
    let y = 0;
    for (let i = 0; i < c.length; i++) y = y * t + c[i];
    return y;
  };
  if (typeof x === 'number') return evaluate(x);
  const xs = Array.from(asarray(x).toArray().flat(Infinity), Number);
  return asarray(xs.map(evaluate));
}

/** Sample covariance matrix (columns are variables). rowvar=true means rows are variables. */
export function cov(m, { rowvar = true, ddof = 1 } = {}) {
  let A = asarray(m);
  if (A.ndim === 1) A = A.reshape([1, A.size]);
  if (A.ndim !== 2) throw new RangeError('cov expects 1-D or 2-D');
  // ensure variables in rows
  let data;
  if (rowvar) {
    data = Array.from({ length: A.shape[0] }, (_, i) =>
      Array.from({ length: A.shape[1] }, (_, j) => Number(A.get(i, j)))
    );
  } else {
    data = Array.from({ length: A.shape[1] }, (_, j) =>
      Array.from({ length: A.shape[0] }, (_, i) => Number(A.get(i, j)))
    );
  }
  const p = data.length, n = data[0].length;
  const means = data.map((row) => row.reduce((s, v) => s + v, 0) / n);
  const C = Array.from({ length: p }, () => Array(p).fill(0));
  const denom = Math.max(1, n - ddof);
  for (let i = 0; i < p; i++) {
    for (let j = i; j < p; j++) {
      let s = 0;
      for (let t = 0; t < n; t++) s += (data[i][t] - means[i]) * (data[j][t] - means[j]);
      C[i][j] = C[j][i] = s / denom;
    }
  }
  return asarray(C);
}


/** Replace NaN/Inf with numbers (NumPy nan_to_num). */
export function nan_to_num(x, { nan = 0, posinf = null, neginf = null } = {}) {
  const a = asarray(x);
  const out = new Float64Array(a.size);
  const pos = posinf == null ? Number.MAX_VALUE : posinf;
  const neg = neginf == null ? -Number.MAX_VALUE : neginf;
  for (let i = 0; i < a.size; i++) {
    const v = Number(a._valueAtFlat(i));
    if (Number.isNaN(v)) out[i] = nan;
    else if (v === Infinity) out[i] = pos;
    else if (v === -Infinity) out[i] = neg;
    else out[i] = v;
  }
  return asarray(Array.from(out), a.dtype).reshape(a.shape);
}

/** Element-wise membership test. */
export function isin(a, test_elements, { invert = false } = {}) {
  const src = asarray(a);
  const set = new Set(Array.from(asarray(test_elements).toArray().flat(Infinity)));
  const out = new Uint8Array(src.size);
  for (let i = 0; i < src.size; i++) {
    const hit = set.has(src._valueAtFlat(i));
    out[i] = invert ? (hit ? 0 : 1) : (hit ? 1 : 0);
  }
  return asarray(Array.from(out), 'bool').reshape(src.shape);
}

export function in1d(ar1, ar2, { invert = false } = {}) {
  return isin(ar1, ar2, { invert });
}

export function union1d(ar1, ar2) {
  const s = new Set([
    ...Array.from(asarray(ar1).toArray().flat(Infinity)),
    ...Array.from(asarray(ar2).toArray().flat(Infinity))
  ]);
  return asarray([...s].sort((a, b) => (a > b) - (a < b)));
}

export function intersect1d(ar1, ar2) {
  const b = new Set(Array.from(asarray(ar2).toArray().flat(Infinity)));
  const out = [];
  const seen = new Set();
  for (const v of Array.from(asarray(ar1).toArray().flat(Infinity))) {
    if (b.has(v) && !seen.has(v)) { seen.add(v); out.push(v); }
  }
  return asarray(out.sort((a, b) => (a > b) - (a < b)));
}

export function setdiff1d(ar1, ar2) {
  const b = new Set(Array.from(asarray(ar2).toArray().flat(Infinity)));
  const out = [];
  const seen = new Set();
  for (const v of Array.from(asarray(ar1).toArray().flat(Infinity))) {
    if (!b.has(v) && !seen.has(v)) { seen.add(v); out.push(v); }
  }
  return asarray(out.sort((a, b) => (a > b) - (a < b)));
}

export function setxor1d(ar1, ar2) {
  const a = new Set(Array.from(asarray(ar1).toArray().flat(Infinity)));
  const b = new Set(Array.from(asarray(ar2).toArray().flat(Infinity)));
  const out = [];
  for (const v of a) if (!b.has(v)) out.push(v);
  for (const v of b) if (!a.has(v)) out.push(v);
  return asarray(out.sort((x, y) => (x > y) - (x < y)));
}


export function nanargmax(x) {
  const a = asarray(x);
  let best = -1, bestV = -Infinity;
  for (let i = 0; i < a.size; i++) {
    const v = Number(a._valueAtFlat(i));
    if (Number.isFinite(v) && v > bestV) { bestV = v; best = i; }
  }
  return best;
}
export function nanargmin(x) {
  const a = asarray(x);
  let best = -1, bestV = Infinity;
  for (let i = 0; i < a.size; i++) {
    const v = Number(a._valueAtFlat(i));
    if (Number.isFinite(v) && v < bestV) { bestV = v; best = i; }
  }
  return best;
}
/** Minimal vectorize: wraps a scalar function for elementwise array mapping. */
export function vectorize(pyfunc) {
  return function vectorized(...args) {
    if (args.length === 1) {
      const a = asarray(args[0]);
      const out = new Float64Array(a.size);
      for (let i = 0; i < a.size; i++) out[i] = pyfunc(a._valueAtFlat(i));
      return asarray(Array.from(out)).reshape(a.shape);
    }
    // broadcast-like zip on equal-length 1d
    const arrs = args.map((x) => asarray(x));
    const n = arrs[0].size;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = pyfunc(...arrs.map((a) => a._valueAtFlat(i)));
    return asarray(Array.from(out));
  };
}


/**
 * Pearson correlation coefficient matrix (rowvar=true: rows are variables).
 */
export function corrcoef(x, y = null, { rowvar = true } = {}) {
  if (y != null) {
    const a = Array.from(asarray(x).toArray().flat(Infinity), Number);
    const b = Array.from(asarray(y).toArray().flat(Infinity), Number);
    const n = Math.min(a.length, b.length);
    const mx = a.slice(0, n).reduce((s, v) => s + v, 0) / n;
    const my = b.slice(0, n).reduce((s, v) => s + v, 0) / n;
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < n; i++) {
      const ux = a[i] - mx, uy = b[i] - my;
      num += ux * uy; dx += ux * ux; dy += uy * uy;
    }
    const r = dx && dy ? num / Math.sqrt(dx * dy) : NaN;
    return asarray([[1, r], [r, 1]]);
  }
  const C = cov(x, { rowvar, ddof: 1 });
  const p = C.shape[0];
  const out = Array.from({ length: p }, () => Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) {
      const den = Math.sqrt(C.get(i, i) * C.get(j, j));
      out[i][j] = den ? C.get(i, j) / den : NaN;
    }
  }
  return asarray(out);
}

/** Weighted average. */
export function average(a, { weights = null, axis = null } = {}) {
  const x = asarray(a);
  if (weights == null) return mean(x);
  const w = asarray(weights);
  if (x.size !== w.size) throw new RangeError('average: weights length mismatch');
  let sw = 0, s = 0;
  for (let i = 0; i < x.size; i++) {
    const wi = Number(w._valueAtFlat(i));
    const xi = Number(x._valueAtFlat(i));
    if (!Number.isFinite(xi) || !Number.isFinite(wi)) continue;
    s += xi * wi;
    sw += wi;
  }
  return sw ? s / sw : NaN;
}


/** Peak-to-peak (max - min). */
export function ptp(a) {
  const x = asarray(a);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < x.size; i++) {
    const v = Number(x._valueAtFlat(i));
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return hi - lo;
}

export function count_nonzero(a) {
  const x = asarray(a);
  let c = 0;
  for (let i = 0; i < x.size; i++) {
    const v = x._valueAtFlat(i);
    if (v !== 0 && v !== null && v !== undefined && !Number.isNaN(Number(v))) c++;
  }
  return c;
}

/**
 * Lexicographic argsort of multiple keys (last key is primary, like NumPy).
 * Keys are 1-D sequences of equal length.
 */
export function lexsort(keys) {
  const ks = keys.map((k) => Array.from(asarray(k).toArray().flat(Infinity)));
  if (!ks.length) return asarray([]);
  const n = ks[0].length;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((i, j) => {
    for (let k = ks.length - 1; k >= 0; k--) {
      const a = ks[k][i], b = ks[k][j];
      if (a < b) return -1;
      if (a > b) return 1;
    }
    return i - j;
  });
  return asarray(idx);
}


// ---------------------------------------------------------------------------
// NumPy feature-completeness batch (v35)
// ---------------------------------------------------------------------------

export function empty(shape, dtype = "float64") {
  const sh = Array.isArray(shape) ? shape : [shape];
  return full(sh, 0, dtype); // JS has no uninitialized typed arrays meaningfully
}

export function empty_like(a, dtype = null) {
  const x = asarray(a);
  return empty(x.shape, dtype ?? x.dtype);
}

export function identity(n, dtype = "float64") {
  return eye(n, n, 0, dtype);
}

export function tri(N, M = null, k = 0, dtype = "float64") {
  const rows = N | 0;
  const cols = M == null ? rows : (M | 0);
  const out = [];
  for (let i = 0; i < rows; i++) {
    const row = [];
    for (let j = 0; j < cols; j++) row.push(j <= i + k ? 1 : 0);
    out.push(row);
  }
  return asarray(out, dtype);
}

export function tril(m, k = 0) {
  const a = asarray(m);
  if (a.ndim !== 2) throw new RangeError("tril expects 2-D");
  const [r, c] = a.shape;
  const out = [];
  for (let i = 0; i < r; i++) {
    const row = [];
    for (let j = 0; j < c; j++) row.push(i >= j - k ? a.get(i, j) : 0);
    out.push(row);
  }
  return asarray(out, a.dtype);
}

export function triu(m, k = 0) {
  const a = asarray(m);
  if (a.ndim !== 2) throw new RangeError("triu expects 2-D");
  const [r, c] = a.shape;
  const out = [];
  for (let i = 0; i < r; i++) {
    const row = [];
    for (let j = 0; j < c; j++) row.push(i <= j - k ? a.get(i, j) : 0);
    out.push(row);
  }
  return asarray(out, a.dtype);
}

export function swapaxes(a, axis1, axis2) {
  const x = asarray(a);
  const axes = Array.from({ length: x.ndim }, (_, i) => i);
  const t = axes[axis1];
  axes[axis1] = axes[axis2];
  axes[axis2] = t;
  return x.transpose(...axes);
}

export function moveaxis(a, source, destination) {
  const x = asarray(a);
  const src = Array.isArray(source) ? source : [source];
  const dst = Array.isArray(destination) ? destination : [destination];
  if (src.length !== dst.length) throw new RangeError("moveaxis length mismatch");
  const axes = Array.from({ length: x.ndim }, (_, i) => i);
  const order = axes.filter((ax) => !src.includes(ax));
  const pairs = src.map((s, i) => [dst[i], s]).sort((a, b) => a[0] - b[0]);
  for (const [d, s] of pairs) order.splice(d, 0, s);
  return x.transpose(...order);
}

export function rot90(m, k = 1, axes = [0, 1]) {
  let a = asarray(m);
  k = ((k % 4) + 4) % 4;
  for (let i = 0; i < k; i++) {
    // transpose then flip along second axis of pair
    a = swapaxes(a, axes[0], axes[1]);
    a = flip(a, axes[1]);
  }
  return a;
}

export function flipud(m) { return flip(asarray(m), 0); }
export function fliplr(m) { return flip(asarray(m), 1); }

export function append(arr, values, axis = null) {
  const a = asarray(arr);
  const v = asarray(values);
  if (axis == null) {
    return concatenate([a.reshape([-1]), v.reshape([-1])], 0);
  }
  return concatenate([a, v], axis);
}

export function delete_(arr, indices, axis = null) {
  const a = asarray(arr);
  const idx = new Set((Array.isArray(indices) ? indices : [indices]).map(Number));
  if (axis == null) {
    const flat = a.toArray().flat(Infinity);
    return asarray(flat.filter((_, i) => !idx.has(i)));
  }
  if (a.ndim !== 2 || axis !== 0) {
    // axis 0 rows for 2d; simple path
    const rows = a.toArray();
    return asarray(rows.filter((_, i) => !idx.has(i)));
  }
  const rows = a.toArray();
  return asarray(rows.filter((_, i) => !idx.has(i)));
}
export { delete_ as delete };

export function compress(condition, a, axis = null) {
  const cond = Array.from(asarray(condition).toArray().flat(Infinity)).map(Boolean);
  const x = asarray(a);
  if (axis == null) {
    const flat = x.toArray().flat(Infinity);
    return asarray(flat.filter((_, i) => cond[i]));
  }
  const rows = x.toArray();
  return asarray(rows.filter((_, i) => cond[i]));
}

export function extract(condition, arr) {
  return compress(condition, arr, null);
}

/** Element-wise ufuncs */
function _ufunc1(name, fn) {
  return function ufunc(x) {
    const a = asarray(x);
    const out = new Float64Array(a.size);
    for (let i = 0; i < a.size; i++) out[i] = fn(Number(a._valueAtFlat(i)));
    return asarray(Array.from(out), "float64").reshape(a.shape);
  };
}
function _ufunc2(name, fn) {
  return function ufunc(x, y) {
    const a = asarray(x), b = asarray(y);
    const n = Math.max(a.size, b.size);
    // equal-size or scalar broadcast
    const out = new Float64Array(a.size);
    const bScalar = b.size === 1;
    if (!bScalar && b.size !== a.size) throw new RangeError(name + ": shape mismatch");
    for (let i = 0; i < a.size; i++) {
      out[i] = fn(Number(a._valueAtFlat(i)), Number(b._valueAtFlat(bScalar ? 0 : i)));
    }
    return asarray(Array.from(out), "float64").reshape(a.shape);
  };
}

export const log2 = _ufunc1("log2", Math.log2);
export const log10 = _ufunc1("log10", Math.log10);
export const log1p = _ufunc1("log1p", Math.log1p);
export const expm1 = _ufunc1("expm1", Math.expm1);
export const reciprocal = _ufunc1("reciprocal", (x) => 1 / x);
export const cbrt = _ufunc1("cbrt", Math.cbrt);
export const degrees = _ufunc1("degrees", (x) => (x * 180) / Math.PI);
export const radians = _ufunc1("radians", (x) => (x * Math.PI) / 180);
export const arcsin = _ufunc1("arcsin", Math.asin);
export const arccos = _ufunc1("arccos", Math.acos);
export const arctan = _ufunc1("arctan", Math.atan);
export const sinh = _ufunc1("sinh", Math.sinh);
export const cosh = _ufunc1("cosh", Math.cosh);
export const tanh = _ufunc1("tanh", Math.tanh);
export const arcsinh = _ufunc1("arcsinh", Math.asinh);
export const arccosh = _ufunc1("arccosh", Math.acosh);
export const arctanh = _ufunc1("arctanh", Math.atanh);

export const arctan2 = _ufunc2("arctan2", Math.atan2);
export const floor_divide = _ufunc2("floor_divide", (x, y) => Math.floor(x / y));
export const mod = _ufunc2("mod", (x, y) => ((x % y) + y) % y);
export const remainder = mod;
export const fmod = _ufunc2("fmod", (x, y) => x % y);
export const hypot = _ufunc2("hypot", Math.hypot);
export const maximum_ufunc = _ufunc2("maximum", Math.max);
export const minimum_ufunc = _ufunc2("minimum", Math.min);

export const equal = _ufunc2("equal", (x, y) => (x === y ? 1 : 0));
export const not_equal = _ufunc2("not_equal", (x, y) => (x !== y ? 1 : 0));
export const greater = _ufunc2("greater", (x, y) => (x > y ? 1 : 0));
export const greater_equal = _ufunc2("greater_equal", (x, y) => (x >= y ? 1 : 0));
export const less = _ufunc2("less", (x, y) => (x < y ? 1 : 0));
export const less_equal = _ufunc2("less_equal", (x, y) => (x <= y ? 1 : 0));

export const logical_and = _ufunc2("logical_and", (x, y) => (x && y ? 1 : 0));
export const logical_or = _ufunc2("logical_or", (x, y) => (x || y ? 1 : 0));
export const logical_xor = _ufunc2("logical_xor", (x, y) => ((!!x) !== (!!y) ? 1 : 0));
export const logical_not = _ufunc1("logical_not", (x) => (x ? 0 : 1));

export function heaviside(x1, x2 = 0.5) {
  const a = asarray(x1);
  const out = new Float64Array(a.size);
  for (let i = 0; i < a.size; i++) {
    const v = Number(a._valueAtFlat(i));
    out[i] = v < 0 ? 0 : v === 0 ? x2 : 1;
  }
  return asarray(Array.from(out)).reshape(a.shape);
}

export function nanprod(a) {
  const x = asarray(a);
  let p = 1;
  for (let i = 0; i < x.size; i++) {
    const v = Number(x._valueAtFlat(i));
    if (Number.isFinite(v)) p *= v;
  }
  return p;
}

export function nanvar(a, ddof = 0) {
  const x = asarray(a);
  const vals = [];
  for (let i = 0; i < x.size; i++) {
    const v = Number(x._valueAtFlat(i));
    if (Number.isFinite(v)) vals.push(v);
  }
  if (vals.length <= ddof) return NaN;
  const m = vals.reduce((s, v) => s + v, 0) / vals.length;
  return vals.reduce((s, v) => s + (v - m) ** 2, 0) / (vals.length - ddof);
}

export function column_stack(tup) {
  const cols = tup.map((t) => {
    const a = asarray(t);
    return a.ndim === 1 ? a.reshape([a.size, 1]) : a;
  });
  return concatenate(cols, 1);
}

export function row_stack(tup) {
  return vstack(tup);
}

export function dstack(tup) {
  // stack along third axis — promote 1d/2d
  const arrs = tup.map((t) => {
    let a = asarray(t);
    if (a.ndim === 1) a = a.reshape([1, a.size, 1]);
    else if (a.ndim === 2) a = a.reshape([a.shape[0], a.shape[1], 1]);
    return a;
  });
  return concatenate(arrs, 2);
}

export function array_split(ary, indices_or_sections, axis = 0) {
  const a = asarray(ary);
  if (a.ndim !== 1 && axis !== 0) {
    // only axis 0 / 1d supported fully
  }
  const data = a.ndim === 1 ? a.toArray() : a.toArray();
  const n = data.length;
  let sections;
  if (typeof indices_or_sections === "number") {
    const k = indices_or_sections | 0;
    const size = Math.floor(n / k);
    const rem = n % k;
    sections = [];
    let start = 0;
    for (let i = 0; i < k; i++) {
      const len = size + (i < rem ? 1 : 0);
      sections.push(asarray(data.slice(start, start + len)));
      start += len;
    }
    return sections;
  }
  const idx = [0, ...indices_or_sections, n];
  const out = [];
  for (let i = 0; i < idx.length - 1; i++) out.push(asarray(data.slice(idx[i], idx[i + 1])));
  return out;
}

export function hsplit(ary, indices_or_sections) {
  const a = asarray(ary);
  if (a.ndim === 1) return array_split(a, indices_or_sections, 0);
  // split columns
  const rows = a.toArray();
  const cols = rows[0].length;
  let cuts;
  if (typeof indices_or_sections === "number") {
    const k = indices_or_sections | 0;
    if (cols % k) throw new RangeError("hsplit: does not divide evenly");
    const w = cols / k;
    cuts = Array.from({ length: k }, (_, i) => i * w);
    cuts.push(cols);
  } else {
    cuts = [0, ...indices_or_sections, cols];
  }
  const parts = [];
  for (let p = 0; p < cuts.length - 1; p++) {
    parts.push(asarray(rows.map((r) => r.slice(cuts[p], cuts[p + 1]))));
  }
  return parts;
}

export function vsplit(ary, indices_or_sections) {
  return array_split(asarray(ary), indices_or_sections, 0);
}

/** Minimal numpy.linalg */
export const linalg = Object.freeze({
  norm(x, ord = null) {
    const a = asarray(x);
    if (ord == null || ord === 2) {
      let s = 0;
      for (let i = 0; i < a.size; i++) s += Number(a._valueAtFlat(i)) ** 2;
      return Math.sqrt(s);
    }
    if (ord === 1) {
      let s = 0;
      for (let i = 0; i < a.size; i++) s += Math.abs(Number(a._valueAtFlat(i)));
      return s;
    }
    if (ord === Infinity) {
      let m = 0;
      for (let i = 0; i < a.size; i++) m = Math.max(m, Math.abs(Number(a._valueAtFlat(i))));
      return m;
    }
    if (ord === -Infinity) {
      let m = Infinity;
      for (let i = 0; i < a.size; i++) m = Math.min(m, Math.abs(Number(a._valueAtFlat(i))));
      return m;
    }
    // Frobenius for 2d
    if (ord === "fro") return linalg.norm(a, 2);
    throw new RangeError("unsupported ord");
  },
  det(a) {
    const A = asarray(a);
    if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("det needs square matrix");
    const n = A.shape[0];
    const M = A.toArray().map((r) => r.map(Number));
    let d = 1;
    for (let i = 0; i < n; i++) {
      let piv = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      if (Math.abs(M[piv][i]) < 1e-15) return 0;
      if (piv !== i) { const tmp = M[i]; M[i] = M[piv]; M[piv] = tmp; d = -d; }
      d *= M[i][i];
      for (let r = i + 1; r < n; r++) {
        const f = M[r][i] / M[i][i];
        for (let c = i; c < n; c++) M[r][c] -= f * M[i][c];
      }
    }
    return d;
  },
  inv(a) {
    const A = asarray(a);
    if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("inv needs square");
    const n = A.shape[0];
    const M = A.toArray().map((r) => r.map(Number));
    const I = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
    for (let i = 0; i < n; i++) {
      let piv = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      if (Math.abs(M[piv][i]) < 1e-15) throw new RangeError("singular matrix");
      if (piv !== i) { [M[i], M[piv]] = [M[piv], M[i]]; [I[i], I[piv]] = [I[piv], I[i]]; }
      const div = M[i][i];
      for (let c = 0; c < n; c++) { M[i][c] /= div; I[i][c] /= div; }
      for (let r = 0; r < n; r++) {
        if (r === i) continue;
        const f = M[r][i];
        for (let c = 0; c < n; c++) { M[r][c] -= f * M[i][c]; I[r][c] -= f * I[i][c]; }
      }
    }
    return asarray(I);
  },
  solve(a, b) {
    // Gauss elimination
    const A = asarray(a);
    const B = asarray(b);
    const n = A.shape[0];
    const M = A.toArray().map((r, i) => {
      const row = r.map(Number);
      if (B.ndim === 1) row.push(Number(B._valueAtFlat(i)));
      else row.push(...B.toArray()[i].map(Number));
      return row;
    });
    const m = M[0].length - n;
    for (let i = 0; i < n; i++) {
      let piv = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      if (Math.abs(M[piv][i]) < 1e-15) throw new RangeError("singular matrix");
      if (piv !== i) [M[i], M[piv]] = [M[piv], M[i]];
      const div = M[i][i];
      for (let c = i; c < n + m; c++) M[i][c] /= div;
      for (let r = 0; r < n; r++) {
        if (r === i) continue;
        const f = M[r][i];
        for (let c = i; c < n + m; c++) M[r][c] -= f * M[i][c];
      }
    }
    if (B.ndim === 1) return asarray(M.map((r) => r[n]));
    return asarray(M.map((r) => r.slice(n)));
  },
  svd(a, full_matrices = false) {
    // Thin SVD via AtA eigensystem (small matrices only)
    const A = asarray(a);
    if (A.ndim !== 2) throw new RangeError("svd expects 2-D");
    const m = A.shape[0], n = A.shape[1];
    const mat = A.toArray().map((r) => r.map(Number));
    // Compute AtA
    const AtA = Array.from({ length: n }, () => Array(n).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      let s = 0; for (let k = 0; k < m; k++) s += mat[k][i] * mat[k][j];
      AtA[i][j] = s;
    }
    // power-iteration style for dominant singular values (simplified diagonal of R from QR-ish)
    // Use Jacobi-like 2x2 sweeps for small n
    let V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
    let B = AtA.map((r) => r.slice());
    for (let iter = 0; iter < 40 * n; iter++) {
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const app = B[p][p], aqq = B[q][q], apq = B[p][q];
        if (Math.abs(apq) < 1e-15) continue;
        const tau = (aqq - app) / (2 * apq);
        const t = Math.sign(tau) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t), s = t * c;
        for (let k = 0; k < n; k++) {
          const bpk = B[p][k], bqk = B[q][k];
          B[p][k] = c * bpk - s * bqk;
          B[q][k] = s * bpk + c * bqk;
        }
        for (let k = 0; k < n; k++) {
          const bkp = B[k][p], bkq = B[k][q];
          B[k][p] = c * bkp - s * bkq;
          B[k][q] = s * bkp + c * bkq;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    const eig = B.map((r, i) => Math.max(0, r[i]));
    const order = eig.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    const S = order.map(([v]) => Math.sqrt(v));
    const Vsorted = order.map(([, i]) => V.map((row) => row[i]));
    // U = A V S^+
    const Ucols = [];
    for (let j = 0; j < n; j++) {
      if (S[j] < 1e-14) { Ucols.push(Array(m).fill(0)); continue; }
      const vj = Vsorted[j];
      const col = Array(m).fill(0);
      for (let i = 0; i < m; i++) {
        let s = 0; for (let k = 0; k < n; k++) s += mat[i][k] * vj[k];
        col[i] = s / S[j];
      }
      Ucols.push(col);
    }
    const U = Array.from({ length: m }, (_, i) => Ucols.map((c) => c[i]));
    const Vt = Vsorted.map((col) => col); // already rows as columns transposed-ish
    // Vsorted[j] is eigenvector j as array of length n — Vt should be n x n with rows = V^T
    const VT = Array.from({ length: n }, (_, j) => Array.from({ length: n }, (_, i) => Vsorted[j][i]));
    return [asarray(U), asarray(S), asarray(VT)];
  },
  null_space(a, rcond = null) {
    const [, S, Vt] = this.svd(a);
    const s = S.toArray();
    const eps = rcond == null ? 1e-12 * Math.max(...s, 1) : rcond;
    const vt = Vt.toArray();
    const nulls = [];
    for (let i = 0; i < s.length; i++) if (s[i] <= eps) nulls.push(vt[i]);
    return nulls.length ? asarray(nulls) : asarray([]);
  },
  matrix_power(a, n) {
    let nInt = n | 0;
    let base = asarray(a);
    if (nInt < 0) { base = linalg.inv(base); nInt = -nInt; }
    if (nInt === 0) return eye(base.shape[0]);
    let result = null;
    let p = base;
    while (nInt > 0) {
      if (nInt & 1) result = result ? matmul(result, p) : p;
      p = matmul(p, p);
      nInt >>= 1;
    }
    return result;
  },
});


// ---- NumPy completeness pass v39 ----
export function ediff1d(ary, to_end = null, to_begin = null) {
  const a = Array.from(asarray(ary).toArray().flat(Infinity), Number);
  const d = [];
  for (let i = 1; i < a.length; i++) d.push(a[i] - a[i - 1]);
  if (to_begin != null) d.unshift(...(Array.isArray(to_begin) ? to_begin : [to_begin]));
  if (to_end != null) d.push(...(Array.isArray(to_end) ? to_end : [to_end]));
  return asarray(d);
}

export function flatnonzero(a) {
  const x = asarray(a);
  const out = [];
  for (let i = 0; i < x.size; i++) {
    const v = x._valueAtFlat(i);
    if (v) out.push(i);
  }
  return asarray(out);
}

export function trim_zeros(filt, trim = "fb") {
  const a = Array.from(asarray(filt).toArray().flat(Infinity));
  let start = 0, end = a.length;
  if (trim.includes("f")) while (start < end && !a[start]) start++;
  if (trim.includes("b")) while (end > start && !a[end - 1]) end--;
  return asarray(a.slice(start, end));
}

export function unravel_index(indices, shape) {
  const sh = Array.isArray(shape) ? shape : [shape];
  const idx = Array.isArray(indices) ? indices : [indices];
  const ndim = sh.length;
  const coords = Array.from({ length: ndim }, () => []);
  for (const flat of idx) {
    let r = flat;
    for (let d = ndim - 1; d >= 0; d--) {
      const s = sh[d];
      coords[d].push(((r % s) + s) % s);
      r = Math.floor(r / s);
    }
  }
  return coords.map((c) => asarray(c));
}

export function ravel_multi_index(multi_index, shape) {
  const sh = Array.isArray(shape) ? shape : [shape];
  const coords = multi_index.map((c) => Array.from(asarray(c).toArray().flat(Infinity)));
  const n = coords[0].length;
  const out = [];
  for (let i = 0; i < n; i++) {
    let flat = 0;
    for (let d = 0; d < sh.length; d++) flat = flat * sh[d] + coords[d][i];
    out.push(flat);
  }
  return asarray(out);
}

export function vdot(a, b) {
  const x = Array.from(asarray(a).toArray().flat(Infinity), Number);
  const y = Array.from(asarray(b).toArray().flat(Infinity), Number);
  let s = 0;
  for (let i = 0; i < Math.min(x.length, y.length); i++) s += x[i] * y[i];
  return s;
}

export function kron(a, b) {
  const A = asarray(a), B = asarray(b);
  const a2 = A.ndim === 1 ? A.reshape([A.size, 1]) : A;
  const b2 = B.ndim === 1 ? B.reshape([1, B.size]) : B;
  // only 2d path
  const AA = a2.ndim === 1 ? [[...a2.toArray()]] : a2.toArray();
  const BB = b2.ndim === 1 ? [b2.toArray()] : b2.toArray();
  const rows = [];
  for (const rowA of AA) {
    for (const rowB of BB) {
      const row = [];
      for (const va of rowA) for (const vb of rowB) row.push(Number(va) * Number(vb));
      rows.push(row);
    }
    // for 2d kron: each element of A scales whole B
  }
  // Proper kron for 2d:
  const Ar = asarray(a).ndim === 1 ? asarray(a).reshape([1, asarray(a).size]).toArray() : asarray(a).toArray();
  const Br = asarray(b).ndim === 1 ? asarray(b).reshape([asarray(b).size, 1]).toArray() : asarray(b).toArray();
  // fix: standard kron
  const ma = Ar.length, na = Ar[0].length, mb = Br.length, nb = Br[0].length;
  const out = Array.from({ length: ma * mb }, () => Array(na * nb).fill(0));
  for (let i = 0; i < ma; i++)
    for (let j = 0; j < na; j++)
      for (let k = 0; k < mb; k++)
        for (let l = 0; l < nb; l++)
          out[i * mb + k][j * nb + l] = Number(Ar[i][j]) * Number(Br[k][l]);
  return asarray(out);
}

export function tensordot(a, b, axes = 2) {
  // axes as int: sum over last N axes of a and first N of b
  const A = asarray(a), B = asarray(b);
  if (typeof axes === "number") {
    const n = axes;
    // flatten last n of A and first n of B
    const aFlat = A.toArray().flat(Infinity).map(Number);
    const bFlat = B.toArray().flat(Infinity).map(Number);
    // if both 1d-ish after flatten equal length for n=1 vector dot
    if (A.ndim === 1 && B.ndim === 1) return vdot(A, B);
    // matrix path n=1: matmul
    if (A.ndim === 2 && B.ndim === 2 && n === 1) return matmul(A, B);
    // fallback scalar contraction of trailing
    const k = A.shape[A.shape.length - 1];
    if (B.shape[0] !== k) throw new RangeError("tensordot shape mismatch");
    // treat as (M,K) x (K,N)
    const M = A.size / k, N = B.size / k;
    const AA = aFlat, BB = bFlat;
    const out = [];
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < N; j++) {
        let s = 0;
        for (let t = 0; t < k; t++) s += AA[i * k + t] * BB[t * N + j];
        out.push(s);
      }
    }
    return asarray(out.length === 1 ? out[0] : out);
  }
  throw new TypeError("tensordot: only integer axes supported");
}

export function angle(z, deg = false) {
  const a = asarray(z);
  const out = new Float64Array(a.size);
  for (let i = 0; i < a.size; i++) {
    const v = a._valueAtFlat(i);
    const re = typeof v === "object" && v && "re" in v ? v.re : Number(v);
    const im = typeof v === "object" && v && "im" in v ? v.im : 0;
    let ang = Math.atan2(im, re);
    if (deg) ang *= 180 / Math.PI;
    out[i] = ang;
  }
  return asarray(Array.from(out)).reshape(a.shape);
}

export function real(z) {
  const a = asarray(z);
  const out = new Float64Array(a.size);
  for (let i = 0; i < a.size; i++) {
    const v = a._valueAtFlat(i);
    out[i] = typeof v === "object" && v && "re" in v ? v.re : Number(v);
  }
  return asarray(Array.from(out)).reshape(a.shape);
}

export function imag(z) {
  const a = asarray(z);
  const out = new Float64Array(a.size);
  for (let i = 0; i < a.size; i++) {
    const v = a._valueAtFlat(i);
    out[i] = typeof v === "object" && v && "im" in v ? v.im : 0;
  }
  return asarray(Array.from(out)).reshape(a.shape);
}

export function conj(z) {
  const a = asarray(z);
  const out = [];
  for (let i = 0; i < a.size; i++) {
    const v = a._valueAtFlat(i);
    if (typeof v === "object" && v && "re" in v) out.push({ re: v.re, im: -v.im });
    else out.push(Number(v));
  }
  return asarray(out).reshape(a.shape);
}

export function fromfunction(fn, shape, dtype = "float64") {
  const sh = Array.isArray(shape) ? shape : [shape];
  if (sh.length === 1) {
    return asarray(Array.from({ length: sh[0] }, (_, i) => fn(i)), dtype);
  }
  if (sh.length === 2) {
    const out = [];
    for (let i = 0; i < sh[0]; i++) {
      const row = [];
      for (let j = 0; j < sh[1]; j++) row.push(fn(i, j));
      out.push(row);
    }
    return asarray(out, dtype);
  }
  throw new RangeError("fromfunction supports 1-D or 2-D shape");
}

export function diagflat(v, k = 0) {
  const a = Array.from(asarray(v).toArray().flat(Infinity), Number);
  const n = a.length + Math.abs(k);
  const out = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < a.length; i++) {
    const r = k >= 0 ? i : i - k;
    const c = k >= 0 ? i + k : i;
    if (r >= 0 && r < n && c >= 0 && c < n) out[r][c] = a[i];
  }
  return asarray(out);
}

export function vander(x, N = null, increasing = false) {
  const a = Array.from(asarray(x).toArray().flat(Infinity), Number);
  const n = N == null ? a.length : N;
  const out = a.map((xi) => {
    const row = Array.from({ length: n }, (_, j) => xi ** j);
    return increasing ? row : row.reverse();
  });
  return asarray(out);
}

export function broadcast_arrays(...args) {
  const arrs = args.map((x) => asarray(x));
  // only equal shapes or scalar broadcast to max size 1d
  const maxSize = Math.max(...arrs.map((a) => a.size));
  return arrs.map((a) => {
    if (a.size === maxSize) return a;
    if (a.size === 1) {
      const v = a._valueAtFlat(0);
      return asarray(Array.from({ length: maxSize }, () => v));
    }
    throw new RangeError("broadcast_arrays: incompatible shapes");
  });
}

export function apply_along_axis(func1d, axis, arr) {
  const a = asarray(arr);
  if (a.ndim !== 2) throw new RangeError("apply_along_axis: 2-D only in this build");
  if (axis === 1 || axis === -1) {
    return asarray(a.toArray().map((row) => func1d(row)));
  }
  // axis 0: columns
  const rows = a.toArray();
  const cols = rows[0].length;
  const out = [];
  for (let j = 0; j < cols; j++) {
    const col = rows.map((r) => r[j]);
    out.push(func1d(col));
  }
  return asarray(out);
}

export const numpy = Object.freeze({
  NDArray, array, asarray, zeros, ones, full, arange, linspace, logspace, geomspace, eye,
  add, subtract, multiply, divide, power, maximum, minimum, exp, log, sqrt, sin, cos, tan,
  abs, floor, ceil, round, negative, sum, mean, std, var: var_, min, max, dot, matmul, einsum,
  prod, cumsum, diff, clip, where, zerosLike, onesLike, isfinite, isnan, all, any, argmax, argmin,
  quantile, percentile, nanpercentile, concatenate, stack, vstack, hstack, diag, trace, random,
  default_rng, encodeNPY, decodeNPY, sort, argsort, unique, convolve, moving_average, squeeze,
  expandDims, flatten, ravel, repeat, tile, flip, roll, nonzero, countNonzero, cumprod, median,
  isclose, allclose, arrayEqual, outer, inner, cross, nansum, nanmean, nanmin, nanmax, nanstd,
  nanquantile, nanmedian, meshgrid, histogram, bincount, gradient, atleast_1d, atleast_2d,
  broadcast_to, trapz, trapezoid, searchsorted, digitize, argwhere, full_like, zeros_like, ones_like, polyfit, polyval, cov, nan_to_num, isin, in1d, union1d, intersect1d, setdiff1d, setxor1d, nanargmax, nanargmin, vectorize, corrcoef, average, ptp, count_nonzero, lexsort,
  empty, empty_like, identity, tri, tril, triu, swapaxes, moveaxis, rot90, flipud, fliplr,
  append, delete_, delete: delete_, compress, extract, column_stack, row_stack, dstack,
  array_split, hsplit, vsplit,
  log2, log10, log1p, expm1, reciprocal, cbrt, degrees, radians,
  arcsin, arccos, arctan, arctan2, sinh, cosh, tanh, arcsinh, arccosh, arctanh,
  floor_divide, mod, remainder, fmod, hypot, heaviside,
  equal, not_equal, greater, greater_equal, less, less_equal,
  logical_and, logical_or, logical_xor, logical_not,
  nanprod, nanvar, linalg,
  ediff1d, flatnonzero, trim_zeros, unravel_index, ravel_multi_index,
  vdot, kron, tensordot, angle, real, imag, conj, fromfunction,
  diagflat, vander, broadcast_arrays, apply_along_axis
});
export default numpy;

