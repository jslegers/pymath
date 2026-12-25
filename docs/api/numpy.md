# NumPy-inspired array API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/ndarray.js`.

NDArray, broadcasting, ufuncs, reductions, linalg helpers, RNG, NPY codec. Import as `np` / `numpy` or `pymath/numpy`.

## Module `src/science/ndarray.js`

### Exports

- `NDArray`
- `Random`
- `add`
- `allclose`
- `angle`
- `append`
- `apply_along_axis`
- `arccos`
- `arccosh`
- `arcsin`
- `arcsinh`
- `arctan`
- `arctan2`
- `arctanh`
- `argmax`
- `argsort`
- `argwhere`
- `array`
- `arrayEqual`
- `array_split`
- `asarray`
- `atleast_1d`
- `atleast_2d`
- `average`
- `bincount`
- `broadcast_arrays`
- `broadcast_to`
- `cbrt`
- `clip`
- `column_stack`
- `compress`
- `concatenate`
- `conj`
- `convolve`
- `corrcoef`
- `cosh`
- `countNonzero`
- `count_nonzero`
- `cov`
- `cross`
- `cumprod`
- `cumsum`
- `decodeNPY`
- `degrees`
- `delete`
- `delete_`
- `diag`
- `diagflat`
- `diff`
- `digitize`
- `dot`
- `dstack`
- `ediff1d`
- `einsum`
- `empty`
- `empty_like`
- `encodeNPY`
- `equal`
- `exp`
- `expandDims`
- `expm1`
- `extract`
- `flatnonzero`
- `flatten`
- `flip`
- `fliplr`
- `flipud`
- `floor_divide`
- `fmod`
- `fromfunction`
- `full_like`
- `geomspace`
- `gradient`
- `greater`
- `greater_equal`
- `heaviside`
- `histogram`
- `hsplit`
- `hypot`
- `identity`
- `imag`
- `in1d`
- `inner`
- `intersect1d`
- `isclose`
- `isin`
- `kron`
- `less`
- `less_equal`
- `lexsort`
- `linalg`
- `log10`
- `log1p`
- `log2`
- `logical_and`
- `logical_not`
- `logical_or`
- `logical_xor`
- `logspace`
- `matmul`
- `maximum_ufunc`
- `median`
- `meshgrid`
- `minimum_ufunc`
- `mod`
- `moveaxis`
- `moving_average`
- `nan_to_num`
- `nanargmax`
- `nanargmin`
- `nanmax`
- `nanmean`
- `nanmin`
- `nanpercentile`
- `nanprod`
- `nanquantile`
- `nanstd`
- `nansum`
- `nanvar`
- `nonzero`
- `not_equal`
- `numpy`
- `ones_like`
- `outer`
- `polyfit`
- `polyval`
- `prod`
- `ptp`
- `quantile`
- `radians`
- `random`
- `ravel`
- `ravel_multi_index`
- `real`
- `reciprocal`
- `remainder`
- `repeat`
- `roll`
- `rot90`
- `row_stack`
- `searchsorted`
- `setdiff1d`
- `setxor1d`
- `sinh`
- `sort`
- `squeeze`
- `stack`
- `sum`
- `swapaxes`
- `tanh`
- `tensordot`
- `tile`
- `trace`
- `trapezoid`
- `trapz`
- `tri`
- `tril`
- `trim_zeros`
- `triu`
- `union1d`
- `unique`
- `unravel_index`
- `vander`
- `var_`
- `vdot`
- `vectorize`
- `vsplit`
- `vstack`
- `where`
- `zerosLike`
- `zeros_like`

### Documented symbols (from JSDoc)

#### `NDArray`

NumPy-inspired n-dimensional arrays. Basic indexing/reshape/transpose return shared-buffer views. */ const product = xs => xs.reduce((a,b)=>a*b,1); const DTYPES = Object.freeze({float64:Float64Array,float32:Float32Array,int32:Int32Array,uint32:Uint32Array,int16:Int16Array,uint16:Uint16Array,int8:Int8Array,uint8:Uint8Array,bool:Uint8Array}); const DTYPE_NAMES = new Map(Object.entries(DTYPES).map(([k,v])=>[v,k])); const dtypeCtor = dtype => { if(typeof dtype==='function' && DTYPE_NAMES.has(dtype)) return dtype; const C=DTYPES[String(dtype??'float64').toLowerCase()]; if(!C) throw new TypeError(`unsupported dtype: ${dtype}`); return C; }; const shapeOf = v => { if(!Array.isArray(v)&&!ArrayBuffer.isView(v))return []; if(!v.length)return [0];const c=shapeOf(v[0]);for(let i=1;i<v.length;i++){const s=shapeOf(v[i]);if(s.length!==c.length||s.some((x,j)=>x!==c[j]))throw new RangeError('array must be rectangular');}return [v.length,...c]; }; const flattenValues=(v,o=[])=>{if(Array.isArray(v)||ArrayBuffer.isView(v))for(const x of v)flattenValues(x,o);else o.push(v);return o;}; const stridesOf=s=>s.map((_,i)=>product(s.slice(i+1))); const coords=(i,s)=>{const st=stridesOf(s),c=[];for(let d=0;d<s.length;d++)c[d]=Math.floor(i/st[d])%s[d];return c;}; const flatIndex=(c,s)=>c.reduce((n,x,i)=>n+x*stridesOf(s)[i],0); const nested=(a,s,offset={i:0})=>!s.length?a[offset.i++]:Array.from({length:s[0]},()=>nested(a,s.slice(1),offset)); const dims=s=>{const a=Array.isArray(s)?[...s]:[s];if(a.some(x=>!Number.isInteger(x)||x<0))throw new RangeError('invalid shape');return a;}; const normAxis=(a,n)=>{if(a===undefined||a===null)return null;a=a<0?a+n:a;if(!Number.isInteger(a)||a<0||a>=n)throw new RangeError('axis out of bounds');return a;}; const bshape=(a,b)=>{const n=Math.max(a.length,b.length),s=[];for(let i=0;i<n;i++){const x=a[a.length-n+i]??1,y=b[b.length-n+i]??1;if(x!==y&&x!==1&&y!==1)throw new RangeError('operands could not be broadcast');s.push(Math.max(x,y));}return s;}; const isSlice=x=>x&&typeof x==='object'&&!Array.isArray(x)&&!(x instanceof Date)&&!ArrayBuffer.isView(x); function sliceIndices(n,s={}){let step=s.step??1;if(!Number.isInteger(step)||step===0)throw new RangeError('slice step cannot be zero');let start=s.start??(step>0?0:n-1),stop=s.stop??(step>0?n:-1);if(start<0)start+=n;if(stop<0&&s.stop!==undefined)stop+=n;if(step>0){start=Math.max(0,Math.min(n,start));stop=Math.max(0,Math.min(n,stop));}else{start=Math.max(-1,Math.min(n-1,start));stop=Math.max(-1,Math.min(n-1,stop));}const a=[];if(step>0)for(let i=start;i<stop;i+=step)a.push(i);else for(let i=start;i>stop;i+=step)a.push(i);return a;} const isSharedStorage = v => v && typeof v === 'object' && v.data && ArrayBuffer.isView(v.data) && typeof v.dtype === 'string'; const hasNullMask = m => { if (!m) return false; if (Array.isArray(m)) return m.some(Boolean); if (ArrayBuffer.isView(m)) { for (let i = 0; i < m.length; i++) if (m[i]) return true; return false; } return Boolean(m); }; /** N-dimensional typed-array container with shape-aware operations.

#### `asarray`

NumPy-like mixed advanced indexing. Advanced index arrays broadcast together and always return a copy. */ getitem(...selectors){ const ELLIPSIS=NDArray.ELLIPSIS, NEWAXIS=NDArray.NEWAXIS; if(selectors.length===1&&Array.isArray(selectors[0])&&selectors[0].__indexTuple)selectors=[...selectors[0]]; const ell=selectors.indexOf(ELLIPSIS);if(ell>=0){if(selectors.lastIndexOf(ELLIPSIS)!==ell)throw new RangeError('an index can only have a single ellipsis');const consumed=selectors.filter(x=>x!==NEWAXIS&&x!==ELLIPSIS).length;selectors.splice(ell,1,...Array(Math.max(0,this.ndim-consumed)).fill(null));} const consumed=selectors.filter(x=>x!==NEWAXIS).length;if(consumed>this.ndim)throw new RangeError('too many indices');while(selectors.filter(x=>x!==NEWAXIS).length<this.ndim)selectors.push(null); const specs=[];let axis=0;for(const q of selectors){if(q===NEWAXIS){specs.push({kind:'newaxis'});continue;}const n=this.shape[axis];if(Number.isInteger(q)){let v=q<0?q+n:q;if(v<0||v>=n)throw new RangeError('index out of bounds');specs.push({kind:'scalar',value:v,axis:axis++});continue;}if(q==null||(isSlice(q)&&!(q instanceof NDArray))){const ix=sliceIndices(n,q??{});specs.push({kind:'basic',values:ix,axis:axis++});continue;}let vals,sh;if(q instanceof NDArray){vals=Array.from({length:q.size},(_,i)=>q._valueAtFlat(i));sh=[...q.shape];}else if(Array.isArray(q)||ArrayBuffer.isView(q)){vals=Array.from(q);sh=[vals.length];}else throw new TypeError('unsupported index selector');if(vals.length&&vals.every(v=>typeof v==='boolean')){if(vals.length!==n)throw new RangeError('boolean index shape mismatch');vals=vals.flatMap((v,i)=>v?[i]:[]);sh=[vals.length];}vals=vals.map(v=>{if(!Number.isInteger(v))throw new TypeError('advanced indices must be integers or booleans');v=v<0?v+n:v;if(v<0||v>=n)throw new RangeError('index out of bounds');return v;});specs.push({kind:'advanced',values:vals,shape:sh,axis:axis++});} const adv=specs.map((s,i)=>s.kind==='advanced'?i:-1).filter(i=>i>=0);let advShape=[];if(adv.length){advShape=[...specs[adv[0]].shape];for(const i of adv.slice(1))advShape=bshape(advShape,specs[i].shape);} const advContiguous=adv.length<2||adv.every((v,i)=>i===0||v===adv[i-1]+1);const firstAdv=adv[0]??-1;const basicBefore=specs.slice(0,firstAdv).filter(s=>s.kind==='basic'||s.kind==='newaxis').map(s=>s.kind==='newaxis'?1:s.values.length);const basicAfter=specs.slice(firstAdv+1).filter(s=>s.kind==='basic'||s.kind==='newaxis').map(s=>s.kind==='newaxis'?1:s.values.length);const basicAll=specs.filter(s=>s.kind==='basic'||s.kind==='newaxis').map(s=>s.kind==='newaxis'?1:s.values.length);const outShape=adv.length?(advContiguous?[...basicBefore,...advShape,...basicAfter]:[...advShape,...basicAll]):basicAll; const size=product(outShape),C=dtypeCtor(this.dtype),out=new C(size);const advOffset=advContiguous?basicBefore.length:0;const advRank=advShape.length; for(let z=0;z<size;z++){const oc=coords(z,outShape);const ac=advRank?oc.slice(advOffset,advOffset+advRank):[];const src=new Array(this.ndim);let basicPos=0;for(let si=0;si<specs.length;si++){const sp=specs[si];if(sp.kind==='newaxis'){basicPos++;continue;}if(sp.kind==='scalar'){src[sp.axis]=sp.value;continue;}if(sp.kind==='basic'){const outPos=adv.length?(advContiguous?(si<firstAdv?basicPos:advOffset+advRank+(basicPos-basicBefore.length)):(advRank+basicPos)):basicPos;const c=oc[outPos]??0;src[sp.axis]=sp.values[c];basicPos++;continue;}let idx=0;const pad=advRank-sp.shape.length;for(let d=0;d<sp.shape.length;d++){const c=sp.shape[d]===1?0:ac[pad+d];idx=idx*sp.shape[d]+c;}src[sp.axis]=sp.values[idx];} let off=this.offset;for(let d=0;d<src.length;d++)off+=src[d]*this.strides[d];out[z]=this.data[off];} return new NDArray(out,outShape,{dtype:this.dtype}); } getItem(...selectors){return this.getitem(...selectors);} /** NumPy-style indexed assignment. The final argument is broadcast to the selected shape. */ setitem(...args){ if(args.length<2)throw new TypeError('setitem requires an index and a value'); const value=args.pop();let selectors=args; if(selectors.length===1&&Array.isArray(selectors[0])&&selectors[0].__indexTuple)selectors=[...selectors[0]]; const logical=NDArray.arange(this.size).reshape(this.shape), selected=logical.getitem(...selectors); const rhs=value instanceof NDArray?value:NDArray.array(value); const outShape=selected.shape, rhsShape=rhs.shape; let broadcast;try{broadcast=bshape(outShape,rhsShape);}catch{throw new RangeError(`assignment value shape [${rhsShape}] cannot broadcast to indexed shape [${outShape}]`);} if(broadcast.length!==outShape.length||broadcast.some((n,i)=>n!==outShape[i]))throw new RangeError(`assignment value shape [${rhsShape}] cannot broadcast to indexed shape [${outShape}]`); const outCoords=coords;const rank=outShape.length; for(let i=0;i<selected.size;i++){ const target=selected._valueAtFlat(i), targetCoords=outCoords(i,outShape), srcCoords=new Array(rhs.ndim); const pad=rank-rhs.ndim; for(let d=0;d<rhs.ndim;d++){const od=pad+d;srcCoords[d]=rhs.shape[d]===1?0:(targetCoords[od]??0);} const logicalCoords=outCoords(target,this.shape);this.data[this._offset(logicalCoords)]=rhs.ndim?rhs.get(...srcCoords):rhs._valueAtFlat(0); } return this; } setItem(...args){return this.setitem(...args);} static indexTuple(...selectors){const tuple=[...selectors];Object.defineProperty(tuple,'__indexTuple',{value:true});return tuple;} static get ELLIPSIS(){return Symbol.for('pymath.ndarray.ellipsis');} static get NEWAXIS(){return Symbol.for('pymath.ndarray.newaxis');} /** Basic slicing returns a shared-buffer view; advanced integer/boolean indexing returns a copy. */ slice(...selectors){while(selectors.length<this.ndim)selectors.push({});if(selectors.length!==this.ndim)throw new RangeError('too many indices');let off=this.offset,shape=[],strides=[],advanced=false,advancedValues=[];for(let d=0;d<this.ndim;d++){const q=selectors[d];if(Number.isInteger(q)){let x=q<0?q+this.shape[d]:q;if(x<0||x>=this.shape[d])throw new RangeError('index out of bounds');off+=x*this.strides[d];}else if(isSlice(q)||q==null){const ix=sliceIndices(this.shape[d],q??{});if(q&&q.indices){advanced=true;advancedValues.push(ix);}else{if(ix.length)off+=ix[0]*this.strides[d];shape.push(ix.length);strides.push(this.strides[d]*(q?.step??1));}}else if(Array.isArray(q)||ArrayBuffer.isView(q)){advanced=true;let ix=Array.from(q);if(ix.length&&ix.every(v=>typeof v==='boolean'))ix=ix.flatMap((v,i)=>v?[i]:[]);ix=ix.map(v=>{v=Number(v);if(v<0)v+=this.shape[d];if(!Number.isInteger(v)||v<0||v>=this.shape[d])throw new RangeError('index out of bounds');return v;});advancedValues.push(ix);}else throw new TypeError('unsupported index selector');} if(advanced){if(selectors.filter(q=>Array.isArray(q)||ArrayBuffer.isView(q)).length!==1)throw new RangeError('only one advanced index axis is supported');const axis=selectors.findIndex(q=>Array.isArray(q)||ArrayBuffer.isView(q));const ix=advancedValues[0],outShape=this.shape.map((n,d)=>d===axis?ix.length:(Number.isInteger(selectors[d])?null:(isSlice(selectors[d])?sliceIndices(n,selectors[d]).length:n))).filter(x=>x!==null);const out=new Float64Array(product(outShape));for(let z=0;z<out.length;z++){const oc=coords(z,outShape),src=[];let p=0;for(let d=0;d<this.ndim;d++){const q=selectors[d];if(Number.isInteger(q))src.push(q);else if(d===axis)src.push(ix[oc[p++]]);else{const si=isSlice(q)?sliceIndices(this.shape[d],q):Array.from({length:this.shape[d]},(_,i)=>i);src.push(si[oc[p++]]);}}out[z]=this.get(...src);}return new NDArray(out,outShape,{dtype:this.dtype});} return new NDArray(this.data,shape,{dtype:this.dtype,offset:off,strides,isView:true});} /** Paired advanced indexing: each index vector selects coordinates at the same broadcast position. */ advancedIndex(indexArrays){ if(!Array.isArray(indexArrays)||!indexArrays.length||indexArrays.length>this.ndim)throw new TypeError('advancedIndex expects one or more coordinate arrays'); const vectors=indexArrays.map((v,d)=>{const a=Array.from(v);return a.map(x=>{x=Number(x);if(!Number.isInteger(x))throw new TypeError('advanced indices must be integers');if(x<0)x+=this.shape[d];if(x<0||x>=this.shape[d])throw new RangeError('advanced index out of bounds');return x;});}); const n=Math.max(...vectors.map(v=>v.length));if(vectors.some(v=>v.length!==n&&v.length!==1))throw new RangeError('advanced index arrays could not be broadcast'); const out=new Float64Array(n);for(let i=0;i<n;i++){const c=this.shape.map((_,d)=>d< vectors.length?vectors[d][vectors[d].length===1?0:i]:0);out[i]=this.get(...c);}return new NDArray(out,[n],{dtype:this.dtype}); } setAdvanced(indexArrays, values){const ix=this.advancedIndex(indexArrays);const vals=typeof values==='number'?Array(ix.size).fill(values):Array.from(values);if(vals.length!==ix.size&&vals.length!==1)throw new RangeError('values cannot be broadcast to indexed shape');const vectors=indexArrays.map(v=>Array.from(v));for(let i=0;i<ix.size;i++){const c=this.shape.map((_,d)=>d<vectors.length?Number(vectors[d][vectors[d].length===1?0:i]):0);this.set(...c,vals[vals.length===1?0:i]);}return this;} take(indices,axis=0){const a=Array.from(indices),ax=normAxis(axis,this.ndim);const outShape=[...this.shape];outShape[ax]=a.length;const out=NDArray.zeros(outShape,this.dtype);for(let i=0;i<out.size;i++){const c=coords(i,outShape),src=[...c];src[ax]=a[c[ax]];out.data[i]=this.get(...src);}return out;} astype(dtype){const C=dtypeCtor(dtype),o=new C(this.size);for(let i=0;i<this.size;i++)o[i]=this._valueAtFlat(i);return new NDArray(o,this.shape,{dtype});} map(fn){const o=new Float64Array(this.size);if(this._isContiguousC()){for(let i=0;i<this.size;i++)o[i]=fn(this.data[this.offset+i],i);}else{for(let i=0;i<this.size;i++)o[i]=fn(this._valueAtFlat(i),i);}return new NDArray(o,this.shape);} sum(axis){return reduce(this,axis,(a,b)=>a+b,0);} mean(axis){return reduce(this,axis,(a,b)=>a+b,0,true);} min(axis){return reduce(this,axis,Math.min,Infinity);} max(axis){return reduce(this,axis,Math.max,-Infinity);} std(axis,ddof=0){return Math.sqrt(var_(this,axis,ddof));} [Symbol.iterator](){return this.toArray()[Symbol.iterator]();} toNpy(){return encodeNPY(this);} static fromNpy(buffer){return decodeNPY(buffer);} } function reduce(a,axis,fn,initial,avg=false){const ax=normAxis(axis,a.ndim);if(ax===null){let v=initial;for(let i=0;i<a.size;i++)v=fn(v,a._valueAtFlat(i));return avg?v/a.size:v;}const s=a.shape.filter((_,i)=>i!==ax),out=new Float64Array(product(s));out.fill(initial);for(let i=0;i<a.size;i++){const c=coords(i,a.shape),j=(c.splice(ax,1),s.length?flatIndex(c,s):0);out[j]=fn(out[j],a._valueAtFlat(i));}if(avg)for(let i=0;i<out.length;i++)out[i]/=a.shape[ax];return s.length?new NDArray(out,s):out[0];} /** Public NumPy API: asarray.

#### `add`

Public NumPy exports: add, subtract, multiply, divide, power, maximum, minimum.

#### `exp`

Public NumPy exports: exp, log, sqrt, sin, cos, tan, abs, floor, ceil, round, negative, x.

#### `sum`

Public NumPy exports: sum, mean, std, min, max.

#### `array`

Public NumPy exports: array, zeros, ones, full, arange, linspace, eye.

#### `var_`

Public NumPy exports: var_, ddof, a, m, axis, s, i, ax, sh, o, i, c, j, mv, i.

#### `prod`

Public NumPy exports: prod, x, a, p, i.

#### `cumsum`

Public NumPy exports: cumsum, x, a, o, s, i.

#### `diff`

Public NumPy exports: diff, n, a, k, o, i, a.

#### `clip`

Public NumPy exports: clip, v.

#### `where`

Public NumPy exports: where, cc, a, b, s, o, at, pad, k, d, i, co.

#### `zerosLike`

Public NumPy exports: zerosLike, x, onesLike, x, isfinite, isnan, all, x, a, i, any, x, a, i.

#### `argmax`

Public NumPy exports: argmax, x, a, k, i, k, argmin, x, a, k, i, k.

#### `concatenate`

Public NumPy exports: quantile, a, p, i, f, percentile. / const interpolateQuantile=(values,q)=>{if(!Number.isFinite(q)||q<0||q>1)throw new RangeError('q must be in [0,1]');if(!values.length)return NaN;values.sort((u,v)=>u-v);const p=(values.length-1)*q,i=Math.floor(p),f=p-i;return values[i]*(1-f)+values[Math.min(i+1,values.length-1)]*f;}; export const quantile=(x,q)=>{const a=asarray(x),values=Array.from({length:a.size},(_,i)=>a._valueAtFlat(i));if(values.some(Number.isNaN))return NaN;return interpolateQuantile(values,q);},percentile=(x,q)=>quantile(x,q/100); export const nanquantile=(x,q)=>{const a=asarray(x),values=Array.from({length:a.size},(_,i)=>a._valueAtFlat(i)).filter(v=>!Number.isNaN(v));return interpolateQuantile(values,q);},nanmedian=x=>nanquantile(x,0.5); /** Public NumPy API: concatenate.

#### `stack`

Public NumPy exports: stack, axis, a, x, r, ax, x, s, o, i, c, j, co.

#### `vstack`

Public NumPy exports: vstack, xs, x, ndim, hstack, xs, ndim.

#### `diag`

Public NumPy API: diag.

#### `trace`

Public NumPy exports: trace, x, a, s, i.

#### `matmul`

NumPy matmul semantics for vectors, matrices and broadcasted N-D batches.

#### `dot`

Public NumPy exports: dot.

#### `einsum`

Einstein summation for explicit labels, two operands, no ellipsis.

#### `Random`

Deterministic PCG-style small PRNG; pass seed for reproducibility.

#### `random`

Public NumPy exports: random, default_rng, seed.

#### `encodeNPY`

NumPy .npy v1 little-endian serializer/parser (supported primitive dtypes).

#### `decodeNPY`

Decode NumPy .npy bytes into an NDArray.

#### `sort`

Additional NumPy-style helpers: sort, argsort, unique, squeeze, expandDims, flatten, ravel, repeat, tile, flip, roll, nonzero, countNonzero, cumprod, median, allclose, isclose, arrayEqual, outer, inner, cross.

#### `argsort`

Public NumPy API: argsort.

#### `unique`

Public NumPy API: unique. Bare call returns sorted unique values (backward compatible). With any of return_counts / return_index / return_inverse, returns `{ values, counts?, indices?, inverse? }` (intentional break when options used).

#### `convolve`

1-D discrete linear convolution (NumPy-compatible modes: full|same|valid).

#### `moving_average`

Moving average (box filter) over a 1-D sequence.

#### `squeeze`

Public NumPy API: squeeze.

#### `expandDims`

Public NumPy API: expandDims.

#### `flatten`

Public NumPy API: flatten.

#### `ravel`

Public NumPy API: ravel.

#### `repeat`

Public NumPy API: repeat.

#### `tile`

Public NumPy API: tile.

#### `flip`

Public NumPy API: flip.

#### `roll`

Public NumPy API: roll.

#### `nonzero`

Public NumPy API: nonzero.

#### `countNonzero`

Public NumPy API: countNonzero.

#### `cumprod`

Public NumPy API: cumprod.

#### `median`

Public NumPy API: median.

#### `isclose`

Compare numbers using relative and absolute tolerances.

#### `allclose`

Public NumPy API: allclose.

#### `arrayEqual`

Public NumPy API: arrayEqual.

#### `nansum`

Public NumPy API: outer. / /** NaN-aware reductions over the flattened array.

#### `inner`

Public NumPy API: inner.

#### `cross`

Public NumPy API: cross.

#### `meshgrid`

Public NumPy exports: numpy.

#### `histogram`

Histogram with typed counts buffer (faster for large inputs).

#### `bincount`

Integer bincount with typed accumulator.

#### `logspace`

log-spaced values (NumPy logspace).

#### `geomspace`

Geometric sequence from start to stop.

#### `atleast_1d`

Ensure at least 1-D / 2-D shape.

#### `broadcast_to`

Broadcast a 1-D array to a target shape (simple cases).

#### `trapz`

Trapezoidal integration (NumPy trapz / trapezoid alias).

#### `nanpercentile`

nanpercentile — percentile ignoring NaNs.

#### `searchsorted`

Binary search insertion indices into a sorted 1-D array (NumPy searchsorted). side: 'left' | 'right'

#### `digitize`

Bin data into indices given bin edges (NumPy digitize).

#### `argwhere`

Indices where condition is nonzero (flattened).

#### `full_like`

full_like — new array with same shape filled with fill_value.

#### `polyfit`

Least-squares polynomial fit of degree `deg`. Returns coefficients highest-power first (NumPy style).

#### `polyval`

Evaluate polynomial (highest-power first coeffs) at x.

#### `cov`

Sample covariance matrix (columns are variables). rowvar=true means rows are variables.

#### `nan_to_num`

Replace NaN/Inf with numbers (NumPy nan_to_num).

#### `isin`

Element-wise membership test.

#### `vectorize`

Minimal vectorize: wraps a scalar function for elementwise array mapping.

#### `corrcoef`

Pearson correlation coefficient matrix (rowvar=true: rows are variables).

#### `average`

Weighted average.

#### `ptp`

Peak-to-peak (max - min).

#### `lexsort`

Lexicographic argsort of multiple keys (last key is primary, like NumPy). Keys are 1-D sequences of equal length.

#### `linalg`

Element-wise ufuncs */ function _ufunc1(name, fn) { return function ufunc(x) { const a = asarray(x); const out = new Float64Array(a.size); for (let i = 0; i < a.size; i++) out[i] = fn(Number(a._valueAtFlat(i))); return asarray(Array.from(out), "float64").reshape(a.shape); }; } function _ufunc2(name, fn) { return function ufunc(x, y) { const a = asarray(x), b = asarray(y); const n = Math.max(a.size, b.size); // equal-size or scalar broadcast const out = new Float64Array(a.size); const bScalar = b.size === 1; if (!bScalar && b.size !== a.size) throw new RangeError(name + ": shape mismatch"); for (let i = 0; i < a.size; i++) { out[i] = fn(Number(a._valueAtFlat(i)), Number(b._valueAtFlat(bScalar ? 0 : i))); } return asarray(Array.from(out), "float64").reshape(a.shape); }; } export const log2 = _ufunc1("log2", Math.log2); export const log10 = _ufunc1("log10", Math.log10); export const log1p = _ufunc1("log1p", Math.log1p); export const expm1 = _ufunc1("expm1", Math.expm1); export const reciprocal = _ufunc1("reciprocal", (x) => 1 / x); export const cbrt = _ufunc1("cbrt", Math.cbrt); export const degrees = _ufunc1("degrees", (x) => (x * 180) / Math.PI); export const radians = _ufunc1("radians", (x) => (x * Math.PI) / 180); export const arcsin = _ufunc1("arcsin", Math.asin); export const arccos = _ufunc1("arccos", Math.acos); export const arctan = _ufunc1("arctan", Math.atan); export const sinh = _ufunc1("sinh", Math.sinh); export const cosh = _ufunc1("cosh", Math.cosh); export const tanh = _ufunc1("tanh", Math.tanh); export const arcsinh = _ufunc1("arcsinh", Math.asinh); export const arccosh = _ufunc1("arccosh", Math.acosh); export const arctanh = _ufunc1("arctanh", Math.atanh); export const arctan2 = _ufunc2("arctan2", Math.atan2); export const floor_divide = _ufunc2("floor_divide", (x, y) => Math.floor(x / y)); export const mod = _ufunc2("mod", (x, y) => ((x % y) + y) % y); export const remainder = mod; export const fmod = _ufunc2("fmod", (x, y) => x % y); export const hypot = _ufunc2("hypot", Math.hypot); export const maximum_ufunc = _ufunc2("maximum", Math.max); export const minimum_ufunc = _ufunc2("minimum", Math.min); export const equal = _ufunc2("equal", (x, y) => (x === y ? 1 : 0)); export const not_equal = _ufunc2("not_equal", (x, y) => (x !== y ? 1 : 0)); export const greater = _ufunc2("greater", (x, y) => (x > y ? 1 : 0)); export const greater_equal = _ufunc2("greater_equal", (x, y) => (x >= y ? 1 : 0)); export const less = _ufunc2("less", (x, y) => (x < y ? 1 : 0)); export const less_equal = _ufunc2("less_equal", (x, y) => (x <= y ? 1 : 0)); export const logical_and = _ufunc2("logical_and", (x, y) => (x && y ? 1 : 0)); export const logical_or = _ufunc2("logical_or", (x, y) => (x || y ? 1 : 0)); export const logical_xor = _ufunc2("logical_xor", (x, y) => ((!!x) !== (!!y) ? 1 : 0)); export const logical_not = _ufunc1("logical_not", (x) => (x ? 0 : 1)); export function heaviside(x1, x2 = 0.5) { const a = asarray(x1); const out = new Float64Array(a.size); for (let i = 0; i < a.size; i++) { const v = Number(a._valueAtFlat(i)); out[i] = v < 0 ? 0 : v === 0 ? x2 : 1; } return asarray(Array.from(out)).reshape(a.shape); } export function nanprod(a) { const x = asarray(a); let p = 1; for (let i = 0; i < x.size; i++) { const v = Number(x._valueAtFlat(i)); if (Number.isFinite(v)) p *= v; } return p; } export function nanvar(a, ddof = 0) { const x = asarray(a); const vals = []; for (let i = 0; i < x.size; i++) { const v = Number(x._valueAtFlat(i)); if (Number.isFinite(v)) vals.push(v); } if (vals.length <= ddof) return NaN; const m = vals.reduce((s, v) => s + v, 0) / vals.length; return vals.reduce((s, v) => s + (v - m) ** 2, 0) / (vals.length - ddof); } export function column_stack(tup) { const cols = tup.map((t) => { const a = asarray(t); return a.ndim === 1 ? a.reshape([a.size, 1]) : a; }); return concatenate(cols, 1); } export function row_stack(tup) { return vstack(tup); } export function dstack(tup) { // stack along third axis — promote 1d/2d const arrs = tup.map((t) => { let a = asarray(t); if (a.ndim === 1) a = a.reshape([1, a.size, 1]); else if (a.ndim === 2) a = a.reshape([a.shape[0], a.shape[1], 1]); return a; }); return concatenate(arrs, 2); } export function array_split(ary, indices_or_sections, axis = 0) { const a = asarray(ary); if (a.ndim !== 1 && axis !== 0) { // only axis 0 / 1d supported fully } const data = a.ndim === 1 ? a.toArray() : a.toArray(); const n = data.length; let sections; if (typeof indices_or_sections === "number") { const k = indices_or_sections | 0; const size = Math.floor(n / k); const rem = n % k; sections = []; let start = 0; for (let i = 0; i < k; i++) { const len = size + (i < rem ? 1 : 0); sections.push(asarray(data.slice(start, start + len))); start += len; } return sections; } const idx = [0, ...indices_or_sections, n]; const out = []; for (let i = 0; i < idx.length - 1; i++) out.push(asarray(data.slice(idx[i], idx[i + 1]))); return out; } export function hsplit(ary, indices_or_sections) { const a = asarray(ary); if (a.ndim === 1) return array_split(a, indices_or_sections, 0); // split columns const rows = a.toArray(); const cols = rows[0].length; let cuts; if (typeof indices_or_sections === "number") { const k = indices_or_sections | 0; if (cols % k) throw new RangeError("hsplit: does not divide evenly"); const w = cols / k; cuts = Array.from({ length: k }, (_, i) => i * w); cuts.push(cols); } else { cuts = [0, ...indices_or_sections, cols]; } const parts = []; for (let p = 0; p < cuts.length - 1; p++) { parts.push(asarray(rows.map((r) => r.slice(cuts[p], cuts[p + 1])))); } return parts; } export function vsplit(ary, indices_or_sections) { return array_split(asarray(ary), indices_or_sections, 0); } /** Minimal numpy.linalg

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
