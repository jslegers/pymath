# pandas-inspired DataFrame API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/dataframe.js`.

Series, DataFrame, groupby, merge, CSV, rolling/ewm, get_dummies, cut/qcut, crosstab.

## Module `src/science/dataframe.js`

Columnar, pandas-inspired Series/DataFrame. Values remain JS-native (including Date/null).

### Exports

- `Categorical`
- `DataFrame`
- `MultiIndex`
- `Series`
- `concat`
- `crosstab`
- `cut`
- `from_dict`
- `from_records`
- `get_dummies`
- `merge`
- `mergeAsOf`
- `pandas`
- `qcut`
- `readCSV`

### Documented symbols (from JSDoc)

#### `Series`

Columnar, pandas-inspired Series/DataFrame. Values remain JS-native (including Date/null). */ const missing=v=>v===null||v===undefined||(typeof v==='number'&&Number.isNaN(v)); const keyOf=v=>v instanceof Date?`date:${v.getTime()}`:`${typeof v}:${JSON.stringify(v)}`; const recordsOf=data=>{if(data instanceof DataFrame)return data.toRecords();if(Array.isArray(data))return data.map((r)=>Array.isArray(r)?r:(r&&typeof r==='object'?r:{value:r}));if(data&&typeof data==='object'){const keys=Object.keys(data),n=Math.max(0,...keys.map(k=>data[k]?.length??0));return Array.from({length:n},(_,i)=>Object.fromEntries(keys.map(k=>[k,data[k]?.[i]])));}throw new TypeError('DataFrame expects records or column data');}; const csvParse=(text,delimiter=',')=>{const rows=[];let row=[],v='',q=false;for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'&&q&&text[i+1]==='"'){v+='"';i++;}else if(c==='"')q=!q;else if(c===delimiter&&!q){row.push(v);v='';}else if((c==='\n'||c==='\r')&&!q){if(c==='\r'&&text[i+1]==='\n')i++;row.push(v);rows.push(row);row=[];v='';}else v+=c;}if(v.length||row.length){row.push(v);rows.push(row);}return rows;}; const coerce=s=>s===''?null:(s!==undefined&&String(s).trim()!==''&&Number.isFinite(Number(s))?Number(s):s); const isSharedStorageLike = v => v && typeof v === 'object' && v.data && ArrayBuffer.isView(v.data) && typeof v.dtype === 'string'; const hasActiveNullMask = m => { if (!m) return false; if (Array.isArray(m)) return m.some(Boolean); if (ArrayBuffer.isView(m)) { for (let i = 0; i < m.length; i++) if (m[i]) return true; return false; } return Boolean(m); }; /** One-dimensional labeled data structure.

#### `DataFrame`

pandas-style alias returning a Series of counts sorted descending. */ value_counts({normalize=false,sort=true,ascending=false,dropna=true}={}){ const m=new Map(); for(let i=0;i<this.values.length;i++){ if(this._isMissingAt(i)){ if(!dropna){const k=null;m.set(k,(m.get(k)||0)+1);} continue; } const v=this.values[i]; m.set(v,(m.get(v)||0)+1); } let entries=[...m.entries()]; if(sort) entries.sort((a,b)=>ascending?a[1]-b[1]:b[1]-a[1]); const total=dropna?this.values.reduce((c,_,i)=>c+(this._isMissingAt(i)?0:1),0):this.length; const idx=entries.map(e=>e[0]); const vals=entries.map(e=>normalize&&total?e[1]/total:e[1]); return new Series(vals,{index:idx,name:this.name}); } nunique(){return this.unique().length;} pct_change(periods=1){ const p=Math.max(1,periods|0); const out=this.values.map((v,i)=>{ if(i<p||this._isMissingAt(i)||this._isMissingAt(i-p)) return null; const prev=Number(this.values[i-p]); if(!prev) return null; return (Number(v)-prev)/prev; }); return new Series(out,{index:this.index,name:this.name}); } nlargest(n=5){ const k=Math.max(0,n|0); const ix=this.values.map((v,i)=>i).filter(i=>!this._isMissingAt(i)) .sort((a,b)=>Number(this.values[b])-Number(this.values[a])); const take=ix.slice(0,k); return new Series(take.map(i=>this.values[i]),{index:take.map(i=>this.index[i]),name:this.name}); } nsmallest(n=5){ const k=Math.max(0,n|0); const ix=this.values.map((v,i)=>i).filter(i=>!this._isMissingAt(i)) .sort((a,b)=>Number(this.values[a])-Number(this.values[b])); const take=ix.slice(0,k); return new Series(take.map(i=>this.values[i]),{index:take.map(i=>this.index[i]),name:this.name}); } clip({lower=-Infinity,upper=Infinity}={}){return new Series(this.values.map((v,i)=>{if(this._isMissingAt(i))return null;const x=Number(v);return Math.min(upper,Math.max(lower,x));}),{name:this.name,index:this.index});} isin(values){const set=new Set(Array.from(values));return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:set.has(v)),{name:this.name,index:this.index});} between(left,right,{inclusive='both'}={}){return new Series(this.values.map((v,i)=>{if(this._isMissingAt(i))return null;const x=Number(v);if(inclusive==='both')return x>=left&&x<=right;if(inclusive==='neither')return x>left&&x<right;if(inclusive==='left')return x>=left&&x<right;return x>left&&x<=right;}),{name:this.name,index:this.index});} astype(dtype){const conv=dtype==='string'||dtype==='str'?(v)=>v==null?null:String(v):dtype==='bool'||dtype==='boolean'?(v)=>v==null?null:Boolean(v):(v)=>v==null?null:Number(v);return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:conv(v)),{name:this.name,index:this.index});} copy(){return new Series(this.values.slice(),{name:this.name,index:[...this.index],nullMask:this.nullMask?Uint8Array.from(this.nullMask):null});} equals(other){if(!(other instanceof Series)||other.length!==this.length)return false;for(let i=0;i<this.length;i++){const a=this._isMissingAt(i)?null:this.values[i];const b=other._isMissingAt(i)?null:other.values[i];if(a!==b&&!(Number.isNaN(a)&&Number.isNaN(b)))return false;}return true;} apply(fn){return this.map(fn);} interpolate({method='linear',limit=null}={}){if(method!=='linear')throw new TypeError('only linear interpolate supported');const out=this.values.slice();const n=out.length;let i=0;while(i<n){if(!this._isMissingAt(i)&&Number.isFinite(Number(out[i]))){i++;continue;}const start=i-1;let j=i;while(j<n&&(this._isMissingAt(j)||!Number.isFinite(Number(out[j]))))j++;if(start<0||j>=n){i=j;continue;}const left=Number(out[start]),right=Number(out[j]);const gap=j-start;let filled=0;for(let k=start+1;k<j;k++){if(limit!=null&&filled>=limit)break;out[k]=left+(right-left)*((k-start)/gap);filled++;}i=j;}return new Series(out,{name:this.name,index:this.index});} mode(){const freq=new Map();for(let i=0;i<this.length;i++){if(this._isMissingAt(i))continue;const v=this.values[i];freq.set(v,(freq.get(v)||0)+1);}let best=[],bc=0;for(const [v,c] of freq){if(c>bc){best=[v];bc=c;}else if(c===bc)best.push(v);}return new Series(best,{name:this.name});} idxmin(){let best=null,bv=Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))continue;const v=Number(this.values[i]);if(v<bv){bv=v;best=this.index[i];}}return best;} idxmax(){let best=null,bv=-Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))continue;const v=Number(this.values[i]);if(v>bv){bv=v;best=this.index[i];}}return best;} cumprod(){const out=[];let p=1,started=false;for(let i=0;i<this.length;i++){if(this._isMissingAt(i)){out.push(null);}else{p=started?p*Number(this.values[i]):Number(this.values[i]);started=true;out.push(p);}}return new Series(out,{name:this.name,index:this.index});} cummin(){const out=[];let m=Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))out.push(null);else{m=Math.min(m,Number(this.values[i]));out.push(m);}}return new Series(out,{name:this.name,index:this.index});} cummax(){const out=[];let m=-Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))out.push(null);else{m=Math.max(m,Number(this.values[i]));out.push(m);}}return new Series(out,{name:this.name,index:this.index});} round(decimals=0){const f=10**decimals;return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:Math.round(Number(v)*f)/f),{name:this.name,index:this.index});} where(cond,other=null){const c=cond instanceof Series?cond.values:Array.from(cond,Boolean);return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:(c[i]?v:other)),{name:this.name,index:this.index});} mask(cond,other=null){const c=cond instanceof Series?cond.values:Array.from(cond,Boolean);return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:(c[i]?other:v)),{name:this.name,index:this.index});} to_numpy(){return Float64Array.from(this.values.map((v,i)=>this._isMissingAt(i)?NaN:Number(v)));} to_dict(){const o={};for(let i=0;i<this.length;i++)o[this.index[i]]=this._isMissingAt(i)?null:this.values[i];return o;} expanding({min_periods=1}={}){const self=this;return{mean(){const out=[];let s=0,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){s+=Number(self.values[i]);c++;}out.push(c>=min_periods?s/c:null);}return new Series(out,{name:self.name,index:self.index});},sum(){const out=[];let s=0,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){s+=Number(self.values[i]);c++;}out.push(c>=min_periods?s:null);}return new Series(out,{name:self.name,index:self.index});},min(){const out=[];let m=Infinity,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){m=Math.min(m,Number(self.values[i]));c++;}out.push(c>=min_periods?m:null);}return new Series(out,{name:self.name,index:self.index});},max(){const out=[];let m=-Infinity,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){m=Math.max(m,Number(self.values[i]));c++;}out.push(c>=min_periods?m:null);}return new Series(out,{name:self.name,index:self.index});}};} ewm({alpha=null,span=null,adjust=true}={}){ let a=alpha; if(a==null&&span!=null) a=2/(span+1); if(a==null) a=0.5; const out=new Array(this.length); if(adjust){ let num=0,den=0; for(let i=0;i<this.length;i++){ if(this._isMissingAt(i)){out[i]=null;continue;} const v=Number(this.values[i]); num=v+(1-a)*num; den=1+(1-a)*den; out[i]=num/den; } } else { let prev=null; for(let i=0;i<this.length;i++){ if(this._isMissingAt(i)){out[i]=null;continue;} const v=Number(this.values[i]); prev=prev==null?v:a*v+(1-a)*prev; out[i]=prev; } } return new Series(out,{index:this.index,name:this.name}); } sortValues(ascending=true){const ix=this.values.map((v,i)=>i).sort((a,b)=>{const x=this.values[a],y=this.values[b];if(missing(x))return 1;if(missing(y))return -1;return (x>y?1:x<y?-1:0)*(ascending?1:-1);});return new Series(ix.map(i=>this.values[i]),{name:this.name,index:ix.map(i=>this.index[i])});}pctChange(periods=1){if(!Number.isInteger(periods)||periods<1)throw new RangeError('periods must be a positive integer');return new Series(this.values.map((v,i)=>{const j=i-periods;if(j<0||this._isMissingAt(i)||this._isMissingAt(j))return null;const prev=Number(this.values[j]);return prev===0?NaN:(Number(v)-prev)/prev;}),{name:this.name,index:this.index});} shift(periods=1,fillValue=null){if(!Number.isInteger(periods))throw new TypeError('periods must be an integer');return new Series(this.values.map((_,i)=>{const j=i-periods;return j<0||j>=this.length?fillValue:this.values[j];}),{name:this.name,index:this.index});} diff(periods=1){if(!Number.isInteger(periods)||periods<1)throw new RangeError('periods must be a positive integer');return new Series(this.values.map((v,i)=>i<periods||this._isMissingAt(i)||this._isMissingAt(i-periods)?null:Number(v)-Number(this.values[i-periods])),{name:this.name,index:this.index});} quantile(q=0.5){if(!Number.isFinite(q)||q<0||q>1)throw new RangeError('q must be between 0 and 1');const a=this.values.filter((v,i)=>!this._isMissingAt(i)&&Number.isFinite(Number(v))).map(Number).sort((x,y)=>x-y);if(!a.length)return NaN;const z=(a.length-1)*q,i=Math.floor(z);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(z-i);} median(){return this.quantile(0.5);} rank({method='average',ascending=true,naOption='keep'}={}){if(!['average','min','max','first','dense'].includes(method))throw new TypeError('unsupported rank method');const valid=this.values.map((v,i)=>({v:Number(v),i})).filter(x=>!this._isMissingAt(x.i)&&Number.isFinite(x.v)).sort((a,b)=>(a.v-b.v)*(ascending?1:-1)||a.i-b.i);const out=Array(this.length).fill(naOption==='top'?1:naOption==='bottom'?this.length:NaN);let dense=0;for(let i=0;i<valid.length;){let j=i+1;while(j<valid.length&&valid[j].v===valid[i].v)j++;dense++;for(let k=i;k<j;k++)out[valid[k].i]=method==='min'?i+1:method==='max'?j:method==='first'?k+1:method==='dense'?dense:(i+1+j)/2;i=j;}return new Series(out,{name:this.name,index:this.index});} rolling(window,options={}){return new Rolling(this,window,options);} [Symbol.iterator](){return this.values[Symbol.iterator]();} } class DateTimeAccessor{constructor(series){this.s=series;} _part(name){return new Series(this.s.values.map(v=>{const d=v instanceof Date?v:new Date(v);return Number.isNaN(d.getTime())?NaN:d[`get${name}`]();}),{name:this.s.name,index:this.s.index});}get year(){return this._part('FullYear');}get month(){return this._part('Month').map(x=>x+1);}get day(){return this._part('Date');}get hour(){return this._part('Hours');}get minute(){return this._part('Minutes');}get weekday(){return this._part('Day');}toDate(){return new Series(this.s.values.map(v=>v instanceof Date?v:new Date(v)),{name:this.s.name,index:this.s.index});}floor(rule){const ms=ruleMs(rule);return new Series(this.s.values.map(v=>{const t=new Date(v).getTime();return Number.isFinite(t)?new Date(Math.floor(t/ms)*ms):null;}),{name:this.s.name,index:this.s.index});}} class Rolling{constructor(series,window,{minPeriods=window,center=false}={}){if(!Number.isInteger(window)||window<1)throw new RangeError('window must be positive');this.s=series;this.w=window;this.min=minPeriods;this.center=center;} _calc(fn){const out=this.s.values.map((_,i)=>{const left=this.center?Math.max(0,i-Math.floor((this.w-1)/2)):Math.max(0,i-this.w+1),right=this.center?Math.min(this.s.length,i+Math.ceil(this.w/2)):i+1,a=this.s.values.slice(left,right).filter(v=>!missing(v)).map(Number);return a.length<this.min?NaN:fn(a);});return new Series(out,{index:this.s.index,name:this.s.name});}sum(){return this._calc(a=>a.reduce((x,y)=>x+y,0));}mean(){return this._calc(a=>a.reduce((x,y)=>x+y,0)/a.length);}min(){return this._calc(a=>Math.min(...a));}max(){return this._calc(a=>Math.max(...a));}std(){return this._calc(a=>{const m=a.reduce((x,y)=>x+y,0)/a.length;return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/a.length);});}} /** Column-oriented tabular data structure.

#### `Categorical`

Dictionary-encoded categorical values with stable integer codes.

#### `MultiIndex`

Hierarchical index metadata with tuple lookup helpers.

#### `readCSV`

Parse CSV text into a DataFrame.

#### `merge`

SQL/pandas-style equi-join. Supports multi-key joins, suffixes, left/right/inner/outer/cross.

#### `mergeAsOf`

Sorted as-of join: backward (default), forward, or nearest match.

#### `from_records`

Public pandas exports: pandas. / /** Simple crosstab of two sequences (pandas-like). */ /** One-hot encode a Series or array-like column.

#### `cut`

Bin values into discrete intervals.

## Import

```js
import { /* symbols above */ } from 'pymath';
// or package subpath — see main README import map
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
