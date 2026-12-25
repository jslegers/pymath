/** Columnar, pandas-inspired Series/DataFrame. Values remain JS-native (including Date/null). */
const missing=v=>v===null||v===undefined||(typeof v==='number'&&Number.isNaN(v));
const keyOf=v=>v instanceof Date?`date:${v.getTime()}`:`${typeof v}:${JSON.stringify(v)}`;
const recordsOf=data=>{if(data instanceof DataFrame)return data.toRecords();if(Array.isArray(data))return data.map((r)=>Array.isArray(r)?r:(r&&typeof r==='object'?r:{value:r}));if(data&&typeof data==='object'){const keys=Object.keys(data),n=Math.max(0,...keys.map(k=>data[k]?.length??0));return Array.from({length:n},(_,i)=>Object.fromEntries(keys.map(k=>[k,data[k]?.[i]])));}throw new TypeError('DataFrame expects records or column data');};
const csvParse=(text,delimiter=',')=>{const rows=[];let row=[],v='',q=false;for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'&&q&&text[i+1]==='"'){v+='"';i++;}else if(c==='"')q=!q;else if(c===delimiter&&!q){row.push(v);v='';}else if((c==='\n'||c==='\r')&&!q){if(c==='\r'&&text[i+1]==='\n')i++;row.push(v);rows.push(row);row=[];v='';}else v+=c;}if(v.length||row.length){row.push(v);rows.push(row);}return rows;};
const coerce=s=>s===''?null:(s!==undefined&&String(s).trim()!==''&&Number.isFinite(Number(s))?Number(s):s);
const isSharedStorageLike = v => v && typeof v === 'object' && v.data && ArrayBuffer.isView(v.data) && typeof v.dtype === 'string';
const hasActiveNullMask = m => { if (!m) return false; if (Array.isArray(m)) return m.some(Boolean); if (ArrayBuffer.isView(m)) { for (let i = 0; i < m.length; i++) if (m[i]) return true; return false; } return Boolean(m); };
/**
 * One-dimensional labeled data structure.
 * @public
 */
export class Series {
 constructor(values=[],options={}){const shared=isSharedStorageLike(values)?values:null;const rawMask=options.nullMask??shared?.nullMask??null;this.nullMask=rawMask?Uint8Array.from(rawMask,(v)=>v?1:0):null;const adoptZeroCopy=Boolean(shared)&&!hasActiveNullMask(this.nullMask);this.values=adoptZeroCopy?(typeof shared.toArray==='function'&&shared.dtype==='bool'?shared.toArray():shared.data):Array.from(values);this.storage=adoptZeroCopy?shared:null;this.name=options.name??null;this.index=options.index?[...options.index]:Array.from({length:this.values.length},(_,i)=>i);if(this.index.length!==this.values.length)throw new RangeError('index length mismatch');}
 get length(){return this.values.length;}get size(){return this.length;}get dt(){return new DateTimeAccessor(this);}at(i){return this.values[i<0?this.length+i:i];} _isMissingAt(i){return Boolean(this.nullMask&&this.nullMask[i])||missing(this.values[i]);}
 toArray(){return this.values.map((v,i)=>this._isMissingAt(i)?null:v);}tolist(){return this.toArray();}toJSON(){return this.toArray();}
 map(fn){return new Series(this.values.map((v,i)=>fn(v,this.index[i])),{name:this.name,index:this.index});}filter(fn){const ix=this.values.map((v,i)=>fn(v,this.index[i])?i:-1).filter(i=>i>=0);return new Series(ix.map(i=>this.values[i]),{name:this.name,index:ix.map(i=>this.index[i])});}
 sum(){let s=0;for(let i=0;i<this.values.length;i++)if(!this._isMissingAt(i))s+=Number(this.values[i])||0;return s;}mean(){let s=0,c=0;for(let i=0;i<this.values.length;i++){if(this._isMissingAt(i))continue;const n=Number(this.values[i]);if(Number.isFinite(n)){s+=n;c++;}}return c?s/c:NaN;}min(){let best;for(let i=0;i<this.values.length;i++){if(this._isMissingAt(i))continue;const v=this.values[i];if(best===undefined||v<best)best=v;}return best;}max(){let best;for(let i=0;i<this.values.length;i++){if(this._isMissingAt(i))continue;const v=this.values[i];if(best===undefined||v>best)best=v;}return best;}count(){let c=0;for(let i=0;i<this.values.length;i++)if(!this._isMissingAt(i))c++;return c;}isna(){return new Series(this.values.map((v,i)=>this._isMissingAt(i)),{name:this.name,index:this.index});}notna(){return new Series(this.values.map((v,i)=>!this._isMissingAt(i)),{name:this.name,index:this.index});}fillna(value){return new Series(this.values.map((v,i)=>this._isMissingAt(i)?(typeof value==='function'?value():value):v),{name:this.name,index:this.index});}dropna(){return this.filter(v=>!missing(v));}unique(){const m=new Map();for(let i=0;i<this.values.length;i++)if(!this._isMissingAt(i))m.set(keyOf(this.values[i]),this.values[i]);return [...m.values()];}valueCounts(){const m=new Map();for(let i=0;i<this.values.length;i++)if(!this._isMissingAt(i)){const v=this.values[i];m.set(v,(m.get(v)||0)+1);}return m;}
 /** pandas-style alias returning a Series of counts sorted descending. */
 value_counts({normalize=false,sort=true,ascending=false,dropna=true}={}){
  const m=new Map();
  for(let i=0;i<this.values.length;i++){
    if(this._isMissingAt(i)){ if(!dropna){const k=null;m.set(k,(m.get(k)||0)+1);} continue; }
    const v=this.values[i]; m.set(v,(m.get(v)||0)+1);
  }
  let entries=[...m.entries()];
  if(sort) entries.sort((a,b)=>ascending?a[1]-b[1]:b[1]-a[1]);
  const total=dropna?this.values.reduce((c,_,i)=>c+(this._isMissingAt(i)?0:1),0):this.length;
  const idx=entries.map(e=>e[0]);
  const vals=entries.map(e=>normalize&&total?e[1]/total:e[1]);
  return new Series(vals,{index:idx,name:this.name});
 }
 nunique(){return this.unique().length;}
 pct_change(periods=1){
  const p=Math.max(1,periods|0);
  const out=this.values.map((v,i)=>{
    if(i<p||this._isMissingAt(i)||this._isMissingAt(i-p)) return null;
    const prev=Number(this.values[i-p]); if(!prev) return null;
    return (Number(v)-prev)/prev;
  });
  return new Series(out,{index:this.index,name:this.name});
 }
 nlargest(n=5){
  const k=Math.max(0,n|0);
  const ix=this.values.map((v,i)=>i).filter(i=>!this._isMissingAt(i))
    .sort((a,b)=>Number(this.values[b])-Number(this.values[a]));
  const take=ix.slice(0,k);
  return new Series(take.map(i=>this.values[i]),{index:take.map(i=>this.index[i]),name:this.name});
 }
 nsmallest(n=5){
  const k=Math.max(0,n|0);
  const ix=this.values.map((v,i)=>i).filter(i=>!this._isMissingAt(i))
    .sort((a,b)=>Number(this.values[a])-Number(this.values[b]));
  const take=ix.slice(0,k);
  return new Series(take.map(i=>this.values[i]),{index:take.map(i=>this.index[i]),name:this.name});
 }
 clip({lower=-Infinity,upper=Infinity}={}){return new Series(this.values.map((v,i)=>{if(this._isMissingAt(i))return null;const x=Number(v);return Math.min(upper,Math.max(lower,x));}),{name:this.name,index:this.index});}

 isin(values){const set=new Set(Array.from(values));return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:set.has(v)),{name:this.name,index:this.index});}
 between(left,right,{inclusive='both'}={}){return new Series(this.values.map((v,i)=>{if(this._isMissingAt(i))return null;const x=Number(v);if(inclusive==='both')return x>=left&&x<=right;if(inclusive==='neither')return x>left&&x<right;if(inclusive==='left')return x>=left&&x<right;return x>left&&x<=right;}),{name:this.name,index:this.index});}
 astype(dtype){const conv=dtype==='string'||dtype==='str'?(v)=>v==null?null:String(v):dtype==='bool'||dtype==='boolean'?(v)=>v==null?null:Boolean(v):(v)=>v==null?null:Number(v);return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:conv(v)),{name:this.name,index:this.index});}
 copy(){return new Series(this.values.slice(),{name:this.name,index:[...this.index],nullMask:this.nullMask?Uint8Array.from(this.nullMask):null});}
 equals(other){if(!(other instanceof Series)||other.length!==this.length)return false;for(let i=0;i<this.length;i++){const a=this._isMissingAt(i)?null:this.values[i];const b=other._isMissingAt(i)?null:other.values[i];if(a!==b&&!(Number.isNaN(a)&&Number.isNaN(b)))return false;}return true;}
 apply(fn){return this.map(fn);}
 interpolate({method='linear',limit=null}={}){if(method!=='linear')throw new TypeError('only linear interpolate supported');const out=this.values.slice();const n=out.length;let i=0;while(i<n){if(!this._isMissingAt(i)&&Number.isFinite(Number(out[i]))){i++;continue;}const start=i-1;let j=i;while(j<n&&(this._isMissingAt(j)||!Number.isFinite(Number(out[j]))))j++;if(start<0||j>=n){i=j;continue;}const left=Number(out[start]),right=Number(out[j]);const gap=j-start;let filled=0;for(let k=start+1;k<j;k++){if(limit!=null&&filled>=limit)break;out[k]=left+(right-left)*((k-start)/gap);filled++;}i=j;}return new Series(out,{name:this.name,index:this.index});}
 
 mode(){const freq=new Map();for(let i=0;i<this.length;i++){if(this._isMissingAt(i))continue;const v=this.values[i];freq.set(v,(freq.get(v)||0)+1);}let best=[],bc=0;for(const [v,c] of freq){if(c>bc){best=[v];bc=c;}else if(c===bc)best.push(v);}return new Series(best,{name:this.name});}
 idxmin(){let best=null,bv=Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))continue;const v=Number(this.values[i]);if(v<bv){bv=v;best=this.index[i];}}return best;}
 idxmax(){let best=null,bv=-Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))continue;const v=Number(this.values[i]);if(v>bv){bv=v;best=this.index[i];}}return best;}
 cumprod(){const out=[];let p=1,started=false;for(let i=0;i<this.length;i++){if(this._isMissingAt(i)){out.push(null);}else{p=started?p*Number(this.values[i]):Number(this.values[i]);started=true;out.push(p);}}return new Series(out,{name:this.name,index:this.index});}
 cummin(){const out=[];let m=Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))out.push(null);else{m=Math.min(m,Number(this.values[i]));out.push(m);}}return new Series(out,{name:this.name,index:this.index});}
 cummax(){const out=[];let m=-Infinity;for(let i=0;i<this.length;i++){if(this._isMissingAt(i))out.push(null);else{m=Math.max(m,Number(this.values[i]));out.push(m);}}return new Series(out,{name:this.name,index:this.index});}
 round(decimals=0){const f=10**decimals;return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:Math.round(Number(v)*f)/f),{name:this.name,index:this.index});}
 where(cond,other=null){const c=cond instanceof Series?cond.values:Array.from(cond,Boolean);return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:(c[i]?v:other)),{name:this.name,index:this.index});}
 mask(cond,other=null){const c=cond instanceof Series?cond.values:Array.from(cond,Boolean);return new Series(this.values.map((v,i)=>this._isMissingAt(i)?null:(c[i]?other:v)),{name:this.name,index:this.index});}
 to_numpy(){return Float64Array.from(this.values.map((v,i)=>this._isMissingAt(i)?NaN:Number(v)));}
 to_dict(){const o={};for(let i=0;i<this.length;i++)o[this.index[i]]=this._isMissingAt(i)?null:this.values[i];return o;}
expanding({min_periods=1}={}){const self=this;return{mean(){const out=[];let s=0,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){s+=Number(self.values[i]);c++;}out.push(c>=min_periods?s/c:null);}return new Series(out,{name:self.name,index:self.index});},sum(){const out=[];let s=0,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){s+=Number(self.values[i]);c++;}out.push(c>=min_periods?s:null);}return new Series(out,{name:self.name,index:self.index});},min(){const out=[];let m=Infinity,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){m=Math.min(m,Number(self.values[i]));c++;}out.push(c>=min_periods?m:null);}return new Series(out,{name:self.name,index:self.index});},max(){const out=[];let m=-Infinity,c=0;for(let i=0;i<self.length;i++){if(!self._isMissingAt(i)){m=Math.max(m,Number(self.values[i]));c++;}out.push(c>=min_periods?m:null);}return new Series(out,{name:self.name,index:self.index});}};}
 ewm({alpha=null,span=null,adjust=true}={}){
  let a=alpha;
  if(a==null&&span!=null) a=2/(span+1);
  if(a==null) a=0.5;
  const out=new Array(this.length);
  if(adjust){
    let num=0,den=0;
    for(let i=0;i<this.length;i++){
      if(this._isMissingAt(i)){out[i]=null;continue;}
      const v=Number(this.values[i]);
      num=v+(1-a)*num; den=1+(1-a)*den; out[i]=num/den;
    }
  } else {
    let prev=null;
    for(let i=0;i<this.length;i++){
      if(this._isMissingAt(i)){out[i]=null;continue;}
      const v=Number(this.values[i]);
      prev=prev==null?v:a*v+(1-a)*prev; out[i]=prev;
    }
  }
  return new Series(out,{index:this.index,name:this.name});
 }
sortValues(ascending=true){const ix=this.values.map((v,i)=>i).sort((a,b)=>{const x=this.values[a],y=this.values[b];if(missing(x))return 1;if(missing(y))return -1;return (x>y?1:x<y?-1:0)*(ascending?1:-1);});return new Series(ix.map(i=>this.values[i]),{name:this.name,index:ix.map(i=>this.index[i])});}pctChange(periods=1){if(!Number.isInteger(periods)||periods<1)throw new RangeError('periods must be a positive integer');return new Series(this.values.map((v,i)=>{const j=i-periods;if(j<0||this._isMissingAt(i)||this._isMissingAt(j))return null;const prev=Number(this.values[j]);return prev===0?NaN:(Number(v)-prev)/prev;}),{name:this.name,index:this.index});}
 shift(periods=1,fillValue=null){if(!Number.isInteger(periods))throw new TypeError('periods must be an integer');return new Series(this.values.map((_,i)=>{const j=i-periods;return j<0||j>=this.length?fillValue:this.values[j];}),{name:this.name,index:this.index});}
 diff(periods=1){if(!Number.isInteger(periods)||periods<1)throw new RangeError('periods must be a positive integer');return new Series(this.values.map((v,i)=>i<periods||this._isMissingAt(i)||this._isMissingAt(i-periods)?null:Number(v)-Number(this.values[i-periods])),{name:this.name,index:this.index});}
 quantile(q=0.5){if(!Number.isFinite(q)||q<0||q>1)throw new RangeError('q must be between 0 and 1');const a=this.values.filter((v,i)=>!this._isMissingAt(i)&&Number.isFinite(Number(v))).map(Number).sort((x,y)=>x-y);if(!a.length)return NaN;const z=(a.length-1)*q,i=Math.floor(z);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(z-i);}
 median(){return this.quantile(0.5);}
 rank({method='average',ascending=true,naOption='keep'}={}){if(!['average','min','max','first','dense'].includes(method))throw new TypeError('unsupported rank method');const valid=this.values.map((v,i)=>({v:Number(v),i})).filter(x=>!this._isMissingAt(x.i)&&Number.isFinite(x.v)).sort((a,b)=>(a.v-b.v)*(ascending?1:-1)||a.i-b.i);const out=Array(this.length).fill(naOption==='top'?1:naOption==='bottom'?this.length:NaN);let dense=0;for(let i=0;i<valid.length;){let j=i+1;while(j<valid.length&&valid[j].v===valid[i].v)j++;dense++;for(let k=i;k<j;k++)out[valid[k].i]=method==='min'?i+1:method==='max'?j:method==='first'?k+1:method==='dense'?dense:(i+1+j)/2;i=j;}return new Series(out,{name:this.name,index:this.index});}
 rolling(window,options={}){return new Rolling(this,window,options);} [Symbol.iterator](){return this.values[Symbol.iterator]();}
}

class DateTimeAccessor{constructor(series){this.s=series;} _part(name){return new Series(this.s.values.map(v=>{const d=v instanceof Date?v:new Date(v);return Number.isNaN(d.getTime())?NaN:d[`get${name}`]();}),{name:this.s.name,index:this.s.index});}get year(){return this._part('FullYear');}get month(){return this._part('Month').map(x=>x+1);}get day(){return this._part('Date');}get hour(){return this._part('Hours');}get minute(){return this._part('Minutes');}get weekday(){return this._part('Day');}toDate(){return new Series(this.s.values.map(v=>v instanceof Date?v:new Date(v)),{name:this.s.name,index:this.s.index});}floor(rule){const ms=ruleMs(rule);return new Series(this.s.values.map(v=>{const t=new Date(v).getTime();return Number.isFinite(t)?new Date(Math.floor(t/ms)*ms):null;}),{name:this.s.name,index:this.s.index});}}
class Rolling{constructor(series,window,{minPeriods=window,center=false}={}){if(!Number.isInteger(window)||window<1)throw new RangeError('window must be positive');this.s=series;this.w=window;this.min=minPeriods;this.center=center;} _calc(fn){const out=this.s.values.map((_,i)=>{const left=this.center?Math.max(0,i-Math.floor((this.w-1)/2)):Math.max(0,i-this.w+1),right=this.center?Math.min(this.s.length,i+Math.ceil(this.w/2)):i+1,a=this.s.values.slice(left,right).filter(v=>!missing(v)).map(Number);return a.length<this.min?NaN:fn(a);});return new Series(out,{index:this.s.index,name:this.s.name});}sum(){return this._calc(a=>a.reduce((x,y)=>x+y,0));}mean(){return this._calc(a=>a.reduce((x,y)=>x+y,0)/a.length);}min(){return this._calc(a=>Math.min(...a));}max(){return this._calc(a=>Math.max(...a));}std(){return this._calc(a=>{const m=a.reduce((x,y)=>x+y,0)/a.length;return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/a.length);});}}
/**
 * Column-oriented tabular data structure.
 * @public
 */
export class DataFrame{
 constructor(data=[],options={}){const isColumnMap=data&&!(data instanceof DataFrame)&&!Array.isArray(data)&&typeof data==='object';const sharedEntries=isColumnMap?Object.entries(data).filter(([,v])=>isSharedStorageLike(v)&&!hasActiveNullMask(options.nullMasks?.[0]??v.nullMask)):[];if(isColumnMap&&Object.keys(data).length>0&&sharedEntries.length===Object.keys(data).length){this.columns=options.columns?[...options.columns]:Object.keys(data);const firstStorage=data[this.columns[0]];const colLen=firstStorage.length??firstStorage.data.length;this.index=options.index?[...options.index]:Array.from({length:colLen},(_,i)=>i);if(this.index.length!==colLen)throw new RangeError('index length mismatch');this._columns=new Map(this.columns.map(c=>{const s=data[c];return [c,s.dtype==='bool'?s.toArray():s.data];}));this._storageColumns=new Map(this.columns.map(c=>[c,data[c]]));this._nullMasks=new Map(this.columns.map((c,i)=>{const m=options.nullMasks?.[c]??options.nullMasks?.[i]??data[c]?.nullMask??null;return [c,m?Uint8Array.from(m,(v)=>v?1:0):null];}));}else{const rows=recordsOf(data);this.columns=options.columns?[...options.columns]:(rows.length&&!Array.isArray(rows[0])?Object.keys(rows[0]):Array.from({length:rows[0]?.length??0},(_,i)=>String(i)));this.index=options.index?[...options.index]:rows.map((_,i)=>i);if(this.index.length!==rows.length)throw new RangeError('index length mismatch');this._columns=new Map(this.columns.map((c,j)=>[c,rows.map(r=>Array.isArray(r)?(r[j]??null):(r[c]??null))]));this._storageColumns=new Map();this._nullMasks=new Map(this.columns.map((c,i)=>{const m=options.nullMasks?.[c]??options.nullMasks?.[i]??null;return [c,m?Uint8Array.from(m,(v)=>v?1:0):null];}));}}
 get _rows(){return Array.from({length:this.length},(_,i)=>this.columns.map(c=>this._columns.get(c)[i]));}
 get shape(){return [this.length,this.columns.length];}get length(){return this.index.length;}get empty(){return !this.length||!this.columns.length;}get(column){if(!this._columns.has(column))throw new RangeError(`unknown column: ${column}`);return new Series(this._columns.get(column),{name:column,index:this.index,nullMask:this._nullMasks?.get(column)??null});}
 set(column,values){const v=values instanceof Series?values.toArray():Array.from(values);if(v.length!==this.length)throw new RangeError('column length mismatch');if(!this._columns.has(column))this.columns.push(column);this._columns.set(column,v);return this;}
 select(cols){cols=Array.isArray(cols)?cols:[cols];return new DataFrame(Object.fromEntries(cols.map(c=>[c,this.get(c).toArray()])),{index:this.index});}drop(cols){const gone=new Set(Array.isArray(cols)?cols:[cols]);return this.select(this.columns.filter(c=>!gone.has(c)));}head(n=5){return this._take(0,Math.max(0,n));}tail(n=5){return this._take(Math.max(0,this.length-n),this.length);}
 nlargest(n,columns){const cols=Array.isArray(columns)?columns:[columns];const k=Math.max(0,n|0);const ix=Array.from({length:this.length},(_,i)=>i).sort((a,b)=>{for(const c of cols){const x=this._columns.get(c)[a],y=this._columns.get(c)[b];const nx=Number(x),ny=Number(y);if(nx!==ny)return ny-nx;}return a-b;}).slice(0,k);return this._takeIds(ix);}
 nsmallest(n,columns){const cols=Array.isArray(columns)?columns:[columns];const k=Math.max(0,n|0);const ix=Array.from({length:this.length},(_,i)=>i).sort((a,b)=>{for(const c of cols){const x=this._columns.get(c)[a],y=this._columns.get(c)[b];const nx=Number(x),ny=Number(y);if(nx!==ny)return nx-ny;}return a-b;}).slice(0,k);return this._takeIds(ix);}
 pct_change(periods=1){const data={};for(const c of this.columns)data[c]=new Series(this._columns.get(c),{name:c,index:this.index}).pct_change(periods).toArray();return new DataFrame(data,{index:this.index});}
 pipe(fn,...args){return fn(this,...args);}
 sort_values(by,options={}){const asc=options.ascending??true;return this.sortValues(by,asc);}
 to_dict({orient='dict'}={}){if(orient==='records')return this.toRecords();if(orient==='list'){const o={};for(const c of this.columns)o[c]=this._columns.get(c).slice();return o;}const o={};for(const c of this.columns){o[c]={};const col=this._columns.get(c);for(let i=0;i<this.length;i++)o[c][this.index[i]]=col[i];}return o;}
 add_prefix(prefix){const data={};for(const c of this.columns)data[`${prefix}${c}`]=this._columns.get(c).slice();return new DataFrame(data,{index:this.index});}
 add_suffix(suffix){const data={};for(const c of this.columns)data[`${c}${suffix}`]=this._columns.get(c).slice();return new DataFrame(data,{index:this.index});}
 select_dtypes({include=null,exclude=null}={}){const inc=include?new Set(Array.isArray(include)?include:[include]):null;const exc=exclude?new Set(Array.isArray(exclude)?exclude:[exclude]):null;const keep=[];for(const c of this.columns){const sample=this._columns.get(c).find(v=>v!=null);let dt=typeof sample==='number'?'number':typeof sample==='boolean'?'boolean':typeof sample==='string'?'string':'object';if(inc&&!inc.has(dt)&&!inc.has(sample==null?'object':dt))continue;if(exc&&(exc.has(dt)))continue;if(inc||exc)keep.push(c);else keep.push(c);}const cols=inc||exc?keep:this.columns;const data={};for(const c of cols)data[c]=this._columns.get(c).slice();return new DataFrame(data,{index:this.index});}
 cov(){const cols=this.columns;const n=this.length;const means={};for(const c of cols){let s=0,k=0;const col=this._columns.get(c);for(let i=0;i<n;i++){const v=Number(col[i]);if(Number.isFinite(v)){s+=v;k++;}}means[c]=k?s/k:NaN;}const data={};for(const a of cols){data[a]=[];for(const b of cols){let s=0,k=0;const ca=this._columns.get(a),cb=this._columns.get(b);for(let i=0;i<n;i++){const x=Number(ca[i]),y=Number(cb[i]);if(Number.isFinite(x)&&Number.isFinite(y)){s+=(x-means[a])*(y-means[b]);k++;}}data[a].push(k>1?s/(k-1):NaN);}}return new DataFrame(data,{index:cols});}
 corrwith(other){const o=other instanceof Series?other:other.get(other.columns[0]);const out={};for(const c of this.columns){const a=this._columns.get(c);let sx=0,sy=0,sxx=0,syy=0,sxy=0,k=0;for(let i=0;i<this.length;i++){const x=Number(a[i]),y=Number(o.values[i]);if(!Number.isFinite(x)||!Number.isFinite(y))continue;sx+=x;sy+=y;sxx+=x*x;syy+=y*y;sxy+=x*y;k++;}if(k<2){out[c]=NaN;continue;}const num=k*sxy-sx*sy;const den=Math.sqrt((k*sxx-sx*sx)*(k*syy-sy*sy));out[c]=den?num/den:NaN;}return new Series(Object.values(out),{index:Object.keys(out)});}
 where(cond,other=null){const data={};for(const c of this.columns){const series=new Series(this._columns.get(c),{name:c,index:this.index});const cnd=typeof cond==='function'?this.index.map((idx,i)=>cond(this.toRecords()[i],idx)):cond;data[c]=series.where(cnd,other).toArray();}return new DataFrame(data,{index:this.index});}
 idxmin(){const o={};for(const c of this.columns)o[c]=new Series(this._columns.get(c),{name:c,index:this.index}).idxmin();return o;}
 idxmax(){const o={};for(const c of this.columns)o[c]=new Series(this._columns.get(c),{name:c,index:this.index}).idxmax();return o;}

 drop_duplicates(subset,options){return this.dropDuplicates(subset,options);}
 reset_index({drop=false,name='index'}={}){return this.resetIndex({drop,name});}
 set_index(keys){return this.setIndex(keys);}
 copy(){const data={};for(const c of this.columns)data[c]=this._columns.get(c).slice();return new DataFrame(data,{index:[...this.index]});}
 equals(other){if(!(other instanceof DataFrame))return false;if(this.length!==other.length||this.columns.length!==other.columns.length)return false;if(this.columns.some((c,i)=>c!==other.columns[i]))return false;for(const c of this.columns){const a=this._columns.get(c),b=other._columns.get(c);for(let i=0;i<this.length;i++){if(a[i]!==b[i]&&!(Number.isNaN(a[i])&&Number.isNaN(b[i])))return false;}}return true;}
 reindex(newIndex,{fill_value=null}={}){const idx=Array.from(newIndex);const pos=new Map(this.index.map((v,i)=>[v,i]));const data={};for(const c of this.columns){const col=this._columns.get(c);data[c]=idx.map((k)=>{const i=pos.get(k);return i===undefined?fill_value:col[i];});}return new DataFrame(data,{index:idx});}
 apply(fn,{axis=0}={}){if(axis===0||axis==='index'){const out={};for(const c of this.columns)out[c]=fn(new Series(this._columns.get(c),{name:c,index:this.index}),c);const allSeries=Object.values(out).every(v=>v instanceof Series||Array.isArray(v));if(allSeries){const data={};for(const [k,v] of Object.entries(out))data[k]=v instanceof Series?v.toArray():v;return new DataFrame(data,{index:this.index});}return new Series(this.columns.map(c=>out[c]),{index:this.columns});}const rows=this.toRecords().map((row,i)=>fn(row,this.index[i]));if(rows.length&&typeof rows[0]==='object'&&rows[0]&&!Array.isArray(rows[0]))return new DataFrame(rows,{index:this.index});return new Series(rows,{index:this.index});}

 memory_usage({deep=false}={}){const out={};let total=0;for(const c of this.columns){const col=this._columns.get(c);let bytes=0;for(const v of col){if(typeof v==='number')bytes+=8;else if(typeof v==='boolean')bytes+=4;else if(v==null)bytes+=0;else bytes+=String(v).length*2;}out[c]=bytes;total+=bytes;}out['Index']=this.index?this.index.length*8:0;out['__total__']=total+out['Index'];return out;}
 info(){const lines=[];lines.push(`DataFrame: ${this.length} rows x ${this.columns.length} columns`);for(const c of this.columns){const col=this._columns.get(c);let nonNull=0,dtype='mixed';let allNum=true,allStr=true;for(const v of col){if(v!=null&&v!==undefined){nonNull++;if(typeof v!=='number')allNum=false;if(typeof v!=='string')allStr=false;}}if(allNum)dtype='float64';else if(allStr)dtype='string';lines.push(`  ${c}: ${nonNull} non-null  ${dtype}`);}lines.push(`memory: ~${(this.memory_usage().__total__/1024).toFixed(1)} KiB`);return lines.join('\n');}




 _take(a,b){return new DataFrame(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).slice(a,b)])),{index:this.index.slice(a,b)});}
 filter(fn){const ix=this.index.map((v,i)=>fn(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c)[i]])),v,i)?i:-1).filter(i=>i>=0);return this._takeIds(ix);} _takeIds(ids){return new DataFrame(Object.fromEntries(this.columns.map(c=>[c,ids.map(i=>this._columns.get(c)[i])])),{index:ids.map(i=>this.index[i])});}
 sortValues(by,ascending=true){const keys=Array.isArray(by)?by:[by];for(const k of keys)if(!this._columns.has(k))throw new RangeError(`unknown column ${k}`);const ids=Array.from({length:this.length},(_,i)=>i).sort((a,b)=>{for(const k of keys){const x=this._columns.get(k)[a],y=this._columns.get(k)[b];if(x!==y)return (missing(x)?1:missing(y)?-1:x>y?1:-1)*(ascending?1:-1);}return a-b;});return this._takeIds(ids);}
 isna(){return new DataFrame(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).map(missing)])),{index:this.index});}notna(){return new DataFrame(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).map(v=>!missing(v))])),{index:this.index});}dropna({axis='rows',how='any',subset=this.columns}={}){if(axis!=='rows')throw new RangeError('only row-wise dropna is supported');return this.filter(r=>{const n=subset.map(c=>missing(r[c])).filter(Boolean).length;return how==='all'?n<subset.length:n===0;});}fillna(value){return new DataFrame(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).map(v=>missing(v)?(value&&typeof value==='object'&&!Array.isArray(value)?value[c]:value):v)])),{index:this.index});}

 mean(){const out={};for(const c of this.columns)out[c]=this.get(c).mean();return out;}
 dropna({axis='rows',how='any',subset=this.columns}={}){if(axis!=='rows')throw new RangeError('only row-wise dropna is supported');const keep=[];for(let i=0;i<this.length;i++){let missCount=0;for(const c of subset){const m=this._nullMasks?.get(c);const isMiss=(m&&m[i])||missing(this._columns.get(c)?.[i]);if(isMiss)missCount++;}const drop=how==='all'?missCount===subset.length:missCount>0;if(!drop)keep.push(i);}return this._takeIds(keep);}
 describe(){const out=[];for(const c of this.columns){const v=this._columns.get(c).filter(x=>!missing(x)&&Number.isFinite(Number(x))).map(Number).sort((a,b)=>a-b);if(!v.length)continue;const q=p=>{const z=(v.length-1)*p,i=Math.floor(z);return v[i]+(v[Math.min(i+1,v.length-1)]-v[i])*(z-i);};out.push({stat:c,count:v.length,mean:v.reduce((a,b)=>a+b,0)/v.length,min:v[0],'25%':q(.25),'50%':q(.5),'75%':q(.75),max:v.at(-1)});}return new DataFrame(out);}

 corr(method='pearson'){if(!['pearson','spearman'].includes(method))throw new TypeError('method must be pearson or spearman');const cols=this.columns.filter(c=>this._columns.get(c).every(v=>missing(v)||Number.isFinite(Number(v))));const out={};for(const a of cols){out[a]={};for(const b of cols){let pairs=this._columns.get(a).map((v,i)=>[Number(v),Number(this._columns.get(b)[i])]).filter((p,i)=>!missing(this._columns.get(a)[i])&&!missing(this._columns.get(b)[i])&&p.every(Number.isFinite));if(method==='spearman'){const rank=x=>{const ids=x.map((v,i)=>i).sort((i,j)=>x[i]-x[j]),r=Array(x.length);for(let i=0;i<ids.length;){let j=i+1;while(j<ids.length&&x[ids[j]]===x[ids[i]])j++;for(let k=i;k<j;k++)r[ids[k]]=(i+j+1)/2;i=j;}return r;};const ra=rank(pairs.map(x=>x[0])),rb=rank(pairs.map(x=>x[1]));pairs=ra.map((v,i)=>[v,rb[i]]);}const n=pairs.length,ma=n?pairs.reduce((t,x)=>t+x[0],0)/n:NaN,mb=n?pairs.reduce((t,x)=>t+x[1],0)/n:NaN;let num=0,da=0,db=0;for(const [x,y] of pairs){num+=(x-ma)*(y-mb);da+=(x-ma)**2;db+=(y-mb)**2;}out[a][b]=da&&db?num/Math.sqrt(da*db):NaN;}}return new DataFrame(out,{index:cols});}
 join(other,{on,leftOn=on,rightOn=on,how='left',suffixes=['_x','_y']}={}){const lk=Array.isArray(leftOn)?leftOn:[leftOn],rk=Array.isArray(rightOn)?rightOn:[rightOn];if(!['inner','left','right','outer'].includes(how)||!lk[0]||lk.length!==rk.length)throw new TypeError('invalid join configuration');const key=(r,cols)=>JSON.stringify(cols.map(c=>keyOf(r[c])));const rightRows=other.toRecords(),index=new Map();rightRows.forEach((r,i)=>{const k=key(r,rk);if(!index.has(k))index.set(k,[]);index.get(k).push({r,i});});const used=new Set(),out=[];const combine=(l,r)=>{const row={...l};for(const [k,v] of Object.entries(r??{})){if(lk.includes(k)&&rk.includes(k))continue;row[k in row?k+suffixes[1]:k]=v;}for(const c of other.columns)if(!(c in (r??{}))&&!(lk.includes(c)&&rk.includes(c)))row[c in row?c+suffixes[1]:c]=null;return row;};for(const l of this.toRecords()){const matches=index.get(key(l,lk))??[];if(matches.length){for(const m of matches){used.add(m.i);out.push(combine(l,m.r));}}else if(how==='left'||how==='outer')out.push(combine(l,null));}if(how==='right'||how==='outer')rightRows.forEach((r,i)=>{if(!used.has(i)){const l=Object.fromEntries(this.columns.map(c=>[c,null]));out.push(combine(l,r));}});return new DataFrame(out);}
 groupby(by){return this.groupBy(by);}
 categorical(column,{categories=null,ordered=false}={}){if(!this._columns.has(column))throw new RangeError(`unknown column ${column}`);return new Categorical(this.get(column).toArray(),{categories,ordered,name:column,index:this.index});}
 setIndex(columns,{drop=false}={}){const keys=Array.isArray(columns)?columns:[columns];for(const c of keys)if(!this._columns.has(c))throw new RangeError(`unknown column ${c}`);const idx=new MultiIndex(this.toRecords().map(r=>keys.map(c=>r[c])),keys);const out=drop?this.drop(keys):new DataFrame(this.toRecords(),{index:idx.toArray()});out.index=idx;return out;}
 groupBy(by){const cols=Array.isArray(by)?by:[by];for(const c of cols)if(!this._columns.has(c))throw new RangeError(`unknown column ${c}`);const groups=new Map();for(let i=0;i<this.length;i++){const vals=cols.map(c=>this._columns.get(c)[i]),k=JSON.stringify(vals.map(keyOf));if(!groups.has(k))groups.set(k,{key:vals,ids:[]});groups.get(k).ids.push(i);}return new GroupBy(this,cols,groups);}
 pivot({index,columns,values,aggfunc='mean',fillValue=null}){return this.pivotTable({index,columns,values,aggfunc,fillValue});}
 pivotTable({index,columns,values,aggfunc='mean',fillValue=null}){const rows=new Map(),colKeys=new Map(),idxs=Array.isArray(index)?index:[index],cols=Array.isArray(columns)?columns:[columns],vals=Array.isArray(values)?values:[values];for(let i=0;i<this.length;i++){const ik=JSON.stringify(idxs.map(c=>this._columns.get(c)[i])),ck=JSON.stringify(cols.map(c=>this._columns.get(c)[i]));if(!rows.has(ik))rows.set(ik,{idx:idxs.map(c=>this._columns.get(c)[i]),cells:new Map()});colKeys.set(ck,cols.map(c=>this._columns.get(c)[i]));const cell=rows.get(ik).cells;if(!cell.has(ck))cell.set(ck,new Map());for(const v of vals){const m=cell.get(ck);if(!m.has(v))m.set(v,[]);const x=this._columns.get(v)[i];if(!missing(x))m.get(v).push(Number(x));}}const keys=[...colKeys.keys()],out=[];for(const {idx,cells} of rows.values()){const r=Object.fromEntries(idxs.map((c,i)=>[c,idx[i]]));for(const ck of keys){const cvals=colKeys.get(ck);for(const v of vals){const a=cells.get(ck)?.get(v)??[];const x=aggfunc==='sum'?a.reduce((s,n)=>s+n,0):aggfunc==='count'?a.length:aggfunc==='min'?Math.min(...a):aggfunc==='max'?Math.max(...a):a.length?a.reduce((s,n)=>s+n,0)/a.length:fillValue;r[`${cvals.join('|')}|${v}`]=a.length?x:fillValue;}}out.push(r);}return new DataFrame(out);}
 melt({idVars=[],valueVars=null,varName='variable',valueName='value'}={}){idVars=Array.isArray(idVars)?idVars:[idVars];valueVars=valueVars==null?this.columns.filter(c=>!idVars.includes(c)):(Array.isArray(valueVars)?valueVars:[valueVars]);for(const c of [...idVars,...valueVars])if(!this._columns.has(c))throw new RangeError(`unknown column ${c}`);const rows=[];for(let i=0;i<this.length;i++)for(const c of valueVars){const r=Object.fromEntries(idVars.map(k=>[k,this._columns.get(k)[i]]));r[varName]=c;r[valueName]=this._columns.get(c)[i];rows.push(r);}return new DataFrame(rows);}
 rolling(window,options={}){return new DataFrameRolling(this,window,options);}
 resample(rule,{on,closed='left',label='left'}={}){return new Resampler(this,rule,{on,closed,label});}

 rename(columns={}){const cols=this.columns.map(c=>columns[c]??c);const data=Object.fromEntries(this.columns.map((c,i)=>[cols[i],this._columns.get(c).slice()]));return new DataFrame(data,{columns:cols,index:this.index});}
 duplicated(subset=this.columns,keep='first'){const seen=new Set(),out=Array(this.length).fill(false),ids=keep==='last'?[...this.index.keys()].reverse():[...this.index.keys()];for(const i of ids){const k=JSON.stringify(subset.map(c=>keyOf(this._columns.get(c)[i])));if(seen.has(k))out[i]=true;else seen.add(k);}return new Series(out,{name:'duplicated',index:this.index});}
 dropDuplicates(subset=this.columns,keep='first'){const seen=new Set(),ids=[];const iter=keep==='last'?[...this.index.keys()].reverse():[...this.index.keys()];for(const i of iter){const k=JSON.stringify(subset.map(c=>keyOf(this._columns.get(c)[i])));if(!seen.has(k)){seen.add(k);ids.push(i);}}if(keep==='last')ids.reverse();return this._takeIds(ids);}
 sample(n=1,{replace=false,seed=null}={}){const len=this.length;if(!len)return this._takeIds([]);const count=Math.min(n,replace?n:len);let state=seed===null?Date.now():seed;const rand=()=>{state=(state*1664525+1013904223)>>>0;return state/4294967296;};const ids=[];if(replace){for(let i=0;i<count;i++)ids.push(Math.floor(rand()*len));}else{const pool=Array.from({length:len},(_,i)=>i);for(let i=0;i<count;i++){const j=i+Math.floor(rand()*(len-i));[pool[i],pool[j]]=[pool[j],pool[i]];ids.push(pool[i]);}}return this._takeIds(ids);}
 assign(obj){const out=new DataFrame(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).slice()])),{index:this.index});for(const [k,v] of Object.entries(obj)){const vals=typeof v==='function'?v(out):v;out.set(k,vals);}return out;}
 resetIndex({drop=false}={}){const data=Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).slice()]));if(!drop)data.index=[...this.index];return new DataFrame(data);}
 nunique(){const out={};for(const c of this.columns)out[c]=this.get(c).unique().length;return out;}
 valueCounts(col){return this.get(col).valueCounts();}
 cumsum(cols=null){const target=cols?(Array.isArray(cols)?cols:[cols]):this.columns;const out=new DataFrame(Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).slice()])),{index:this.index});for(const c of target){let s=0;out.set(c,this.get(c).toArray().map(v=>missing(v)?null:(s+=Number(v)||0)));}return out;}
 corr(){const numCols=this.columns.filter(c=>this._columns.get(c).some(v=>!missing(v)&&Number.isFinite(Number(v))));const rows=numCols.map(c1=>{const r={column:c1};for(const c2 of numCols){const a=[],b=[];for(let i=0;i<this.length;i++){const x=this._columns.get(c1)[i],y=this._columns.get(c2)[i];if(!missing(x)&&!missing(y)&&Number.isFinite(Number(x))&&Number.isFinite(Number(y))){a.push(Number(x));b.push(Number(y));}}if(a.length<2){r[c2]=NaN;continue;}const ma=a.reduce((s,v)=>s+v,0)/a.length,mb=b.reduce((s,v)=>s+v,0)/b.length;let num=0,da=0,db=0;for(let i=0;i<a.length;i++){const dx=a[i]-ma,dy=b[i]-mb;num+=dx*dy;da+=dx*dx;db+=dy*dy;}r[c2]=da&&db?num/Math.sqrt(da*db):NaN;}return r;});return new DataFrame(rows);}
 toRecords(){return Array.from({length:this.length},(_,i)=>Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c)[i]])));}toArray(){return this._rows;}toJSON(){return this.toRecords();}
 toCSV({header=true,delimiter=','}={}){const esc=v=>{const s=v instanceof Date?v.toISOString():v==null?'':String(v);return new RegExp(`["\\n\\r${delimiter}]`).test(s)?`"${s.replaceAll('"','""')}"`:s;};const rows=this._rows.map(r=>r.map(esc));if(header)rows.unshift(this.columns.map(esc));return rows.map(r=>r.join(delimiter)).join('\n');}
 *toCSVChunks({chunkSize=1000,header=true}={}){if(header)yield `${this.columns.join(',')}\n`;for(let i=0;i<this.length;i+=chunkSize)yield this._take(i,Math.min(this.length,i+chunkSize)).toCSV({header:false})+'\n';}
 toArrowTable(){return {format:'pymath-arrow-columnar-v1',length:this.length,schema:this.columns.map(name=>({name,type:inferType(this._columns.get(name))})),columns:Object.fromEntries(this.columns.map(c=>[c,this._columns.get(c).map(v=>v instanceof Date?v.toISOString():v)])),index:this.index.map(v=>v instanceof Date?v.toISOString():v)};}
 toJSONLines(){return this.toRecords().map(r=>JSON.stringify(r)).join('\n');}
 static fromArrowTable(t){if(!t||!t.columns||!Array.isArray(t.schema))throw new TypeError('invalid columnar interchange table');const data={};for(const f of t.schema)data[f.name]=t.columns[f.name].map(v=>f.type==='timestamp'&&v!=null?new Date(v):v);const index=t.index?.map(v=>(typeof v==='string'&&v.length>=10&&v.includes('-')&&Number.isFinite(Date.parse(v)))?new Date(v):v);return new DataFrame(data,{index});}
 static fromJSON(text){const parsed=JSON.parse(text);return new DataFrame(parsed.data??parsed,{columns:parsed.columns,index:parsed.index});}
 static readCSV(text,{header=true,delimiter=',',parseDates=false}={}){const rows=csvParse(String(text).trim(),delimiter);if(!rows.length)return new DataFrame();const cols=header?rows.shift():rows[0].map((_,i)=>String(i));const data=rows.map(r=>Object.fromEntries(cols.map((c,i)=>{let v=coerce(r[i]);if(parseDates&&typeof v==='string'&&/^\d{4}-\d\d-\d\d/.test(v)&&Number.isFinite(Date.parse(v)))v=new Date(v);return[c,v];})));return new DataFrame(data,{columns:cols});}
}
function inferType(a){const v=a.find(x=>!missing(x));return v instanceof Date?'timestamp':typeof v==='number'?'float64':typeof v==='boolean'?'bool':'utf8';}
function ruleMs(r){if(typeof r==='number')return r;const m=String(r).match(/^(\d+)?\s*(ms|s|min|h|D|d|W)$/i);if(!m)throw new TypeError(`unsupported resample rule ${r}`);return Number(m[1]??1)*({ms:1,s:1000,min:60000,h:3600000,d:86400000,w:604800000}[m[2].toLowerCase()]);}
class Resampler{constructor(df,rule,{on,label='left'}={}){this.df=df;this.step=ruleMs(rule);this.on=on;this.label=label;this.times=on?df.get(on).toArray():df.index;if(this.times.some(t=>!Number.isFinite(new Date(t).getTime())))throw new TypeError('resample requires date-like values');this.buckets=new Map();this.times.forEach((t,i)=>{const k=Math.floor(new Date(t).getTime()/this.step)*this.step;if(!this.buckets.has(k))this.buckets.set(k,[]);this.buckets.get(k).push(i);});} _agg(op){const out=[];for(const [k,ids] of [...this.buckets].sort((a,b)=>a[0]-b[0])){const r={[this.on??'date']:new Date(this.label==='right'?k+this.step:k)};for(const c of this.df.columns){if(c===this.on)continue;const vals=ids.map(i=>this.df._columns.get(c)[i]).filter(v=>!missing(v));if(op==='count')r[c]=vals.length;else{const a=vals.map(Number).filter(Number.isFinite);if(!a.length){r[c]=NaN;continue;}r[c]=op==='sum'?a.reduce((x,y)=>x+y,0):op==='min'?Math.min(...a):op==='max'?Math.max(...a):a.reduce((x,y)=>x+y,0)/a.length;}}out.push(r);}return new DataFrame(out);}mean(){return this._agg('mean');}sum(){return this._agg('sum');}min(){return this._agg('min');}max(){return this._agg('max');}count(){return this._agg('count');}}
class DataFrameRolling{constructor(df,window,{minPeriods=window,center=false}={}){if(!Number.isInteger(window)||window<1)throw new RangeError('window must be positive');this.df=df;this.w=window;this.min=minPeriods;this.center=center;} _calc(fn){const out={};for(const c of this.df.columns){const vals=this.df._columns.get(c);if(!vals.every(v=>missing(v)||Number.isFinite(Number(v))))continue;out[c]=vals.map((_,i)=>{const l=this.center?Math.max(0,i-Math.floor((this.w-1)/2)):Math.max(0,i-this.w+1),r=this.center?Math.min(vals.length,i+Math.ceil(this.w/2)):i+1,a=vals.slice(l,r).filter(v=>!missing(v)).map(Number);return a.length<this.min?NaN:fn(a);});}return new DataFrame(out,{index:this.df.index});}sum(){return this._calc(a=>a.reduce((x,y)=>x+y,0));}mean(){return this._calc(a=>a.reduce((x,y)=>x+y,0)/a.length);}min(){return this._calc(a=>Math.min(...a));}max(){return this._calc(a=>Math.max(...a));}std(){return this._calc(a=>{const m=a.reduce((x,y)=>x+y,0)/a.length;return Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/a.length);});}}

/** Dictionary-encoded categorical values with stable integer codes. */
export class Categorical {
 constructor(values,{categories=null,ordered=false,name=null,index=null}={}){this.values=[...values];this.categories=categories?[...categories]:[...new Map(values.filter(v=>!missing(v)).map(v=>[keyOf(v),v])).values()];this.ordered=Boolean(ordered);this.name=name;this.index=index?[...index]:values.map((_,i)=>i);this.codes=Int32Array.from(values,v=>missing(v)?-1:this.categories.findIndex(c=>keyOf(c)===keyOf(v)));if(this.codes.some((c,i)=>c===-1&&!missing(values[i])))throw new RangeError('value is not present in supplied categories');}
 get length(){return this.codes.length;} get valuesArray(){return Array.from(this.codes,c=>c<0?null:this.categories[c]);} getCategories(){return [...this.categories];} toCodes(){return this.codes.slice();} toArray(){return this.valuesArray;} valueCounts(){const counts=new Map(this.categories.map(c=>[c,0]));for(const c of this.codes)if(c>=0)counts.set(this.categories[c],counts.get(this.categories[c])+1);return counts;} sort(){if(!this.ordered)throw new TypeError('categorical must be ordered before sorting');return [...this.valuesArray].sort((a,b)=>{if(a==null)return 1;if(b==null)return -1;return this.categories.findIndex(x=>keyOf(x)===keyOf(a))-this.categories.findIndex(x=>keyOf(x)===keyOf(b));});}
}

/** Hierarchical index metadata with tuple lookup helpers. */
export class MultiIndex{constructor(tuples,names=[]){this.tuples=tuples.map(x=>Array.isArray(x)?[...x]:[x]);this.names=names.length?[...names]:this.tuples[0]?.map((_,i)=>`level_${i}`)??[];if(this.tuples.some(t=>t.length!==this.names.length))throw new RangeError('MultiIndex tuple depth mismatch');}get length(){return this.tuples.length;}get levels(){return this.names.map((_,i)=>[...new Map(this.tuples.map(t=>[keyOf(t[i]),t[i]])).values()]);}get(i){return [...this.tuples[i]];}getLoc(tuple){const q=Array.isArray(tuple)?tuple:[tuple],out=[];this.tuples.forEach((t,i)=>{if(q.every((v,j)=>keyOf(v)===keyOf(t[j])))out.push(i);});return out;}getLevelValues(level){const i=typeof level==='string'?this.names.indexOf(level):level;if(!Number.isInteger(i)||i<0||i>=this.names.length)throw new RangeError('invalid MultiIndex level');return this.tuples.map(t=>t[i]);}sliceByPrefix(prefix){const q=Array.isArray(prefix)?prefix:[prefix],ids=this.getLoc(q);return new MultiIndex(ids.map(i=>this.tuples[i]),this.names);}droplevel(level){const ids=(Array.isArray(level)?level:[level]).map(x=>typeof x==='string'?this.names.indexOf(x):x).sort((a,b)=>b-a);if(ids.some(i=>i<0||i>=this.names.length)||ids.length>=this.names.length)throw new RangeError('invalid levels to drop');const tuples=this.tuples.map(t=>t.filter((_,i)=>!ids.includes(i))),names=this.names.filter((_,i)=>!ids.includes(i));return new MultiIndex(tuples,names);}sort(){const ids=this.tuples.map((_,i)=>i).sort((a,b)=>{for(let j=0;j<this.names.length;j++){const x=this.tuples[a][j],y=this.tuples[b][j];if(x!==y)return x>y?1:-1;}return a-b;});return new MultiIndex(ids.map(i=>this.tuples[i]),this.names);}toArray(){return this.tuples.map(t=>[...t]);}}

class GroupBy{
 constructor(df,cols,groups){this.df=df;this.cols=cols;this.col=cols[0];this.groups=groups;}
 agg(spec){const out=[];for(const {key,ids} of this.groups.values()){const r=Object.fromEntries(this.cols.map((c,i)=>[c,key[i]]));for(const [c,ops] of Object.entries(spec)){for(const op of(Array.isArray(ops)?ops:[ops])){const raw=ids.map(i=>this.df._columns.get(c)[i]),present=raw.filter(v=>!missing(v)),a=present.map(Number).filter(Number.isFinite).sort((x,y)=>x-y);const q=p=>{if(!a.length)return NaN;const z=(a.length-1)*p,i=Math.floor(z);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(z-i);};let value;if(op==='count')value=present.length;else if(op==='nunique')value=new Set(present.map(keyOf)).size;else if(op==='first')value=present[0]??null;else if(op==='last')value=present.at(-1)??null;else if(op==='median')value=q(.5);else if(op==='quantile')value=q(.5);else if(op==='sum')value=a.reduce((x,y)=>x+y,0);else if(op==='min')value=a.length?Math.min(...a):NaN;else if(op==='max')value=a.length?Math.max(...a):NaN;else if(op==='std'||op==='var'){const m=a.length?a.reduce((x,y)=>x+y,0)/a.length:NaN;const v=a.length?a.reduce((z,x)=>z+(x-m)**2,0)/a.length:NaN;value=op==='std'?Math.sqrt(v):v;}else if(op==='mean')value=a.length?a.reduce((x,y)=>x+y,0)/a.length:NaN;else throw new TypeError(`unsupported aggregation: ${op}`);r[`${c}_${op}`]=value;}}out.push(r);}return new DataFrame(out);}
 sum(){return this.agg(Object.fromEntries(this.df.columns.filter(c=>!this.cols.includes(c)).map(c=>[c,'sum'])));}
 mean(){return this.agg(Object.fromEntries(this.df.columns.filter(c=>!this.cols.includes(c)).map(c=>[c,'mean'])));}
 count(){return this.agg(Object.fromEntries(this.df.columns.filter(c=>!this.cols.includes(c)).map(c=>[c,'count'])));}
} 
/**
 * Parse CSV text into a DataFrame.
 * @public
 */
export function readCSV(t,o){return DataFrame.readCSV(t,o);}export function concat(frames,{ignoreIndex=false}={}){if(!frames.length)return new DataFrame();const cols=[...new Set(frames.flatMap(f=>f.columns))],data=Object.fromEntries(cols.map(c=>[c,frames.flatMap(f=>f._columns.has(c)?f.get(c).toArray():Array(f.length).fill(null))])),idx=ignoreIndex?undefined:frames.flatMap(f=>f.index);return new DataFrame(data,{index:idx});}
/** SQL/pandas-style equi-join. Supports multi-key joins, suffixes, left/right/inner/outer/cross. */
export function merge(left,right,opts={}){const {on,leftOn=on,rightOn=on,how='inner',suffixes=['_x','_y'],indicator=false}=opts;if(!['inner','left','right','outer','cross'].includes(how))throw new TypeError(`unsupported join type: ${how}`);if(how==='cross'){const out=[];for(const l of left.toRecords())for(const r of right.toRecords())out.push({...l,...Object.fromEntries(Object.entries(r).map(([k,v])=>[k in l?k+suffixes[1]:k,v]))});return new DataFrame(out);}const lk=Array.isArray(leftOn)?leftOn:[leftOn],rk=Array.isArray(rightOn)?rightOn:[rightOn];if(!lk[0]||lk.length!==rk.length)throw new TypeError('merge requires matching leftOn/rightOn keys');const index=new Map();right.toRecords().forEach((r,i)=>{const vals=rk.map(k=>r[k]);if(vals.some(missing))return;const key=JSON.stringify(vals.map(keyOf));if(!index.has(key))index.set(key,[]);index.get(key).push({r,i});});const used=new Set(),out=[];const combine=(l,r,tag)=>{const row={...l};for(const[k,v]of Object.entries(r??{})){if(rk.includes(k)&&lk.includes(k))continue;row[k in row?k+suffixes[1]:k]=v;}if(indicator)row._merge=tag;return row;};for(const l of left.toRecords()){const vals=lk.map(k=>l[k]),matches=vals.some(missing)?[]:(index.get(JSON.stringify(vals.map(keyOf)))??[]);if(matches.length)for(const m of matches){used.add(m.i);out.push(combine(l,m.r,'both'));}else if(how==='left'||how==='outer')out.push(combine(l,null,'left_only'));}if(how==='right'||how==='outer')right.toRecords().forEach((r,i)=>{if(!used.has(i)){const l=Object.fromEntries(left.columns.map(c=>[c,null]));out.push(combine(l,r,'right_only'));}});return new DataFrame(out);}
/** Sorted as-of join: backward (default), forward, or nearest match. */
export function mergeAsOf(left,right,{on,leftOn=on,rightOn=on,by=null,direction='backward',tolerance=Infinity,suffixes=['_x','_y']}={}){if(!leftOn||!rightOn)throw new TypeError('mergeAsOf requires on or leftOn/rightOn');if(!['backward','forward','nearest'].includes(direction))throw new TypeError('invalid asof direction');if(!(tolerance>=0))throw new RangeError('tolerance must be non-negative');const byCols=by?(Array.isArray(by)?by:[by]):[],groups=new Map();for(const r of right.toRecords()){const t=typeof r[rightOn]==='number'?r[rightOn]:new Date(r[rightOn]).getTime();if(!Number.isFinite(t))throw new TypeError('asof keys must be date-like or numeric');const g=JSON.stringify(byCols.map(c=>keyOf(r[c])));if(!groups.has(g))groups.set(g,[]);groups.get(g).push({r,t});}for(const xs of groups.values())xs.sort((a,b)=>a.t-b.t);const out=[];for(const l of left.toRecords()){const t=typeof l[leftOn]==='number'?l[leftOn]:new Date(l[leftOn]).getTime(),xs=groups.get(JSON.stringify(byCols.map(c=>keyOf(l[c]))))??[];let lo=0,hi=xs.length;while(lo<hi){const mid=(lo+hi)>>1;if(xs[mid].t<=t)lo=mid+1;else hi=mid;}const back=lo>0?xs[lo-1]:null,forward=lo<xs.length?xs[lo]:null;let best=direction==='backward'?back:direction==='forward'?forward:(!back?forward:!forward?back:(t-back.t<=forward.t-t?back:forward));const allowed=best&&Math.abs(best.t-t)<=tolerance,row={...l};if(allowed)for(const[k,v]of Object.entries(best.r)){if(k===rightOn||byCols.includes(k))continue;row[k in row?k+suffixes[1]:k]=v;}else for(const k of right.columns)if(k!==rightOn&&!byCols.includes(k))row[k in row?k+suffixes[1]:k]=null;out.push(row);}return new DataFrame(out,{index:left.index});}

/**
 * Public pandas exports: pandas.
 * @public
 */

/** Simple crosstab of two sequences (pandas-like). */

/** One-hot encode a Series or array-like column. */
export function from_records(records, { columns = null } = {}) {
  return new DataFrame(records, columns ? { columns } : {});
}
export function from_dict(data, { orient = 'columns' } = {}) {
  if (orient === 'index') {
    const index = Object.keys(data);
    const cols = [...new Set(index.flatMap((k) => Object.keys(data[k])))];
    const obj = {};
    for (const c of cols) obj[c] = index.map((i) => data[i][c] ?? null);
    return new DataFrame(obj, { index });
  }
  return new DataFrame(data);
}

export function get_dummies(data, { prefix = null, prefix_sep = '_', columns = null, drop_first = false } = {}) {
  if (data instanceof DataFrame) {
    const cols = columns ?? data.columns.filter((c) => {
      const sample = data._columns.get(c).find((v) => v != null);
      return typeof sample === 'string' || typeof sample === 'boolean';
    });
    const dataObj = {};
    for (const c of data.columns) {
      if (!cols.includes(c)) dataObj[c] = data._columns.get(c).slice();
    }
    for (const c of cols) {
      const s = new Series(data._columns.get(c), { name: c, index: data.index });
      const levels = [...new Set(s.toArray().filter((v) => v != null))];
      const use = drop_first ? levels.slice(1) : levels;
      for (const lev of use) {
        const name = `${prefix ?? c}${prefix_sep}${lev}`;
        dataObj[name] = s.values.map((v, i) => (s._isMissingAt(i) ? null : (v === lev ? 1 : 0)));
      }
    }
    return new DataFrame(dataObj, { index: data.index });
  }
  const s = data instanceof Series ? data : new Series(Array.from(data));
  const levels = [...new Set(s.toArray().filter((v) => v != null))];
  const use = drop_first ? levels.slice(1) : levels;
  const dataObj = {};
  for (const lev of use) {
    const name = `${prefix ?? s.name ?? 'val'}${prefix_sep}${lev}`;
    dataObj[name] = s.values.map((v, i) => (s._isMissingAt(i) ? null : (v === lev ? 1 : 0)));
  }
  return new DataFrame(dataObj, { index: s.index });
}

/** Bin values into discrete intervals. */
export function cut(x, bins, { labels = null, right = true } = {}) {
  const arr = x instanceof Series ? x.toArray() : Array.from(x);
  let edges;
  if (typeof bins === 'number') {
    const vals = arr.filter((v) => v != null && Number.isFinite(Number(v))).map(Number);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const w = (hi - lo) / bins || 1;
    edges = Array.from({ length: bins + 1 }, (_, i) => lo + i * w);
    edges[edges.length - 1] = hi;
  } else {
    edges = Array.from(bins, Number);
  }
  const out = arr.map((v) => {
    if (v == null || !Number.isFinite(Number(v))) return null;
    const n = Number(v);
    for (let i = 0; i < edges.length - 1; i++) {
      const a = edges[i], b = edges[i + 1];
      const ok = right ? (n > a || i === 0) && n <= b : n >= a && (n < b || i === edges.length - 2);
      // simpler:
      if (n >= edges[i] && (n < edges[i + 1] || (i === edges.length - 2 && n <= edges[i + 1]))) {
        return labels ? labels[i] : i;
      }
    }
    return null;
  });
  return x instanceof Series ? new Series(out, { name: x.name, index: x.index }) : out;
}

export function qcut(x, q, { labels = null } = {}) {
  const arr = x instanceof Series ? x.toArray() : Array.from(x);
  const vals = arr.filter((v) => v != null && Number.isFinite(Number(v))).map(Number).sort((a, b) => a - b);
  const nBins = typeof q === 'number' ? q : q.length - 1;
  const edges = [];
  for (let i = 0; i <= nBins; i++) {
    const p = i / nBins;
    const pos = (vals.length - 1) * p;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    edges.push(lo === hi ? vals[lo] : vals[lo] * (hi - pos) + vals[hi] * (pos - lo));
  }
  return cut(x, edges, { labels });
}


export function crosstab(index, columns, { normalize = false } = {}) {
  const rows = Array.from(index);
  const cols = Array.from(columns);
  if (rows.length !== cols.length) throw new RangeError('crosstab length mismatch');
  const rowLevels = [...new Set(rows)];
  const colLevels = [...new Set(cols)];
  const matrix = Object.fromEntries(rowLevels.map((r) => [r, Object.fromEntries(colLevels.map((c) => [c, 0]))]));
  for (let i = 0; i < rows.length; i++) matrix[rows[i]][cols[i]]++;
  if (normalize) {
    const total = rows.length || 1;
    for (const r of rowLevels) for (const c of colLevels) matrix[r][c] /= total;
  }
  const data = { index: rowLevels };
  for (const c of colLevels) data[c] = rowLevels.map((r) => matrix[r][c]);
  return new DataFrame(data);
}

export const pandas=Object.freeze({DataFrame,Series,MultiIndex,Categorical,readCSV,concat,merge,mergeAsOf,crosstab,get_dummies,cut,qcut,from_records,from_dict});export default pandas;
