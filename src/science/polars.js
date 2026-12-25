/**
 * Polars-inspired columnar query API. LazyFrame defers operations until collect().
 * Expressions are immutable and evaluate once per row; no external dependency required.
 */
import { DataFrame, Series, concat, merge, mergeAsOf } from './dataframe.js';

/** Lazy expression node; methods return new Expr for chaining. */
export class Expr {
  constructor(fn, name=null) { this._fn=fn; this._name=name; }
  alias(name) { return new Expr(this._fn, name); }
  cast(type) { return new Expr((r,i)=>{const v=this._fn(r,i); return type==='string'?String(v):type==='boolean'?Boolean(v):type==='int'?Math.trunc(Number(v)):Number(v);},this._name); }
  _binary(other, fn) { const rhs=asExpr(other); return new Expr((r,i)=>fn(this._fn(r,i),rhs._fn(r,i)),this._name); }
  add(x){return this._binary(x,(a,b)=>a+b);} sub(x){return this._binary(x,(a,b)=>a-b);}
  mul(x){return this._binary(x,(a,b)=>a*b);} div(x){return this._binary(x,(a,b)=>a/b);}
  eq(x){return this._binary(x,(a,b)=>a===b);} neq(x){return this._binary(x,(a,b)=>a!==b);}
  gt(x){return this._binary(x,(a,b)=>a>b);} ge(x){return this._binary(x,(a,b)=>a>=b);}
  lt(x){return this._binary(x,(a,b)=>a<b);} le(x){return this._binary(x,(a,b)=>a<=b);}
  and(x){return this._binary(x,(a,b)=>Boolean(a&&b));} or(x){return this._binary(x,(a,b)=>Boolean(a||b));}
  not(){return new Expr((r,i)=>!this._fn(r,i),this._name);}
  isNull(){return new Expr((r,i)=>r[this._name]==null,this._name);}
  isNotNull(){return new Expr((r,i)=>{const v=this._fn(r,i);return !(v==null||v===undefined||(typeof v==='number'&&Number.isNaN(v)));},this._name);}
  shift(n=1){const k=n|0;return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return null;const j=i-k;if(j<0||j>=rows.length)return null;return this._fn(rows[j],j,rows);},this._name);}

  forwardFill(){return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return this._fn(r,i);let v=this._fn(r,i,rows);if(v!=null&&!(typeof v==='number'&&Number.isNaN(v)))return v;for(let j=i-1;j>=0;j--){const u=this._fn(rows[j],j,rows);if(u!=null&&!(typeof u==='number'&&Number.isNaN(u)))return u;}return null;},this._name);}
  backwardFill(){return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return this._fn(r,i);let v=this._fn(r,i,rows);if(v!=null&&!(typeof v==='number'&&Number.isNaN(v)))return v;for(let j=i+1;j<rows.length;j++){const u=this._fn(rows[j],j,rows);if(u!=null&&!(typeof u==='number'&&Number.isNaN(u)))return u;}return null;},this._name);}
  fillNan(value){return new Expr((r,i)=>{const v=this._fn(r,i);return (typeof v==='number'&&Number.isNaN(v))?value:v;},this._name);}
  isBetween(lo,hi,{closed='both'}={}){return new Expr((r,i)=>{const v=Number(this._fn(r,i));if(!Number.isFinite(v))return false;if(closed==='both')return v>=lo&&v<=hi;if(closed==='neither')return v>lo&&v<hi;if(closed==='left')return v>=lo&&v<hi;return v>lo&&v<=hi;},this._name);}
  strLen(){return new Expr((r,i)=>String(this._fn(r,i)??'').length,this._name);}
  strContains(pat){return new Expr((r,i)=>String(this._fn(r,i)??'').includes(String(pat)),this._name);}
  strStartsWith(pfx){return new Expr((r,i)=>String(this._fn(r,i)??'').startsWith(String(pfx)),this._name);}
  strEndsWith(sfx){return new Expr((r,i)=>String(this._fn(r,i)??'').endsWith(String(sfx)),this._name);}
  strToLower(){return new Expr((r,i)=>String(this._fn(r,i)??'').toLowerCase(),this._name);}
  strToUpper(){return new Expr((r,i)=>String(this._fn(r,i)??'').toUpperCase(),this._name);}
  strSplit(sep){return new Expr((r,i)=>String(this._fn(r,i)??'').split(sep),this._name);}
  abs(){return new Expr((r,i)=>{const raw=this._fn(r,i);if(raw==null||raw===undefined)return null;const v=Number(raw);return Number.isFinite(v)?Math.abs(v):null;},this._name);}
  isIn(values){const set=new Set(values);return new Expr((r,i)=>set.has(this._fn(r,i)),this._name);}
  between(low,high){return this.ge(low).and(this.le(high));}
  fillNull(value){return new Expr((r,i)=>{const v=this._fn(r,i);return v==null?asExpr(value)._fn(r,i):v;},this._name);}
  round(decimals=0){const f=10**decimals;return new Expr((r,i)=>{const raw=this._fn(r,i);if(raw==null||raw===undefined)return null;const v=Number(raw);return Number.isFinite(v)?Math.round(v*f)/f:null;},this._name);}
  floor(){return new Expr((r,i)=>Math.floor(this._fn(r,i)),this._name);}
  ceil(){return new Expr((r,i)=>Math.ceil(this._fn(r,i)),this._name);}
  lower(){return new Expr((r,i)=>String(this._fn(r,i)??'').toLowerCase(),this._name);}
  upper(){return new Expr((r,i)=>String(this._fn(r,i)??'').toUpperCase(),this._name);}
  contains(text){return new Expr((r,i)=>String(this._fn(r,i)??'').includes(text),this._name);}
  isFinite(){return new Expr((r,i)=>Number.isFinite(Number(this._fn(r,i))),this._name);}
  sqrt(){return new Expr((r,i)=>Math.sqrt(this._fn(r,i)),this._name);}
  log(){return new Expr((r,i)=>Math.log(this._fn(r,i)),this._name);}
  exp(){return new Expr((r,i)=>Math.exp(this._fn(r,i)),this._name);}
  pow(exp){return this._binary(exp,(a,b)=>a**b);}
  clip(lo,hi){return new Expr((r,i)=>{const v=Number(this._fn(r,i));return Math.min(hi,Math.max(lo,v));},this._name);}
  startsWith(prefix){return new Expr((r,i)=>String(this._fn(r,i)??'').startsWith(prefix),this._name);}
  endsWith(suffix){return new Expr((r,i)=>String(this._fn(r,i)??'').endsWith(suffix),this._name);}
  replace(pattern,replacement){return new Expr((r,i)=>String(this._fn(r,i)??'').replace(pattern,replacement),this._name);}
  length(){return new Expr((r,i)=>String(this._fn(r,i)??'').length,this._name);}
  isNan(){return new Expr((r,i)=>Number.isNaN(Number(this._fn(r,i))),this._name);}
  /** Rolling mean over the last `window` rows (inclusive). Requires collect-time row list. */
  rollingMean(window=3){
    const w=Math.max(1,window|0);
    const self=this;
    return new Expr((r,i,rows)=>{
      // When evaluated via evaluateExpr, rows is available as third arg in some paths;
      // fall back to single-value if not provided.
      if(!Array.isArray(rows)) return Number(self._fn(r,i));
      const lo=Math.max(0,i-w+1);
      let s=0,c=0;
      for(let j=lo;j<=i;j++){const v=Number(self._fn(rows[j],j)); if(Number.isFinite(v)){s+=v;c++;}}
      return c?s/c:NaN;
    }, this._name);
  }
  lag(n=1){
    const self=this; const k=Math.max(0,n|0);
    return new Expr((r,i,rows)=>{
      if(!Array.isArray(rows)||i<k) return null;
      return self._fn(rows[i-k], i-k);
    }, this._name);
  }
  diff(n=1){
    const self=this; const k=Math.max(1,n|0);
    return new Expr((r,i,rows)=>{
      if(!Array.isArray(rows)||i<k) return null;
      return Number(self._fn(rows[i],i)) - Number(self._fn(rows[i-k], i-k));
    }, this._name);
  }
  cumsum(){
    const self=this;
    return new Expr((r,i,rows)=>{
      if(!Array.isArray(rows)) return Number(self._fn(r,i));
      let s=0;
      for(let j=0;j<=i;j++){const v=Number(self._fn(rows[j],j)); if(Number.isFinite(v)) s+=v;}
      return s;
    }, this._name);
  }
  sum(){return aggregate(this,'sum');} mean(){return aggregate(this,'mean');}
  min(){return aggregate(this,'min');} max(){return aggregate(this,'max');} count(){return aggregate(this,'count');}
  std(){return aggregate(this,'std');} var(){return aggregate(this,'var');} median(){return aggregate(this,'median');}
  quantile(q=0.5){const e=aggregate(this,'quantile'); e._q=q; return e;}
  mode(){return aggregate(this,'mode');}
  isUnique(){return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return true;const v=this._fn(r,i);let c=0;for(let j=0;j<rows.length;j++)if(this._fn(rows[j],j)===v)c++;return c===1;},this._name);}
  isDuplicated(){return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return false;const v=this._fn(r,i);let c=0;for(let j=0;j<rows.length;j++)if(this._fn(rows[j],j)===v)c++;return c>1;},this._name);}
  nUnique(){return new Expr((rows)=>{if(!Array.isArray(rows))return 1;const s=new Set(rows.map((r,i)=>this._fn(r,i)));return s.size;},this._name);}
  strSlice(start,length=undefined){return new Expr((r,i)=>{const s=String(this._fn(r,i)??'');return length==null?s.slice(start):s.slice(start,start+length);},this._name);}
  strReplaceAll(pattern,replacement){return new Expr((r,i)=>String(this._fn(r,i)??'').split(pattern).join(replacement),this._name);}


}

function asExpr(x){return x instanceof Expr?x:lit(x);}
function aggregate(expr,op){return new Expr((rows)=>{const a=rows.map((r,i)=>expr._fn(r,i)).filter(v=>v!=null&&Number.isFinite(Number(v))).map(Number);if(op==='count')return a.length;if(!a.length)return NaN;if(op==='sum')return a.reduce((x,y)=>x+y,0);if(op==='mean')return a.reduce((x,y)=>x+y,0)/a.length;if(op==='min')return Math.min(...a);if(op==='max')return Math.max(...a);if(op==='std'||op==='var'){const m=a.reduce((x,y)=>x+y,0)/a.length;const v=a.reduce((s,x)=>s+(x-m)**2,0)/(a.length>1?a.length-1:1);return op==='var'?v:Math.sqrt(v);}if(op==='median'){const s=[...a].sort((x,y)=>x-y);const m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2;}if(op==='quantile'){const s=[...a].sort((x,y)=>x-y);const q=expr._q??0.5;const pos=(s.length-1)*q;const lo=Math.floor(pos),hi=Math.ceil(pos);return lo===hi?s[lo]:s[lo]*(hi-pos)+s[hi]*(pos-lo);}if(op==='mode'){const freq=new Map();let best=a[0],bc=0;for(const v of a){const c=(freq.get(v)||0)+1;freq.set(v,c);if(c>bc){bc=c;best=v;}}return best;}return NaN;},expr._name);}
export const col=name=>new Expr(r=>r[name],name);
export const lit=value=>new Expr(()=>value);
export const when=condition=>({then:value=>({otherwise:other=>new Expr((r,i)=>asExpr(condition)._fn(r,i)?asExpr(value)._fn(r,i):asExpr(other)._fn(r,i))})});
function records(df){return df.toRecords();}
function evaluateExpr(expr, rows, name){return rows.map((r,i)=>expr._fn(r,i,rows));}
/** Lazy frame: build a plan, then collect(). */
export class LazyFrame {
  constructor(source, ops=[]){this._source=source;this._ops=ops;}
  _add(op){return new LazyFrame(this._source,[...this._ops,op]);}
  select(...items){items=items.flat();return this._add({type:'select',items});}
  filter(predicate){if(typeof predicate!=='function'&&!(predicate instanceof Expr))throw new TypeError('filter expects a function or Expr');return this._add({type:'filter',predicate});}
  withColumns(...items){return this._add({type:'with',items:items.flat()});}
  withColumn(name,expr){return this.withColumns(expr instanceof Expr?expr.alias(name):new Expr(()=>expr,name));}
  drop(...names){return this._add({type:'drop',names:names.flat()});}
  sort(by,options={}){return this._add({type:'sort',by:Array.isArray(by)?by:[by],descending:options.descending??false});}
  limit(n){if(!Number.isInteger(n)||n<0)throw new RangeError('limit must be a non-negative integer');return this._add({type:'limit',n});}
  head(n=5){return this.limit(n);}
  tail(n=5){return this._add({type:'tail',n});}
  slice(offset,length){return this._add({type:'slice',offset,length});}
  dropNulls(subset=null){return this._add({type:'dropNulls',subset});}
  sample(n,{seed=42}={}){return this._add({type:'sample',n,seed});}

  unique(subset=null){return this._add({type:'unique',subset});}
  join(other,{on,leftOn=on,rightOn=on,how='inner',suffixes=['_x','_y']}={}){return this._add({type:'join',other,on,leftOn,rightOn,how,suffixes});}
  joinAsof(other,{leftOn,rightOn,on,strategy='backward',tolerance=Infinity}={}){return this._add({type:'joinAsof',other,leftOn:leftOn??on,rightOn:rightOn??on,strategy,tolerance});}
  reverse(){return this._add({type:'reverse'});}
  rename(mapping){return this._add({type:'rename',mapping});}
  withRowCount(name='row_nr'){return this._add({type:'withRowCount',name});}
  melt({idVars=[],valueVars=null,variableName='variable',valueName='value'}={}){return this._add({type:'melt',idVars,valueVars,variableName,valueName});}
  unpivot(opts={}){return this.melt(opts);}
  groupBy(...by){return new LazyGroupBy(this,by.flat());}
  collect(){
    let df=this._source instanceof DataFrame?this._source:new DataFrame(this._source);
    for(const op of this._ops){
      const rows=records(df);
      if(op.type==='filter')df=df.filter((r,i)=>op.predicate instanceof Expr?Boolean(op.predicate._fn(r,i)):Boolean(op.predicate(r,i)));
      else if(op.type==='select'){const out={};for(const item of op.items){if(typeof item==='string')out[item]=df.get(item).toArray();else if(item instanceof Expr){const name=item._name??`column_${Object.keys(out).length}`;out[name]=evaluateExpr(item,rows,name);}else throw new TypeError('select items must be column names or expressions');}df=new DataFrame(out);}
      else if(op.type==='with'){const out=Object.fromEntries(df.columns.map(c=>[c,df.get(c).toArray()]));for(const e of op.items){if(!(e instanceof Expr)||!e._name)throw new TypeError('withColumns expressions require alias(name)');out[e._name]=evaluateExpr(e,rows,e._name);}df=new DataFrame(out,{index:df.index});}
      else if(op.type==='drop')df=df.drop(op.names);
      else if(op.type==='sort'){const by=op.by.map(x=>typeof x==='string'?x:x._name);df=df.sortValues(by,!op.descending);}
      else if(op.type==='limit')df=df.head(op.n);
      else if(op.type==='tail')df=df.tail(op.n);
      else if(op.type==='slice'){const a=Math.max(0,op.offset|0);const b=op.length==null?df.length:a+Math.max(0,op.length|0);df=df._take?df._take(a,b):df.head(df.length). _takeIds?.(Array.from({length:Math.min(df.length,b)-a},(_,i)=>a+i))||df;}
      else if(op.type==='dropNulls'){const cols=op.subset??df.columns;const rows=[];for(let i=0;i<df.length;i++){let ok=true;for(const c of cols){const v=df.get(c).at(i);if(v==null||(typeof v==='number'&&Number.isNaN(v))){ok=false;break;}}if(ok)rows.push(i);}df=df._takeIds(rows);}
      else if(op.type==='sample'){let seed=(op.seed>>>0)||1;const rand=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/0x100000000;};const ix=Array.from({length:df.length},(_,i)=>i);for(let i=ix.length-1;i>0;i--){const j=(rand()*(i+1))|0;[ix[i],ix[j]]=[ix[j],ix[i]];}df=df._takeIds(ix.slice(0,Math.min(op.n,ix.length)));}
      else if(op.type==='unique')df=df.dropDuplicates(op.subset??df.columns);
      else if(op.type==='join')df=df.join(op.other instanceof DataFrame?op.other:new DataFrame(op.other),op);
      else if(op.type==='joinAsof'){const right=op.other instanceof DataFrame?op.other:new DataFrame(op.other);df=typeof df.mergeAsOf==='function'?df.mergeAsOf(right,{leftOn:op.leftOn,rightOn:op.rightOn,direction:op.strategy,tolerance:op.tolerance}):mergeAsOf(df,right,{leftOn:op.leftOn,rightOn:op.rightOn,direction:op.strategy,tolerance:op.tolerance});}
      else if(op.type==='reverse')df=df._takeIds(Array.from({length:df.length},(_,i)=>df.length-1-i));
      else if(op.type==='rename'){const data={};for(const c of df.columns){const nn=op.mapping[c]??c;data[nn]=df.get(c).toArray();}df=new DataFrame(data,{index:df.index});}
      else if(op.type==='withRowCount'){const data=Object.fromEntries(df.columns.map(c=>[c,df.get(c).toArray()]));data[op.name]=Array.from({length:df.length},(_,i)=>i);df=new DataFrame(data,{index:df.index});}
      else if(op.type==='melt'){const idVars=op.idVars??[];const valueVars=op.valueVars??df.columns.filter(c=>!idVars.includes(c));const rows=[];for(let i=0;i<df.length;i++){const base={};for(const id of idVars)base[id]=df.get(id).at(i);for(const vv of valueVars){rows.push({...base,[op.variableName]:vv,[op.valueName]:df.get(vv).at(i)});}}df=new DataFrame(rows);}
      else if(op.type==='groupAgg')df=df.groupBy(op.by).agg(op.spec);
    }
    return df;
  }
  collectAsync(){return Promise.resolve(this.collect());}
  explain(){return ['SCAN '+(this._source.constructor?.name??'DataFrame'),...this._ops.map(o=>o.type.toUpperCase())].join('\n');}
}
class LazyGroupBy {
  constructor(lazy,by){this.lazy=lazy;this.by=by;}
  agg(spec){return this.lazy._add({type:'groupAgg',by:this.by,spec});}
  sum(){const df=this.lazy._source instanceof DataFrame?this.lazy._source:new DataFrame(this.lazy._source);return this.agg(Object.fromEntries(df.columns.filter(c=>!this.by.includes(c)).map(c=>[c,'sum'])));}
  mean(){const df=this.lazy._source instanceof DataFrame?this.lazy._source:new DataFrame(this.lazy._source);return this.agg(Object.fromEntries(df.columns.filter(c=>!this.by.includes(c)).map(c=>[c,'mean'])));}
}
export const lazy=df=>new LazyFrame(df);
export const fromRecords=rows=>new DataFrame(rows);
export const readCsv=(text,options)=>DataFrame.readCSV(text,options);
export const polars=Object.freeze({DataFrame,Series,LazyFrame,Expr,col,lit,when,lazy,fromRecords,readCsv,concat,join:merge});
export default polars;
