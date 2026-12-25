# Polars-inspired lazy API

> Harmonized API reference. Source of truth: JSDoc and exports in `src/science/polars.js`.

Expr, LazyFrame, col/lit/when, lazy collect.

## Module `src/science/polars.js`

Polars-inspired columnar query API. LazyFrame defers operations until collect(). Expressions are immutable and evaluate once per row; no external dependency required.

### Exports

- `Expr`
- `LazyFrame`
- `col`
- `fromRecords`
- `lazy`
- `lit`
- `polars`
- `readCsv`
- `when`

### Documented symbols (from JSDoc)

#### `Expr`

Polars-inspired columnar query API. LazyFrame defers operations until collect(). Expressions are immutable and evaluate once per row; no external dependency required. / import { DataFrame, Series, concat, merge, mergeAsOf } from './dataframe.js'; /** Lazy expression node; methods return new Expr for chaining.

#### `LazyFrame`

Rolling mean over the last `window` rows (inclusive). Requires collect-time row list. */ rollingMean(window=3){ const w=Math.max(1,window|0); const self=this; return new Expr((r,i,rows)=>{ // When evaluated via evaluateExpr, rows is available as third arg in some paths; // fall back to single-value if not provided. if(!Array.isArray(rows)) return Number(self._fn(r,i)); const lo=Math.max(0,i-w+1); let s=0,c=0; for(let j=lo;j<=i;j++){const v=Number(self._fn(rows[j],j)); if(Number.isFinite(v)){s+=v;c++;}} return c?s/c:NaN; }, this._name); } lag(n=1){ const self=this; const k=Math.max(0,n|0); return new Expr((r,i,rows)=>{ if(!Array.isArray(rows)||i<k) return null; return self._fn(rows[i-k], i-k); }, this._name); } diff(n=1){ const self=this; const k=Math.max(1,n|0); return new Expr((r,i,rows)=>{ if(!Array.isArray(rows)||i<k) return null; return Number(self._fn(rows[i],i)) - Number(self._fn(rows[i-k], i-k)); }, this._name); } cumsum(){ const self=this; return new Expr((r,i,rows)=>{ if(!Array.isArray(rows)) return Number(self._fn(r,i)); let s=0; for(let j=0;j<=i;j++){const v=Number(self._fn(rows[j],j)); if(Number.isFinite(v)) s+=v;} return s; }, this._name); } sum(){return aggregate(this,'sum');} mean(){return aggregate(this,'mean');} min(){return aggregate(this,'min');} max(){return aggregate(this,'max');} count(){return aggregate(this,'count');} std(){return aggregate(this,'std');} var(){return aggregate(this,'var');} median(){return aggregate(this,'median');} quantile(q=0.5){const e=aggregate(this,'quantile'); e._q=q; return e;} mode(){return aggregate(this,'mode');} isUnique(){return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return true;const v=this._fn(r,i);let c=0;for(let j=0;j<rows.length;j++)if(this._fn(rows[j],j)===v)c++;return c===1;},this._name);} isDuplicated(){return new Expr((r,i,rows)=>{if(!Array.isArray(rows))return false;const v=this._fn(r,i);let c=0;for(let j=0;j<rows.length;j++)if(this._fn(rows[j],j)===v)c++;return c>1;},this._name);} nUnique(){return new Expr((rows)=>{if(!Array.isArray(rows))return 1;const s=new Set(rows.map((r,i)=>this._fn(r,i)));return s.size;},this._name);} strSlice(start,length=undefined){return new Expr((r,i)=>{const s=String(this._fn(r,i)??'');return length==null?s.slice(start):s.slice(start,start+length);},this._name);} strReplaceAll(pattern,replacement){return new Expr((r,i)=>String(this._fn(r,i)??'').split(pattern).join(replacement),this._name);} } function asExpr(x){return x instanceof Expr?x:lit(x);} function aggregate(expr,op){return new Expr((rows)=>{const a=rows.map((r,i)=>expr._fn(r,i)).filter(v=>v!=null&&Number.isFinite(Number(v))).map(Number);if(op==='count')return a.length;if(!a.length)return NaN;if(op==='sum')return a.reduce((x,y)=>x+y,0);if(op==='mean')return a.reduce((x,y)=>x+y,0)/a.length;if(op==='min')return Math.min(...a);if(op==='max')return Math.max(...a);if(op==='std'||op==='var'){const m=a.reduce((x,y)=>x+y,0)/a.length;const v=a.reduce((s,x)=>s+(x-m)**2,0)/(a.length>1?a.length-1:1);return op==='var'?v:Math.sqrt(v);}if(op==='median'){const s=[...a].sort((x,y)=>x-y);const m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2;}if(op==='quantile'){const s=[...a].sort((x,y)=>x-y);const q=expr._q??0.5;const pos=(s.length-1)*q;const lo=Math.floor(pos),hi=Math.ceil(pos);return lo===hi?s[lo]:s[lo]*(hi-pos)+s[hi]*(pos-lo);}if(op==='mode'){const freq=new Map();let best=a[0],bc=0;for(const v of a){const c=(freq.get(v)||0)+1;freq.set(v,c);if(c>bc){bc=c;best=v;}}return best;}return NaN;},expr._name);} export const col=name=>new Expr(r=>r[name],name); export const lit=value=>new Expr(()=>value); export const when=condition=>({then:value=>({otherwise:other=>new Expr((r,i)=>asExpr(condition)._fn(r,i)?asExpr(value)._fn(r,i):asExpr(other)._fn(r,i))})}); function records(df){return df.toRecords();} function evaluateExpr(expr, rows, name){return rows.map((r,i)=>expr._fn(r,i,rows));} /** Lazy frame: build a plan, then collect().

## Import

```js
import { Expr, LazyFrame, col, lit, when, lazy, polars } from 'pymath/polars';
```

## See also

- [API index](./README.md)
- [Upstream compatibility](../UPSTREAM-COMPATIBILITY.md)
