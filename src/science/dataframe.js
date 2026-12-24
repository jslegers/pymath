/** Lightweight pandas-inspired Series/DataFrame utilities (not full pandas). */
const asRows = data => {
  if (data instanceof DataFrame) return data.toRecords();
  if (Array.isArray(data)) return data.map((r, i) => Array.isArray(r) ? r : (r && typeof r === 'object' ? r : { value: r }));
  if (data && typeof data === 'object') {
    const keys = Object.keys(data), n = Math.max(0, ...keys.map(k => data[k]?.length ?? 0));
    return Array.from({length:n}, (_,i)=>Object.fromEntries(keys.map(k=>[k,data[k]?.[i]])));
  }
  throw new TypeError('DataFrame expects records or a column-oriented object');
};
export class Series {
  constructor(values = [], options = {}) { this.values = Array.from(values); this.name = options.name ?? null; this.index = options.index ? [...options.index] : this.values.map((_,i)=>i); if(this.index.length!==this.values.length) throw new RangeError('index length mismatch'); }
  get length(){return this.values.length;} get size(){return this.length;}
  at(i){return this.values[i<0?this.length+i:i];}
  toArray(){return [...this.values];} tolist(){return this.toArray();}
  map(fn){return new Series(this.values.map((v,i)=>fn(v,this.index[i])),{name:this.name,index:this.index});}
  filter(fn){const ix=this.values.map((v,i)=>fn(v,this.index[i])?i:-1).filter(i=>i>=0);return new Series(ix.map(i=>this.values[i]),{name:this.name,index:ix.map(i=>this.index[i])});}
  sum(){return this.values.reduce((a,b)=>a+(Number(b)||0),0);} mean(){return this.length?this.sum()/this.length:NaN;}
  min(){return this.values.length?this.values.reduce((a,b)=>a<b?a:b):undefined;} max(){return this.values.length?this.values.reduce((a,b)=>a>b?a:b):undefined;}
  unique(){return [...new Set(this.values)];} valueCounts(){const m=new Map();for(const v of this.values)m.set(v,(m.get(v)||0)+1);return m;}
  sortValues(ascending=true){return new Series(this.values.map((v,i)=>({v,i})).sort((a,b)=>(a.v>b.v?1:a.v<b.v?-1:0)*(ascending?1:-1)).map(x=>x.v),{name:this.name});}
  toJSON(){return this.toArray();} [Symbol.iterator](){return this.values[Symbol.iterator]();}
}
export class DataFrame {
  constructor(data = [], options = {}) {
    const rows=asRows(data); this.columns=options.columns?[...options.columns]:(rows.length&& !Array.isArray(rows[0])?Object.keys(rows[0]):Array.from({length:rows[0]?.length??0},(_,i)=>String(i)));
    this.index=options.index?[...options.index]:rows.map((_,i)=>i); if(this.index.length!==rows.length)throw new RangeError('index length mismatch');
    this._rows=rows.map(r=>Array.isArray(r)?this.columns.map((_,i)=>r[i]??null):this.columns.map(c=>r[c]??null));
  }
  get shape(){return [this._rows.length,this.columns.length];} get length(){return this._rows.length;} get empty(){return !this.length||!this.columns.length;}
  get(column){const j=this.columns.indexOf(column);if(j<0)throw new RangeError(`unknown column: ${column}`);return new Series(this._rows.map(r=>r[j]),{name:column,index:this.index});}
  set(column, values){const vals=values instanceof Series?values.toArray():Array.from(values);if(vals.length!==this.length)throw new RangeError('column length mismatch');let j=this.columns.indexOf(column);if(j<0){j=this.columns.length;this.columns.push(column);for(const r of this._rows)r.push(null);}this._rows.forEach((r,i)=>r[j]=vals[i]);return this;}
  select(columns){columns=Array.isArray(columns)?columns:[columns];return new DataFrame(this._rows.map(r=>columns.map(c=>r[this.columns.indexOf(c)])),{columns,index:this.index});}
  drop(columns){const gone=new Set(Array.isArray(columns)?columns:[columns]);return this.select(this.columns.filter(c=>!gone.has(c)));}
  head(n=5){return this._take(Math.max(0,n));} tail(n=5){return this._take(Math.max(0,this.length-n),this.length);}
  _take(start,end=this.length){return new DataFrame(this._rows.slice(start,end),{columns:this.columns,index:this.index.slice(start,end)});}
  filter(fn){const ids=this._rows.map((r,i)=>fn(Object.fromEntries(this.columns.map((c,j)=>[c,r[j]])),this.index[i])?i:-1).filter(i=>i>=0);return new DataFrame(ids.map(i=>this._rows[i]),{columns:this.columns,index:ids.map(i=>this.index[i])});}
  sortValues(by,ascending=true){const keys=Array.isArray(by)?by:[by], js=keys.map(k=>this.columns.indexOf(k));if(js.some(j=>j<0))throw new RangeError('unknown sort column');const ids=this._rows.map((_,i)=>i).sort((a,b)=>{for(const j of js){const x=this._rows[a][j],y=this._rows[b][j];if(x!==y)return (x>y?1:-1)*(ascending?1:-1);}return a-b;});return new DataFrame(ids.map(i=>this._rows[i]),{columns:this.columns,index:ids.map(i=>this.index[i])});}
  describe(){const out={};for(let j=0;j<this.columns.length;j++){const v=this._rows.map(r=>Number(r[j])).filter(Number.isFinite).sort((a,b)=>a-b);if(!v.length)continue;const q=p=>v[Math.min(v.length-1,Math.floor((v.length-1)*p))];const mean=v.reduce((a,b)=>a+b,0)/v.length;out[this.columns[j]]={count:v.length,mean,min:v[0],'25%':q(.25),'50%':q(.5),'75%':q(.75),max:v.at(-1)};}return new DataFrame(Object.entries(out).map(([k,v])=>({stat:k,...v})));}
  groupBy(column){const j=this.columns.indexOf(column);if(j<0)throw new RangeError(`unknown column: ${column}`);const groups=new Map();this._rows.forEach((r,i)=>{const k=r[j];if(!groups.has(k))groups.set(k,[]);groups.get(k).push({...Object.fromEntries(this.columns.map((c,x)=>[c,r[x]])),__index:this.index[i]});});return new GroupBy(groups,this.columns,column);}
  toRecords(){return this._rows.map((r,i)=>Object.fromEntries(this.columns.map((c,j)=>[c,r[j]])));}
  toArray(){return this._rows.map(r=>[...r]);} toJSON(){return this.toRecords();}
  toCSV(){const esc=v=>{const s=v==null?'':String(v);return /[",\n]/.test(s)?`"${s.replaceAll('"','""')}"`:s;};return [this.columns,...this._rows].map(r=>r.map(esc).join(',')).join('\n');}
  static readCSV(text,{header=true}={}){const lines=String(text).trim().split(/\r?\n/);const parse=s=>{const a=[];let v='',q=false;for(let i=0;i<s.length;i++){const c=s[i];if(c==='"'&&q&&s[i+1]==='"'){v+='"';i++;}else if(c==='"')q=!q;else if(c===','&&!q){a.push(v);v='';}else v+=c;}a.push(v);return a;};const rows=lines.map(parse);const cols=header?rows.shift():rows[0].map((_,i)=>String(i));return new DataFrame(rows.map(r=>Object.fromEntries(cols.map((c,i)=>[c,coerce(r[i])]))),{columns:cols});}
}
const coerce=s=>s===''?null:(s!==undefined&&s.trim()!==''&&Number.isFinite(Number(s))?Number(s):s);
class GroupBy {
  constructor(groups,columns,groupColumn){this.groups=groups;this.columns=columns;this.groupColumn=groupColumn;}
  agg(spec){const out=[];for(const [key,rows] of this.groups){const rec={ [this.groupColumn]:key };for(const [col,ops] of Object.entries(spec)){const vals=rows.map(r=>Number(r[col])).filter(Number.isFinite);for(const op of (Array.isArray(ops)?ops:[ops])){const v=op==='sum'?vals.reduce((a,b)=>a+b,0):op==='mean'?(vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:NaN):op==='min'?Math.min(...vals):op==='max'?Math.max(...vals):op==='count'?vals.length:NaN;rec[`${col}_${op}`]=v;}}out.push(rec);}return new DataFrame(out);}
  sum(){return this.agg(Object.fromEntries(this.columns.slice(1).map(c=>[c,'sum'])));} mean(){return this.agg(Object.fromEntries(this.columns.slice(1).map(c=>[c,'mean'])));}
}
export function readCSV(text,options){return DataFrame.readCSV(text,options);}
export function concat(frames){if(!frames.length)return new DataFrame();const cols=[...new Set(frames.flatMap(f=>f.columns))];return new DataFrame(frames.flatMap(f=>f.toRecords().map(r=>Object.fromEntries(cols.map(c=>[c,r[c]??null])))),{columns:cols});}
export function merge(left,right,{on,how='inner',suffixes=['_x','_y']}={}){const keys=Array.isArray(on)?on:[on];if(!keys[0])throw new TypeError('merge requires on');const rightMap=new Map();for(const r of right.toRecords()){const k=JSON.stringify(keys.map(x=>r[x]));if(!rightMap.has(k))rightMap.set(k,[]);rightMap.get(k).push(r);}const out=[];for(const l of left.toRecords()){const matches=rightMap.get(JSON.stringify(keys.map(x=>l[x])))??[];if(matches.length)for(const r of matches)out.push({...l,...Object.fromEntries(Object.entries(r).map(([k,v])=>[k,k in l&&!keys.includes(k)?k+suffixes[1]:k,v]))});else if(how==='left'||how==='outer')out.push(l);}if(how==='outer')for(const r of right.toRecords())if(!left.toRecords().some(l=>keys.every(k=>l[k]===r[k])))out.push(r);return new DataFrame(out);}
export const pandas=Object.freeze({DataFrame,Series,readCSV,concat,merge});
export default pandas;
