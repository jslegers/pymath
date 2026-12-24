import {asarray,encodeNPY,decodeNPY} from './ndarray.js';
import {DataFrame} from './dataframe.js';
/** JSON encoding preserves typed array metadata and Date values. */
export function encodeArrayJSON(value){const a=asarray(value);return JSON.stringify({format:'pymath-array-v1',dtype:a.dtype,shape:a.shape,data:Array.from({length:a.size},(_,i)=>{const v=a._valueAtFlat(i);return Number.isNaN(v)?{$number:'NaN'}:v===Infinity?{$number:'Infinity'}:v===-Infinity?{$number:'-Infinity'}:v;})});}
export function decodeArrayJSON(text){const o=typeof text==='string'?JSON.parse(text):text;if(o?.format!=='pymath-array-v1'||!Array.isArray(o.shape)||!Array.isArray(o.data))throw new TypeError('invalid pymath array JSON');const data=o.data.map(v=>v&&v.$number==='NaN'?NaN:v&&v.$number==='Infinity'?Infinity:v&&v.$number==='-Infinity'?-Infinity:v);return asarray(data,o.dtype).reshape(o.shape);}
export function encodeDataFrameJSON(df,{orient='records'}={}){if(!(df instanceof DataFrame))df=new DataFrame(df);if(orient==='records')return JSON.stringify(df.toRecords().map(r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,v instanceof Date?{$date:v.toISOString()}:v]))));if(orient==='columns')return JSON.stringify({columns:df.columns,index:df.index,data:df.toArrowTable().columns});throw new TypeError('orient must be records or columns');}
export function decodeDataFrameJSON(text){const o=JSON.parse(text,(_,v)=>v&&typeof v==='object'&&'$date'in v?new Date(v.$date):v);if(o&&typeof o==='object'&&!Array.isArray(o)&&Array.isArray(o.columns)&&o.data&&typeof o.data==='object'){return DataFrame.fromArrowTable({columns:o.data,index:o.index});}return new DataFrame(o);}
export {encodeNPY,decodeNPY};
export function toArrowInterchange(df){if(!(df instanceof DataFrame))df=new DataFrame(df);return df.toArrowTable();}
export function fromArrowInterchange(table){return DataFrame.fromArrowTable(table);}
