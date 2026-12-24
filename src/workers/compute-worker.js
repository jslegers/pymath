/** Browser Web Worker message handler dispatching hypotBatch and polynomialBatch operations. */
import { hypotBatch, polynomialBatch } from "../wasm/backend.js";

self.onmessage = async e => {
  const { id, operation, values, coefficients, xs, transferResult = false } = e.data;
  try {
    let result;
    if (operation === "hypotBatch") {
      result = await hypotBatch(values);
    } else if (operation === "polynomialBatch") {
      result = await polynomialBatch(coefficients, xs);
    } else if (operation === "groupByPartial") {
      const groups = new Map();
      for (const row of values ?? []) {
        const key = (e.data.keys ?? []).map(k => row[k]), id = JSON.stringify(key);
        let g = groups.get(id);
        if (!g) { g = { key, metrics: {} }; for (const [col, ops] of Object.entries(e.data.aggregations ?? {})) for (const op of (Array.isArray(ops) ? ops : [ops])) g.metrics[`${col}:${op}`] = { sum: 0, count: 0, min: Infinity, max: -Infinity }; groups.set(id, g); }
        for (const [col, ops] of Object.entries(e.data.aggregations ?? {})) { const v=row[col]; if(v==null||!Number.isFinite(Number(v)))continue; for(const op of(Array.isArray(ops)?ops:[ops])){const m=g.metrics[`${col}:${op}`],n=Number(v);m.sum+=n;m.count++;m.min=Math.min(m.min,n);m.max=Math.max(m.max,n);} }
      }
      result = [...groups.values()];
    } else if (operation === "partitionJoin") {
      const left = values ?? [], right = e.data.right ?? [], lk = e.data.leftOn ?? [], rk = e.data.rightOn ?? [];
      const how = e.data.how ?? "inner", suffixes = e.data.suffixes ?? ["_x", "_y"], indicator = Boolean(e.data.indicator);
      const key = (row, cols) => { const values=cols.map(c => row[c]); if(values.some(v=>v==null||(typeof v==='number'&&Number.isNaN(v))))return null; return JSON.stringify(values.map(v=>v instanceof Date?v.getTime():v)); };
      const index = new Map(); right.forEach((r,i) => { const k=key(r,rk); if(k===null)return; if(!index.has(k))index.set(k,[]); index.get(k).push({r,i}); });
      const used=new Set(), out=[];
      const combine=(l,r,tag)=>{const row={...l};for(const [k,v] of Object.entries(r??{})){if(lk.includes(k)&&rk.includes(k))continue;row[k in row?k+suffixes[1]:k]=v;}if(indicator)row._merge=tag;return row;};
      for(const l of left){const lkValue=key(l,lk),matches=lkValue===null?[]:(index.get(lkValue)??[]);if(matches.length)for(const m of matches){used.add(m.i);out.push(combine(l,m.r,"both"));}else if(how==="left"||how==="outer")out.push(combine(l,null,"left_only"));}
      if(how==="right"||how==="outer")right.forEach((r,i)=>{if(!used.has(i))out.push(combine(Object.fromEntries((e.data.leftColumns??[]).map(c=>[c,null])),r,"right_only"));});
      result=out;
    } else {
      throw new Error("unknown operation");
    }
    if (transferResult && ArrayBuffer.isView(result) && result.buffer instanceof ArrayBuffer) {
      self.postMessage({ id, result }, [result.buffer]);
    } else {
      self.postMessage({ id, result });
    }
  } catch (err) {
    self.postMessage({ id, error: { message: err.message, name: err.name } });
  }
};
