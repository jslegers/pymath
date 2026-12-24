import { DataFrame } from './dataframe.js';

/** Async CSV reader for large inputs. Chunks are bounded by chunkSize; quoted multiline fields are unsupported. */
export async function* readCSVChunks(source, { chunkSize=50_000, delimiter=',', header=true, parseDates=false }={}) {
  if (!Number.isInteger(chunkSize) || chunkSize < 1) throw new RangeError('chunkSize must be positive');
  const decoder = new TextDecoder(); let pending='', columns=null, rows=[];
  const parseLine = line => {
    const out=[]; let value='', quoted=false;
    for(let i=0;i<line.length;i++){const c=line[i];if(c==='"'&&quoted&&line[i+1]==='"'){value+='"';i++;}else if(c==='"')quoted=!quoted;else if(c===delimiter&&!quoted){out.push(value);value='';}else value+=c;}
    out.push(value); return out;
  };
  const consume = function* (line) {
    if(columns===null){const first=parseLine(line);columns=header?first:first.map((_,i)=>String(i));if(!header) rows.push(first);}
    else rows.push(parseLine(line));
    if(rows.length>=chunkSize){const batch=rows;rows=[];const records=batch.map(row=>Object.fromEntries(columns.map((c,i)=>{let v=row[i]??'';v=v===''?null:(Number.isFinite(Number(v))?Number(v):v);if(parseDates&&typeof v==='string'&&/^\d{4}-\d\d-\d\d/.test(v)&&Number.isFinite(Date.parse(v)))v=new Date(v);return[c,v];})));yield new DataFrame(records,{columns});}
  };
  const iterable = typeof source?.getReader==='function' ? (async function*(){const r=source.getReader();try{while(true){const {value,done}=await r.read();if(done)break;yield value;}}finally{r.releaseLock?.();}})() : source;
  if(!iterable?.[Symbol.asyncIterator]&&!iterable?.[Symbol.iterator]) throw new TypeError('source must be an async iterable, iterable, or ReadableStream');
  for await (const chunk of iterable) { pending+=typeof chunk==='string'?chunk:decoder.decode(chunk,{stream:true}); let pos; while((pos=pending.indexOf('\n'))>=0){let line=pending.slice(0,pos);pending=pending.slice(pos+1);if(line.endsWith('\r'))line=line.slice(0,-1);if(line)yield* consume(line);} }
  pending+=decoder.decode(); if(pending.trim())yield* consume(pending.replace(/\r$/,''));
  if(rows.length){const records=rows.map(row=>Object.fromEntries(columns.map((c,i)=>{let v=row[i]??'';v=v===''?null:(Number.isFinite(Number(v))?Number(v):v);if(parseDates&&typeof v==='string'&&/^\d{4}-\d\d-\d\d/.test(v)&&Number.isFinite(Date.parse(v)))v=new Date(v);return[c,v];})));yield new DataFrame(records,{columns});}
}

export async function* writeCSVChunks(frame,{chunkSize=50_000,header=true}={}) { yield* frame.toCSVChunks({chunkSize,header}); }
