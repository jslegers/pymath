/** Optional Apache Arrow IPC bridge. Install `apache-arrow` to enable IPC encoding/decoding. */
import {DataFrame} from './dataframe.js';
export async function toArrowIPC(frame,{format='file'}={}){const arrow=await import('apache-arrow').catch(()=>null);if(!arrow)throw new Error('Arrow IPC requires the optional `apache-arrow` package (npm install apache-arrow)');if(!(frame instanceof DataFrame))frame=new DataFrame(frame);const columns={};for(const c of frame.columns)columns[c]=frame.get(c).toArray().map(v=>v instanceof Date?v.toISOString():v);const table=arrow.tableFromArrays(columns);return arrow.tableToIPC(table,format);}
export async function fromArrowIPC(bytes){const arrow=await import('apache-arrow').catch(()=>null);if(!arrow)throw new Error('Arrow IPC requires the optional `apache-arrow` package (npm install apache-arrow)');const table=arrow.tableFromIPC(bytes);const columns={};for(const field of table.schema.fields)columns[field.name]=table.getChild(field.name).toArray();return new DataFrame(columns);}

/** Encode bounded DataFrame batches as Arrow IPC payloads; each yielded batch is independently readable. */
export async function* toArrowIPCChunks(source, { chunkSize = 65536, format = 'stream' } = {}) {
  if (!Number.isInteger(chunkSize) || chunkSize < 1) throw new RangeError('chunkSize must be positive');
  const { readCSVChunks } = await import('./out_of_core.js');
  const { DataFrame } = await import('./dataframe.js');
  const arrow = await import('apache-arrow').catch(() => null);
  if (!arrow) throw new Error('Arrow IPC requires the optional `apache-arrow` package (npm install apache-arrow)');
  const batches = source instanceof DataFrame ? (async function*(){ for(let i=0;i<source.length;i+=chunkSize) yield source._take(i,Math.min(source.length,i+chunkSize)); })() : readCSVChunks(source,{chunkSize});
  for await (const frame of batches) {
    const columns={}; for(const c of frame.columns) columns[c]=frame.get(c).toArray().map(v=>v instanceof Date?v.toISOString():v);
    const table=arrow.tableFromArrays(columns);
    yield arrow.tableToIPC(table,format);
  }
}

/** Decode a sequence of independently encoded Arrow IPC batches as DataFrames. */
export async function* fromArrowIPCChunks(chunks) {
  const { DataFrame } = await import('./dataframe.js');
  const arrow = await import('apache-arrow').catch(() => null);
  if (!arrow) throw new Error('Arrow IPC requires the optional `apache-arrow` package (npm install apache-arrow)');
  for await (const bytes of chunks) {
    const table=arrow.tableFromIPC(bytes), columns={};
    for(const field of table.schema.fields) columns[field.name]=table.getChild(field.name).toArray();
    yield new DataFrame(columns);
  }
}

/** Yield Apache Arrow RecordBatch objects, preserving bounded batch boundaries. */
export async function* toArrowRecordBatches(source, { chunkSize = 65536 } = {}) {
  const arrow = await import('apache-arrow').catch(() => null);
  if (!arrow) throw new Error('Arrow RecordBatch streaming requires `apache-arrow` (npm install apache-arrow)');
  const { DataFrame } = await import('./dataframe.js');
  const { readCSVChunks } = await import('./out_of_core.js');
  const batches = source instanceof DataFrame
    ? (async function* () { for (let i=0;i<source.length;i+=chunkSize) yield source._take(i, Math.min(source.length,i+chunkSize)); })()
    : readCSVChunks(source, { chunkSize });
  for await (const frame of batches) {
    const columns = {};
    for (const name of frame.columns) columns[name] = frame.get(name).toArray();
    const table = arrow.tableFromArrays(columns);
    for (const batch of table.batches) yield batch;
  }
}

/** Consume Arrow RecordBatch values as bounded DataFrame chunks. */
export async function* fromArrowRecordBatches(batches) {
  const { DataFrame } = await import('./dataframe.js');
  for await (const batch of batches) {
    const columns = {};
    for (const field of batch.schema.fields) columns[field.name] = Array.from(batch.getChild(field.name) ?? []);
    yield new DataFrame(columns);
  }
}
