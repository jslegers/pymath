/** Optional Parquet bridge. The adapter boundary keeps Parquet engines optional and explicit. */
let parquetAdapter = null;
export function registerParquetAdapter(adapter) {
  if (!adapter || typeof adapter.readBatches !== 'function' || typeof adapter.writeBatches !== 'function')
    throw new TypeError('Parquet adapter must implement readBatches(source, options) and writeBatches(batches, options)');
  parquetAdapter = adapter;
  return true;
}
export function clearParquetAdapter() { parquetAdapter = null; }
function requireAdapter() { if (!parquetAdapter) throw new Error('Parquet support requires a registered engine adapter; install/configure a Parquet engine and call registerParquetAdapter().'); return parquetAdapter; }
export async function* readParquetBatches(source, options = {}) {
  const adapter = requireAdapter();
  const { DataFrame } = await import('./dataframe.js');
  for await (const batch of adapter.readBatches(source, options)) yield batch instanceof DataFrame ? batch : new DataFrame(batch);
}
export async function writeParquetBatches(batches, options = {}) {
  return requireAdapter().writeBatches(batches, options);
}

/**
 * Create a Node.js adapter backed by the optional `parquetjs-lite` package.
 * The adapter reads Parquet buffers and writes a Parquet buffer from DataFrame batches.
 */
export async function createParquetJsAdapter() {
  const loaded = await import('parquetjs-lite').catch(() => null);
  const parquet = loaded?.default ?? loaded;
  if (!parquet?.ParquetReader || !parquet?.ParquetWriter) throw new Error('Node Parquet support requires `parquetjs-lite` (npm install parquetjs-lite)');
  const { DataFrame } = await import('./dataframe.js');
  const { PassThrough } = await import('node:stream');
  const infer = frame => Object.fromEntries(frame.columns.map(name => {
    const value = frame.get(name).toArray().find(v => v != null);
    const type = typeof value === 'boolean' ? 'BOOLEAN' : typeof value === 'number' ? 'DOUBLE' : 'UTF8';
    return [name, { type, optional: true }];
  }));
  return {
    async *readBatches(source, { batchSize = 50000 } = {}) {
      const buffer = Buffer.isBuffer(source) ? source : Buffer.from(source);
      const reader = await parquet.ParquetReader.openBuffer(buffer);
      try {
        const cursor = reader.getCursor(); let rows = [];
        while (true) {
          const row = await cursor.next(); if (!row) break; rows.push(row);
          if (rows.length >= batchSize) { yield new DataFrame(rows); rows = []; }
        }
        if (rows.length) yield new DataFrame(rows);
      } finally { await reader.close(); }
    },
    async writeBatches(batches) {
      const iterator = batches[Symbol.asyncIterator]?.() ?? batches[Symbol.iterator]?.();
      if (!iterator) throw new TypeError('Parquet writer expects an iterable of DataFrame batches');
      const first = await iterator.next(); if (first.done) throw new RangeError('cannot write an empty Parquet stream without an explicit schema');
      const firstFrame = first.value instanceof DataFrame ? first.value : new DataFrame(first.value);
      const stream = new PassThrough(), chunks = [];
      stream.on('data', chunk => chunks.push(Buffer.from(chunk)));
      const writer = await parquet.ParquetWriter.openStream(new parquet.ParquetSchema(infer(firstFrame)), stream);
      try {
        for (const row of firstFrame.toRecords()) await writer.appendRow(row);
        while (true) { const next = await iterator.next(); if (next.done) break; const frame = next.value instanceof DataFrame ? next.value : new DataFrame(next.value); for (const row of frame.toRecords()) await writer.appendRow(row); }
        await writer.close();
      } catch (error) { stream.destroy(); throw error; }
      return Buffer.concat(chunks);
    }
  };
}

/**
 * Scan Parquet with projection and predicate pushdown. The registered engine must expose
 * scanBatches(source, { columns, filters, batchSize }); this deliberately fails rather than
 * silently materializing the full file when the adapter cannot push filters down.
 */
export async function* scanParquetBatches(source, { columns = null, filters = null, batchSize = 50000, ...options } = {}) {
  const adapter = requireAdapter();
  if (typeof adapter.scanBatches !== 'function') throw new Error('The registered Parquet adapter does not support column pruning/predicate pushdown; register an adapter implementing scanBatches().');
  if (columns != null && (!Array.isArray(columns) || columns.some(c => typeof c !== 'string'))) throw new TypeError('columns must be an array of column names');
  for await (const batch of adapter.scanBatches(source, { ...options, columns, filters, batchSize })) {
    const { DataFrame } = await import('./dataframe.js');
    yield batch instanceof DataFrame ? batch : new DataFrame(batch);
  }
}
