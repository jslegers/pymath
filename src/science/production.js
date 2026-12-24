/** Production runtime primitives: explicit profiling, multi-device scheduling and durable task recovery. */

const now = () => globalThis.performance?.now?.() ?? Date.now();

/** Measure candidate backends on the actual workload. Candidates must be capability-safe callables. */
export async function profileWorkload(candidates, workload, { warmup = 1, rounds = 5 } = {}) {
  if (!candidates || typeof candidates !== 'object' || !Number.isInteger(rounds) || rounds < 1 || !Number.isInteger(warmup) || warmup < 0) throw new TypeError('invalid profiling arguments');
  const results = [];
  for (const [backend, execute] of Object.entries(candidates)) {
    if (typeof execute !== 'function') continue;
    try {
      for (let i = 0; i < warmup; i++) await execute(workload);
      const samples = [];
      for (let i = 0; i < rounds; i++) { const start = now(); await execute(workload); samples.push(now() - start); }
      samples.sort((a, b) => a - b);
      results.push({ backend, medianMs: samples[Math.floor(samples.length / 2)], samples });
    } catch (error) { results.push({ backend, error: error?.message ?? String(error) }); }
  }
  const available = results.filter(x => Number.isFinite(x.medianMs)).sort((a, b) => a.medianMs - b.medianMs);
  return Object.freeze({ selected: available[0]?.backend ?? null, results });
}

/** Schedule independent chunks over multiple supplied devices. `execute` owns kernel semantics. */
export async function multiDeviceMap(chunks, devices, execute, { concurrencyPerDevice = 1 } = {}) {
  if (!Array.isArray(chunks) || !Array.isArray(devices) || !devices.length || typeof execute !== 'function') throw new TypeError('chunks, non-empty devices and execute are required');
  if (!Number.isInteger(concurrencyPerDevice) || concurrencyPerDevice < 1) throw new RangeError('concurrencyPerDevice must be positive');
  const queues = devices.map(() => []);
  chunks.forEach((chunk, index) => queues[index % devices.length].push({ chunk, index }));
  const results = new Array(chunks.length);
  await Promise.all(queues.flatMap((queue, deviceIndex) => Array.from({ length: Math.min(concurrencyPerDevice, Math.max(1, queue.length)) }, async (_, lane) => {
    for (let i = lane; i < queue.length; i += concurrencyPerDevice) {
      const { chunk, index } = queue[i];
      results[index] = await execute(chunk, devices[deviceIndex], index, deviceIndex);
    }
  })));
  return results;
}

const encodeKey = values => JSON.stringify(values.map(v => v instanceof Date ? { $date: v.toISOString() } : v));
function stableValue(value) {
  if (value === undefined) return { $undefined: true };
  if (typeof value === 'number' && !Number.isFinite(value)) return { $number: String(value) };
  if (typeof value === 'bigint') return { $bigint: String(value) };
  if (value instanceof Date) return { $date: value.toISOString() };
  if (ArrayBuffer.isView(value)) return { $typed: value.constructor.name, values: Array.from(value) };
  if (Array.isArray(value)) return value.map(stableValue);
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(k => [k, stableValue(value[k])]));
  return value;
}
function fingerprint(value) {
  const text = JSON.stringify(stableValue(value));
  return hash(text).toString(16).padStart(8, '0') + ':' + text.length;
}
function hash(text) { let h = 2166136261; for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }

/** Hash shuffle through an explicit transport. `exchange` must route each destination partition to its owner. */
export async function distributedShuffle(rows, keys, { partitions, transport, checkpoint = null, jobId = 'shuffle' } = {}) {
  if (!Array.isArray(rows) || !Array.isArray(keys) || !keys.length || !Number.isInteger(partitions) || partitions < 1) throw new TypeError('rows, keys and a positive partition count are required');
  if (!transport || typeof transport.exchange !== 'function') throw new TypeError('distributedShuffle requires transport.exchange({partition, partitions, rows, keys})');
  const buckets = Array.from({ length: partitions }, () => []);
  for (const row of rows) buckets[hash(encodeKey(keys.map(k => row[k])) ) % partitions].push(row);
  const output = await Promise.all(buckets.map(async (bucket, partition) => {
    const checkpointKey = `${jobId}:${fingerprint({ rows: bucket, keys, partitions })}:partition:${partition}`;
    const cached = await checkpoint?.get?.(checkpointKey);
    if (cached != null) return cached;
    const received = await transport.exchange({ partition, partitions, rows: bucket, keys });
    if (!Array.isArray(received)) throw new TypeError(`transport returned a non-array for partition ${partition}`);
    await checkpoint?.put?.(checkpointKey, received);
    return received;
  }));
  return output;
}

/** Execute tasks with retry and persistent checkpoint reuse. Store contract: async get(key), put(key,value). */
export async function runCheckpointedTasks(tasks, execute, { store, jobId = 'pymath-job', retries = 2, fallback = null } = {}) {
  if (!Array.isArray(tasks) || typeof execute !== 'function' || !store || typeof store.get !== 'function' || typeof store.put !== 'function') throw new TypeError('tasks, execute and checkpoint store are required');
  if (!Number.isInteger(retries) || retries < 0) throw new RangeError('retries must be non-negative');
  return Promise.all(tasks.map(async (task, index) => {
    const key = `${jobId}:task:${index}`;
    const saved = await store.get(key);
    if (saved != null) return saved;
    let lastError;
    for (let attempt = 0; attempt <= retries; attempt++) {
      try { const result = await execute(task, index, attempt); await store.put(key, result); return result; }
      catch (error) { lastError = error; }
    }
    if (fallback) { const result = await fallback(task, index, lastError); await store.put(key, result); return result; }
    throw lastError;
  }));
}

/**
 * Execute a partition plan with bounded concurrency, retries and persistent checkpoints.
 * The task key includes a stable input fingerprint, preventing stale results from being
 * reused when a job id is accidentally recycled for different input.
 */
export async function executeDistributedPartitions(partitions, execute, {
  store, jobId = 'pymath-partitioned-job', retries = 2, concurrency = 4,
  fallback = null, onEvent = null, signal = null
} = {}) {
  if (!Array.isArray(partitions) || typeof execute !== 'function') throw new TypeError('partitions and execute are required');
  if (!Number.isInteger(concurrency) || concurrency < 1) throw new RangeError('concurrency must be positive');
  if (!Number.isInteger(retries) || retries < 0) throw new RangeError('retries must be non-negative');
  const results = new Array(partitions.length);
  let cursor = 0;
  const run = async () => {
    while (true) {
      if (signal?.aborted) throw signal.reason ?? new Error('distributed execution aborted');
      const index = cursor++;
      if (index >= partitions.length) return;
      const partition = partitions[index];
      const key = `${jobId}:${fingerprint(partition)}:${index}`;
      const cached = await store?.get?.(key);
      if (cached !== null && cached !== undefined) {
        results[index] = cached;
        onEvent?.({ type: 'checkpoint-hit', index, key });
        continue;
      }
      let lastError;
      for (let attempt = 0; attempt <= retries; attempt++) {
        if (signal?.aborted) throw signal.reason ?? new Error('distributed execution aborted');
        try {
          onEvent?.({ type: 'attempt', index, attempt });
          const value = await execute(partition, index, attempt);
          await store?.put?.(key, value);
          results[index] = value;
          onEvent?.({ type: 'completed', index, attempt });
          lastError = null;
          break;
        } catch (error) {
          lastError = error;
          onEvent?.({ type: 'retry', index, attempt, error });
        }
      }
      if (lastError) {
        if (typeof fallback !== 'function') throw lastError;
        results[index] = await fallback(partition, index, lastError);
        await store?.put?.(key, results[index]);
        onEvent?.({ type: 'fallback', index });
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, partitions.length || 1) }, run));
  return results;
}

/** In-memory checkpoint store for tests and ephemeral jobs. */
export function createMemoryCheckpointStore() {
  const values = new Map();
  return Object.freeze({ async get(key) { return values.has(key) ? values.get(key) : null; }, async put(key, value) { values.set(key, value); }, async delete(key) { values.delete(key); }, async clear() { values.clear(); }, get size() { return values.size; } });
}

/** Node-only durable checkpoint store using atomic temp-file rename. Values must be JSON serializable. */
export async function createFileCheckpointStore(directory) {
  if (typeof directory !== 'string' || !directory) throw new TypeError('checkpoint directory is required');
  const fs = await import('node:fs/promises');
  const path = await import('node:path');
  await fs.mkdir(directory, { recursive: true });
  const fileFor = key => path.join(directory, `${encodeURIComponent(key)}.json`);
  return Object.freeze({
    async get(key) { try { return JSON.parse(await fs.readFile(fileFor(key), 'utf8')); } catch (error) { if (error.code === 'ENOENT') return null; throw error; } },
    async put(key, value) {
      const target = fileFor(key), temp = `${target}.${process.pid}.${Math.random().toString(16).slice(2)}.tmp`;
      const payload = JSON.stringify(value);
      let handle;
      try {
        handle = await fs.open(temp, 'wx');
        await handle.writeFile(payload, 'utf8');
        await handle.sync();
        await handle.close(); handle = null;
        await fs.rename(temp, target);
        try { const dir = await fs.open(directory, 'r'); await dir.sync(); await dir.close(); } catch { /* directory fsync is not supported on every platform */ }
      } catch (error) {
        await handle?.close().catch(() => {});
        await fs.rm(temp, { force: true }).catch(() => {});
        throw error;
      }
    },
    async delete(key) { await fs.rm(fileFor(key), { force: true }); }
  });
}
