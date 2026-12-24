/** Multi-host partition transport and adaptive scheduling primitives (Node 20+ / modern browsers). */

const stable = value => JSON.stringify(value, (_k, v) => ArrayBuffer.isView(v) ? { __typed: v.constructor.name, data: Array.from(v) } : v);
const digest = value => {
  const text = stable(value); let h = 2166136261;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
  return `${(h >>> 0).toString(16).padStart(8, '0')}-${text.length}`;
};

/** HTTP transport for a pool of remote partition workers. Endpoints accept POST /execute. */
export function createHttpPartitionTransport({ workers, fetchImpl = globalThis.fetch, headers = {}, timeoutMs = 30_000, retries = 1 } = {}) {
  if (!Array.isArray(workers) || !workers.length || workers.some(w => typeof w !== 'string' || !/^https?:\/\//.test(w))) throw new TypeError('workers must be non-empty HTTP(S) endpoint URLs');
  if (typeof fetchImpl !== 'function') throw new TypeError('fetch implementation is required');
  let cursor = 0;
  return Object.freeze({
    workers: [...workers],
    async execute(task, { taskId = digest(task), signal = null } = {}) {
      let lastError;
      for (let attempt = 0; attempt <= retries; attempt++) {
        const endpoint = workers[cursor++ % workers.length];
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(new Error('remote worker timeout')), timeoutMs);
        const abort = () => controller.abort(signal.reason);
        signal?.addEventListener('abort', abort, { once: true });
        try {
          const response = await fetchImpl(`${endpoint.replace(/\/$/, '')}/execute`, {
            method: 'POST', headers: { 'content-type': 'application/json', 'x-pymath-task-id': taskId, ...headers },
            body: JSON.stringify({ taskId, task }), signal: controller.signal
          });
          if (!response.ok) throw new Error(`worker ${endpoint} returned HTTP ${response.status}`);
          const payload = await response.json();
          if (payload.taskId !== taskId || payload.ok !== true) throw new Error(`worker ${endpoint} returned an invalid task response`);
          return payload.result;
        } catch (error) { lastError = error; if (signal?.aborted) throw signal.reason ?? error; }
        finally { clearTimeout(timer); signal?.removeEventListener('abort', abort); }
      }
      throw lastError;
    }
  });
}

/** Create a Node HTTP request handler. The caller supplies task execution and server lifecycle. */
export function createPartitionWorkerHandler(execute, { maxBodyBytes = 64 * 1024 * 1024, authorize = null } = {}) {
  if (typeof execute !== 'function') throw new TypeError('execute callback is required');
  return async (request, response) => {
    if (request.method !== 'POST' || new URL(request.url, 'http://localhost').pathname !== '/execute') { response.writeHead(404); response.end(); return; }
    if (authorize && !(await authorize(request))) { response.writeHead(401); response.end('unauthorized'); return; }
    try {
      let body = '', size = 0;
      for await (const chunk of request) { size += chunk.length; if (size > maxBodyBytes) { response.writeHead(413); response.end('payload too large'); return; } body += chunk; }
      const { taskId, task } = JSON.parse(body);
      if (typeof taskId !== 'string' || !taskId) throw new TypeError('taskId is required');
      const result = await execute(task, { taskId, request });
      const payload = JSON.stringify({ taskId, ok: true, result });
      response.writeHead(200, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(payload) }); response.end(payload);
    } catch (error) {
      const payload = JSON.stringify({ ok: false, error: error?.message ?? String(error) });
      response.writeHead(400, { 'content-type': 'application/json' }); response.end(payload);
    }
  };
}

/** Estimate a partition count from observed throughput, memory budget and target task latency. */
export function planAdaptivePartitions({ rows, estimatedBytesPerRow = 64, workers = 1, targetTaskMs = 500, rowsPerSecond = 100_000, memoryBudgetBytes = 256 * 1024 * 1024, minPartitions = workers, maxPartitions = 4096 } = {}) {
  for (const [k, v] of Object.entries({ rows, estimatedBytesPerRow, workers, targetTaskMs, rowsPerSecond, memoryBudgetBytes, minPartitions, maxPartitions })) if (!Number.isFinite(v) || v < 0) throw new RangeError(`${k} must be a non-negative finite number`);
  if (!Number.isInteger(rows) || !Number.isInteger(workers) || workers < 1 || minPartitions < 1 || maxPartitions < minPartitions || estimatedBytesPerRow <= 0 || targetTaskMs <= 0 || rowsPerSecond <= 0 || memoryBudgetBytes <= 0) throw new RangeError('invalid adaptive partition parameters');
  const byLatency = Math.ceil(rows / Math.max(1, rowsPerSecond * targetTaskMs / 1000));
  const maxRowsPerPartition = Math.max(1, Math.floor(memoryBudgetBytes / estimatedBytesPerRow / workers));
  const byMemory = Math.ceil(rows / maxRowsPerPartition);
  const count = Math.max(minPartitions, Math.min(maxPartitions, Math.max(workers, byLatency, byMemory)));
  const base = Math.floor(rows / count), remainder = rows % count;
  const partitions = Array.from({ length: count }, (_, i) => ({ id: i, offset: i * base + Math.min(i, remainder), length: base + (i < remainder ? 1 : 0) }));
  return Object.freeze({ count, partitions, estimatedBytes: rows * estimatedBytesPerRow, targetTaskMs, maxRowsPerPartition });
}

/** Least-loaded scheduler using EWMA completion time; preserves output order. */
export async function executeAdaptivePartitions(partitions, workers, execute, { alpha = 0.25, signal = null, onEvent = null } = {}) {
  if (!Array.isArray(partitions) || !Array.isArray(workers) || !workers.length || typeof execute !== 'function') throw new TypeError('partitions, workers and execute are required');
  if (!(alpha > 0 && alpha <= 1)) throw new RangeError('alpha must be in (0, 1]');
  const state = workers.map((worker, index) => ({ worker, index, active: 0, ewmaMs: 1 }));
  const output = new Array(partitions.length); let cursor = 0;
  await Promise.all(state.map(async slot => {
    while (true) {
      if (signal?.aborted) throw signal.reason ?? new Error('adaptive execution aborted');
      const index = cursor++; if (index >= partitions.length) return;
      // Workers pull one task at a time; faster workers naturally drain more partitions.
      slot.active++;
      const start = performance.now();
      try { output[index] = await execute(partitions[index], slot.worker, index, slot.index); }
      finally {
        const elapsed = Math.max(0.01, performance.now() - start);
        slot.ewmaMs = alpha * elapsed + (1 - alpha) * slot.ewmaMs; slot.active--;
        onEvent?.({ type: 'partition-complete', index, worker: slot.index, elapsedMs: elapsed, ewmaMs: slot.ewmaMs });
      }
    }
  }));
  return output;
}
