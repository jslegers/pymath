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

/** In-memory membership registry for a single discovery service process. */
export function createClusterRegistry({ leaseMs = 15_000, now = () => Date.now() } = {}) {
  if (!Number.isFinite(leaseMs) || leaseMs < 100) throw new RangeError('leaseMs must be >= 100');
  const members = new Map();
  const prune = () => { const t = now(); for (const [id, node] of members) if (node.expiresAt <= t) members.delete(id); };
  return Object.freeze({
    register(node) {
      if (!node || typeof node.id !== 'string' || !node.id.trim() || typeof node.endpoint !== 'string' || !/^https?:\/\//.test(node.endpoint)) throw new TypeError('node requires a non-empty id and HTTP(S) endpoint');
      const record = Object.freeze({ id: node.id, endpoint: node.endpoint.replace(/\/$/, ''), labels: { ...(node.labels ?? {}) }, registeredAt: now(), lastHeartbeat: now(), expiresAt: now() + leaseMs });
      members.set(record.id, record); return record;
    },
    heartbeat(id) { prune(); const node = members.get(id); if (!node) return false; const updated = Object.freeze({ ...node, lastHeartbeat: now(), expiresAt: now() + leaseMs }); members.set(id, updated); return true; },
    unregister(id) { return members.delete(id); },
    discover({ labels = null } = {}) { prune(); return [...members.values()].filter(n => !labels || Object.entries(labels).every(([k, v]) => n.labels[k] === v)).map(({ expiresAt, ...node }) => node); },
    prune
  });
}

/** HTTP API for a discovery registry. Mount on a trusted network and provide authorize. */
export function createClusterRegistryHandler(registry, { authorize = null, maxBodyBytes = 64 * 1024 } = {}) {
  if (!registry?.register || !registry?.discover) throw new TypeError('a cluster registry is required');
  return async (request, response) => {
    const path = new URL(request.url, 'http://localhost').pathname;
    if (!path.startsWith('/cluster/')) { response.writeHead(404); response.end(); return; }
    if (authorize && !(await authorize(request))) { response.writeHead(401); response.end('unauthorized'); return; }
    const send = (status, data) => { const body = JSON.stringify(data); response.writeHead(status, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) }); response.end(body); };
    try {
      if (request.method === 'GET' && path === '/cluster/workers') { send(200, { workers: registry.discover() }); return; }
      if (request.method === 'POST' && path === '/cluster/register') {
        let body = '', size = 0; for await (const chunk of request) { size += chunk.length; if (size > maxBodyBytes) { send(413, { error: 'payload too large' }); return; } body += chunk; }
        send(201, registry.register(JSON.parse(body))); return;
      }
      const match = path.match(/^\/cluster\/workers\/([^/]+)\/heartbeat$/);
      if (request.method === 'POST' && match) { const ok = registry.heartbeat(decodeURIComponent(match[1])); send(ok ? 200 : 404, { ok }); return; }
      const remove = path.match(/^\/cluster\/workers\/([^/]+)$/);
      if (request.method === 'DELETE' && remove) { const ok = registry.unregister(decodeURIComponent(remove[1])); send(ok ? 200 : 404, { ok }); return; }
      send(404, { error: 'not found' });
    } catch (error) { send(400, { error: error?.message ?? String(error) }); }
  };
}

/** Client for the HTTP discovery service; registration leases are refreshed by heartbeat calls. */
export function createHttpServiceDiscovery({ registryUrl, fetchImpl = globalThis.fetch, headers = {} } = {}) {
  if (typeof registryUrl !== 'string' || !/^https?:\/\//.test(registryUrl) || typeof fetchImpl !== 'function') throw new TypeError('registryUrl and fetch implementation are required');
  const base = registryUrl.replace(/\/$/, '');
  const request = async (path, init = {}) => { const response = await fetchImpl(`${base}${path}`, { ...init, headers: { 'content-type': 'application/json', ...headers, ...(init.headers ?? {}) } }); if (!response.ok) throw new Error(`discovery service returned HTTP ${response.status}`); return response.status === 204 ? null : response.json(); };
  return Object.freeze({
    register: node => request('/cluster/register', { method: 'POST', body: JSON.stringify(node) }),
    heartbeat: id => request(`/cluster/workers/${encodeURIComponent(id)}/heartbeat`, { method: 'POST' }),
    unregister: id => request(`/cluster/workers/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    async discover(options = {}) { const result = await request('/cluster/workers'); return options.labels ? result.workers.filter(n => Object.entries(options.labels).every(([k, v]) => n.labels?.[k] === v)) : result.workers; }
  });
}

/** Execute partitions with retry, worker quarantine and optional durable checkpoint hooks. */
export async function executeFaultTolerantPartitions(partitions, workers, execute, { maxRetries = 2, signal = null, checkpoint = null, onEvent = null } = {}) {
  if (!Array.isArray(partitions) || !Array.isArray(workers) || !workers.length || typeof execute !== 'function') throw new TypeError('partitions, workers and execute are required');
  const healthy = [...workers], results = new Array(partitions.length), failures = new Map(); let cursor = 0;
  const run = async () => { while (true) {
    if (signal?.aborted) throw signal.reason ?? new Error('execution aborted');
    const index = cursor++; if (index >= partitions.length) return;
    const task = partitions[index], taskId = String(task?.id ?? index); let attempt = 0, lastError;
    while (attempt <= maxRetries && healthy.length) {
      const worker = healthy[(index + attempt) % healthy.length];
      try {
        const cached = await checkpoint?.get?.(taskId); if (cached !== undefined && cached !== null) { results[index] = cached; break; }
        const value = await execute(task, worker, { taskId, attempt, signal });
        await checkpoint?.set?.(taskId, value); results[index] = value; onEvent?.({ type: 'partition-complete', taskId, worker, attempt }); lastError = null; break;
      } catch (error) {
        lastError = error; failures.set(worker, (failures.get(worker) ?? 0) + 1); onEvent?.({ type: 'partition-failed', taskId, worker, attempt, error });
        if (failures.get(worker) >= 2 && healthy.length > 1) { healthy.splice(healthy.indexOf(worker), 1); onEvent?.({ type: 'worker-quarantined', worker }); }
        attempt++;
      }
    }
    if (lastError) throw new Error(`partition ${taskId} failed after ${attempt} attempt(s): ${lastError.message}`, { cause: lastError });
  } };
  await Promise.all(Array.from({ length: Math.min(workers.length, partitions.length) }, run));
  return results;
}


/**
 * Quorum-backed cluster registry over caller-provided durable replicas.
 * Replica contract: async get(key), set(key,value), delete(key), list(prefix).
 * This is a storage/availability primitive, not a consensus protocol: callers must
 * provide linearizable/CAS-capable storage if split-brain prevention is required.
 */
export function createQuorumClusterRegistry({ replicas, writeQuorum = null, leaseMs = 15_000, now = () => Date.now(), prefix = 'pymath:cluster:' } = {}) {
  if (!Array.isArray(replicas) || !replicas.length || replicas.some(r => !['get','set','delete','list'].every(k => typeof r?.[k] === 'function'))) {
    throw new TypeError('replicas must implement async get, set, delete and list');
  }
  const quorum = writeQuorum ?? Math.floor(replicas.length / 2) + 1;
  if (!Number.isInteger(quorum) || quorum < 1 || quorum > replicas.length) throw new RangeError('writeQuorum must be within replica count');
  const key = id => `${prefix}${encodeURIComponent(id)}`;
  const settleQuorum = async calls => {
    const results = await Promise.allSettled(calls);
    const good = results.filter(x => x.status === 'fulfilled');
    if (good.length < quorum) throw new Error(`cluster registry quorum unavailable (${good.length}/${quorum})`);
    return good.map(x => x.value);
  };
  const readAll = async id => {
    const values = await Promise.allSettled(replicas.map(r => r.get(key(id))));
    return values.filter(x => x.status === 'fulfilled' && x.value).map(x => x.value);
  };
  return Object.freeze({
    async register(node) {
      if (!node || typeof node.id !== 'string' || !node.id.trim() || typeof node.endpoint !== 'string' || !/^https?:\/\//.test(node.endpoint)) throw new TypeError('node requires a non-empty id and HTTP(S) endpoint');
      const prior = await readAll(node.id);
      const revision = Math.max(0, ...prior.map(x => Number(x.revision) || 0)) + 1;
      const record = { id: node.id, endpoint: node.endpoint.replace(/\/$/, ''), labels: { ...(node.labels ?? {}) }, revision, updatedAt: now(), expiresAt: now() + leaseMs };
      await settleQuorum(replicas.map(r => r.set(key(node.id), record)));
      return Object.freeze(record);
    },
    async heartbeat(id) {
      const prior = await readAll(id);
      if (!prior.length) return false;
      const current = prior.sort((a,b) => (b.revision ?? 0) - (a.revision ?? 0))[0];
      const record = { ...current, revision: (current.revision ?? 0) + 1, updatedAt: now(), expiresAt: now() + leaseMs };
      await settleQuorum(replicas.map(r => r.set(key(id), record)));
      return true;
    },
    async unregister(id) { await settleQuorum(replicas.map(r => r.delete(key(id)))); return true; },
    async discover({ labels = null } = {}) {
      const lists = await Promise.allSettled(replicas.map(r => r.list(prefix)));
      const good = lists.filter(x => x.status === 'fulfilled');
      if (good.length < quorum) throw new Error(`cluster registry read quorum unavailable (${good.length}/${quorum})`);
      const merged = new Map();
      for (const result of good) for (const record of result.value.flat()) {
        if (!record || record.expiresAt <= now()) continue;
        const old = merged.get(record.id);
        if (!old || (record.revision ?? 0) > (old.revision ?? 0)) merged.set(record.id, record);
      }
      return [...merged.values()].filter(n => !labels || Object.entries(labels).every(([k,v]) => n.labels?.[k] === v));
    }
  });
}
