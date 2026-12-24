/** Lightweight memory telemetry; GC is never forced unless explicitly requested. */
export function captureMemorySnapshot({ label = 'snapshot', includeHeap = true } = {}) {
  const snapshot = { label, timestamp: Date.now() };
  if (typeof process !== 'undefined' && typeof process.memoryUsage === 'function') {
    const m = process.memoryUsage(); snapshot.rss = m.rss; snapshot.heapUsed = m.heapUsed; snapshot.heapTotal = m.heapTotal; snapshot.external = m.external; snapshot.arrayBuffers = m.arrayBuffers;
  } else if (globalThis.performance?.memory) {
    snapshot.heapUsed = performance.memory.usedJSHeapSize; snapshot.heapTotal = performance.memory.totalJSHeapSize; snapshot.heapLimit = performance.memory.jsHeapSizeLimit;
  }
  if (!includeHeap) { delete snapshot.heapTotal; delete snapshot.heapLimit; }
  return Object.freeze(snapshot);
}

export function compareMemorySnapshots(before, after) {
  if (!before || !after || typeof before !== 'object' || typeof after !== 'object') throw new TypeError('two memory snapshots are required');
  const delta = {};
  for (const key of ['rss', 'heapUsed', 'heapTotal', 'external', 'arrayBuffers']) if (Number.isFinite(before[key]) && Number.isFinite(after[key])) delta[key] = after[key] - before[key];
  return Object.freeze({ before, after, delta });
}

/** Repeatedly execute a workload and report retained-memory trend, not a leak verdict. */
export async function profileMemory(workload, { rounds = 10, warmup = 2, collectGarbage = false } = {}) {
  if (typeof workload !== 'function' || !Number.isInteger(rounds) || rounds < 2 || !Number.isInteger(warmup) || warmup < 0) throw new TypeError('workload, rounds >= 2 and warmup >= 0 are required');
  const gc = typeof globalThis.gc === 'function' ? globalThis.gc : null;
  for (let i = 0; i < warmup; i++) await workload(i);
  const samples = [];
  for (let i = 0; i < rounds; i++) {
    await workload(i);
    if (collectGarbage && gc) gc();
    samples.push(captureMemorySnapshot({ label: `round-${i}` }));
  }
  const first = samples[0], last = samples.at(-1);
  return Object.freeze({ samples, comparison: compareMemorySnapshots(first, last), gcAvailable: Boolean(gc), gcRequested: Boolean(collectGarbage) });
}

/** Write a V8 heap snapshot to disk. Node.js only; snapshots can contain sensitive data. */
export async function writeHeapSnapshot({ filename = undefined } = {}) {
  if (typeof process === 'undefined' || !process.versions?.node) throw new Error('heap snapshots are available only in Node.js');
  const { writeHeapSnapshot: write } = await import('node:v8');
  return write(filename);
}

/** Summarize node types and retained sizes from a V8 heap snapshot file. */
export async function analyzeHeapSnapshot(filename, { top = 20 } = {}) {
  if (typeof process === 'undefined' || !process.versions?.node) throw new Error('heap snapshot analysis is available only in Node.js');
  if (typeof filename !== 'string' || !Number.isInteger(top) || top < 1) throw new TypeError('filename and top >= 1 are required');
  const { readFile } = await import('node:fs/promises');
  const snapshot = JSON.parse(await readFile(filename, 'utf8'));
  const fields = snapshot.snapshot?.meta?.node_fields, types = snapshot.snapshot?.meta?.node_types?.[0], nodes = snapshot.nodes;
  if (!Array.isArray(fields) || !Array.isArray(types) || !Array.isArray(nodes)) throw new TypeError('unsupported V8 heap snapshot format');
  const stride = fields.length, typeAt = fields.indexOf('type'), sizeAt = fields.indexOf('self_size');
  const totals = new Map();
  for (let i = 0; i < nodes.length; i += stride) { const type = types[nodes[i + typeAt]] ?? 'unknown'; const entry = totals.get(type) ?? { type, count: 0, selfSizeBytes: 0 }; entry.count++; entry.selfSizeBytes += nodes[i + sizeAt]; totals.set(type, entry); }
  return Object.freeze({ totalNodes: nodes.length / stride, byType: [...totals.values()].sort((a, b) => b.selfSizeBytes - a.selfSizeBytes).slice(0, top) });
}

/** Flag sustained retained-heap growth using a least-squares slope, not a single noisy delta. */
export function detectMemoryLeak(samples, { thresholdBytesPerRound = 1024 * 1024, minSamples = 5 } = {}) {
  if (!Array.isArray(samples) || samples.length < minSamples || !Number.isFinite(thresholdBytesPerRound) || thresholdBytesPerRound < 0) throw new TypeError(`at least ${minSamples} samples and a non-negative threshold are required`);
  const values = samples.map(s => s.heapUsed).filter(Number.isFinite);
  if (values.length < minSamples) throw new TypeError('samples must contain heapUsed values');
  const n = values.length, meanX = (n - 1) / 2, meanY = values.reduce((a, b) => a + b, 0) / n;
  let numerator = 0, denominator = 0;
  for (let i = 0; i < n; i++) { numerator += (i - meanX) * (values[i] - meanY); denominator += (i - meanX) ** 2; }
  const slopeBytesPerRound = denominator ? numerator / denominator : 0;
  return Object.freeze({ suspectedLeak: slopeBytesPerRound > thresholdBytesPerRound, slopeBytesPerRound, thresholdBytesPerRound, samples: n, firstHeapUsed: values[0], lastHeapUsed: values.at(-1) });
}
