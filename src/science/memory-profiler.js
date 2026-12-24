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
