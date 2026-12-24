/** Benchmarks candidate execution backends (warmup + median timing) and selects the fastest valid option. */
export async function selectBackend(candidates, workload, { warmup = 2, rounds = 7 } = {}) {
  const results = [];
  for (const [name, fn] of Object.entries(candidates)) {
    try {
      for (let i = 0; i < warmup; i++) await fn(workload);
      const times = new Array(rounds);
      for (let i = 0; i < rounds; i++) {
        const t = performance.now();
        await fn(workload);
        times[i] = performance.now() - t;
      }
      times.sort((a, b) => a - b);
      results.push({ name, medianMs: times[rounds >> 1], samples: times });
    } catch (e) {
      results.push({ name, error: e.message });
    }
  }
  const ok = results.filter(x => Number.isFinite(x.medianMs)).sort((a, b) => a.medianMs - b.medianMs);
  return { selected: ok[0]?.name ?? null, results };
}

/** Deterministic capability/size-based backend policy; benchmark selectBackend for machine-specific tuning. */
export function chooseExecutionBackend({ size = 0, gpuAvailable = false, wasmAvailable = false, workerAvailable = false, gpuMinSize = 1_000_000, wasmMinSize = 16_384, workerMinSize = 100_000, prefer = 'auto' } = {}) {
  if (!Number.isFinite(size) || size < 0) throw new RangeError('size must be non-negative');
  if (!['auto','cpu','gpu','wasm','workers'].includes(prefer)) throw new TypeError('invalid backend preference');
  if (prefer !== 'auto') {
    const available = { cpu: true, gpu: gpuAvailable, wasm: wasmAvailable, workers: workerAvailable };
    if (!available[prefer]) throw new Error(`requested ${prefer} backend is unavailable`);
    return Object.freeze({ backend: prefer, reason: 'explicit preference' });
  }
  if (gpuAvailable && size >= gpuMinSize) return Object.freeze({ backend: 'gpu', reason: 'GPU available and workload exceeds transfer/amortization threshold' });
  if (wasmAvailable && size >= wasmMinSize) return Object.freeze({ backend: 'wasm', reason: 'WASM kernel available for numerical workload' });
  if (workerAvailable && size >= workerMinSize) return Object.freeze({ backend: 'workers', reason: 'workload large enough to amortize worker scheduling' });
  return Object.freeze({ backend: 'cpu', reason: 'small workload or no accelerated backend available' });
}
