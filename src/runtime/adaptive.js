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
