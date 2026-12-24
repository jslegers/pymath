import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createClusterRegistry, createClusterRegistryHandler, createHttpServiceDiscovery, executeFaultTolerantPartitions } from '../src/science/distributed-runtime.js';
import { detectMemoryLeak, writeHeapSnapshot, analyzeHeapSnapshot } from '../src/science/memory-profiler.js';

test('cluster registry leases, labels and expiry', () => {
  let now = 1000;
  const registry = createClusterRegistry({ leaseMs: 500, now: () => now });
  registry.register({ id: 'gpu-a', endpoint: 'http://node-a:8080', labels: { gpu: 'true', zone: 'west' } });
  registry.register({ id: 'cpu-b', endpoint: 'http://node-b:8080', labels: { gpu: 'false' } });
  assert.equal(registry.discover({ labels: { gpu: 'true' } }).length, 1);
  assert.equal(registry.heartbeat('gpu-a'), true);
  now += 501;
  assert.deepEqual(registry.discover(), []);
});

test('HTTP discovery client registers, discovers, heartbeats and unregisters', async () => {
  const registry = createClusterRegistry();
  const server = createServer(createClusterRegistryHandler(registry));
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const discovery = createHttpServiceDiscovery({ registryUrl: `http://127.0.0.1:${server.address().port}` });
    await discovery.register({ id: 'node-1', endpoint: 'http://127.0.0.1:9001', labels: { role: 'worker' } });
    assert.equal((await discovery.discover({ labels: { role: 'worker' } })).length, 1);
    assert.equal((await discovery.heartbeat('node-1')).ok, true);
    assert.equal((await discovery.unregister('node-1')).ok, true);
    assert.equal((await discovery.discover()).length, 0);
  } finally { await new Promise(resolve => server.close(resolve)); }
});

test('fault-tolerant scheduler retries failed partitions and checkpoints completed output', async () => {
  const checkpoint = new Map();
  const events = [];
  const result = await executeFaultTolerantPartitions([{ id: 'a', value: 2 }, { id: 'b', value: 5 }], ['node-a', 'node-b'], async (task, worker) => {
    if (task.id === 'a' && worker === 'node-a') throw new Error('simulated node loss');
    return task.value * 10;
  }, { checkpoint: { get: id => checkpoint.get(id), set: (id, value) => checkpoint.set(id, value) }, onEvent: e => events.push(e) });
  assert.deepEqual(result, [20, 50]);
  assert.equal(checkpoint.get('a'), 20);
  assert.ok(events.some(e => e.type === 'partition-failed'));
});

test('heap leak detector identifies sustained growth and rejects flat telemetry', () => {
  const growing = Array.from({ length: 8 }, (_, i) => ({ heapUsed: 10_000 + i * 2_000 }));
  const flat = Array.from({ length: 8 }, () => ({ heapUsed: 10_000 }));
  assert.equal(detectMemoryLeak(growing, { thresholdBytesPerRound: 100 }).suspectedLeak, true);
  assert.equal(detectMemoryLeak(flat, { thresholdBytesPerRound: 100 }).suspectedLeak, false);
});

test('V8 heap snapshot can be written and summarized', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'pymath-v18-'));
  try {
    const filename = await writeHeapSnapshot({ filename: join(dir, 'heap.heapsnapshot') });
    const report = await analyzeHeapSnapshot(filename, { top: 5 });
    assert.ok(report.totalNodes > 0);
    assert.ok(report.byType.length > 0);
  } finally { await rm(dir, { recursive: true, force: true }); }
});
