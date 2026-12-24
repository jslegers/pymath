import test from 'node:test';
import assert from 'node:assert/strict';
import { profileWorkload, multiDeviceMap, distributedShuffle, runCheckpointedTasks, createMemoryCheckpointStore } from '../src/science/production.js';
import { registerParquetAdapter, clearParquetAdapter, scanParquetBatches } from '../src/science/parquet.js';
import { DataFrame } from '../src/science/dataframe.js';

test('v15 profiles candidate backends and selects measured median', async () => {
  const result = await profileWorkload({ fast: async () => 1, broken: async () => { throw new Error('offline'); } }, [1], { warmup: 0, rounds: 3 });
  assert.equal(result.selected, 'fast');
  assert.equal(result.results.find(x => x.backend === 'broken').error, 'offline');
});

test('v15 multi-device scheduler preserves input order', async () => {
  const result = await multiDeviceMap([1, 2, 3, 4, 5], ['gpu0', 'gpu1'], async (x, device) => `${device}:${x}`);
  assert.deepEqual(result, ['gpu0:1', 'gpu1:2', 'gpu0:3', 'gpu1:4', 'gpu0:5']);
});

test('v15 distributed shuffle sends each row to its hash partition', async () => {
  const calls = [];
  const result = await distributedShuffle([{ k: 'a' }, { k: 'b' }, { k: 'a' }], ['k'], { partitions: 3, transport: { async exchange(message) { calls.push(message); return message.rows; } } });
  assert.equal(calls.length, 3);
  assert.equal(result.flat().length, 3);
  for (let i = 0; i < calls.length; i++) for (const row of calls[i].rows) assert.equal(result[i].includes(row), true);
});

test('v15 task checkpoints prevent recomputation', async () => {
  const store = createMemoryCheckpointStore(); let executions = 0;
  const run = () => runCheckpointedTasks(['a', 'b'], async x => { executions++; return x.toUpperCase(); }, { store, jobId: 'test' });
  assert.deepEqual(await run(), ['A', 'B']);
  assert.deepEqual(await run(), ['A', 'B']);
  assert.equal(executions, 2);
});

test('v15 Parquet scan passes projection and predicates to capable adapters', async () => {
  let received;
  registerParquetAdapter({ async *readBatches() {}, async writeBatches() {}, async *scanBatches(_source, options) { received = options; yield { x: [1, 2] }; } });
  try {
    const batches = [];
    for await (const batch of scanParquetBatches('fixture.parquet', { columns: ['x'], filters: [['x', '>', 1]], batchSize: 64 })) batches.push(batch);
    assert.deepEqual(received.columns, ['x']);
    assert.deepEqual(received.filters, [['x', '>', 1]]);
    assert.ok(batches[0] instanceof DataFrame);
  } finally { clearParquetAdapter(); }
});

test('v15 GPU factorization reports unavailable hardware rather than claiming execution', async () => {
  const { webgpuFactorize } = await import('../src/science/webgpu.js');
  if (!globalThis.navigator?.gpu) await assert.rejects(() => webgpuFactorize([[2, 0], [0, 2]], { method: 'cholesky' }), /WebGPU is not available/);
});
