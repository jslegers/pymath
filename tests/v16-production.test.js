import test from 'node:test';
import assert from 'node:assert/strict';
import { executeDistributedPartitions, createMemoryCheckpointStore, distributedShuffle, createFileCheckpointStore } from '../src/science/production.js';
import { readFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('v16 bounded partition executor respects concurrency and preserves order', async () => {
  let active = 0, peak = 0;
  const result = await executeDistributedPartitions([1,2,3,4,5,6], async value => {
    active++; peak = Math.max(peak, active);
    await new Promise(resolve => setTimeout(resolve, 2));
    active--; return value * 10;
  }, { concurrency: 2 });
  assert.deepEqual(result, [10,20,30,40,50,60]);
  assert.ok(peak <= 2);
});

test('v16 partition executor retries and checkpoints results', async () => {
  const store = createMemoryCheckpointStore(); let attempts = 0;
  const opts = { store, jobId: 'v16-retry', retries: 1, concurrency: 1 };
  const first = await executeDistributedPartitions(['x'], async () => {
    attempts++; if (attempts === 1) throw new Error('transient'); return 'ok';
  }, opts);
  const second = await executeDistributedPartitions(['x'], async () => { throw new Error('must not execute'); }, opts);
  assert.deepEqual(first, ['ok']); assert.deepEqual(second, ['ok']); assert.equal(attempts, 2);
});

test('v16 shuffle checkpoint key changes when input changes', async () => {
  const store = createMemoryCheckpointStore(); let calls = 0;
  const transport = { async exchange({ rows }) { calls++; return rows; } };
  await distributedShuffle([{ k: 1 }], ['k'], { partitions: 2, transport, checkpoint: store, jobId: 'same-job' });
  await distributedShuffle([{ k: 2 }], ['k'], { partitions: 2, transport, checkpoint: store, jobId: 'same-job' });
  assert.equal(calls, 4);
});

test('v16 file checkpoint store writes readable durable JSON values', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'pymath-v16-'));
  try {
    const store = await createFileCheckpointStore(dir);
    await store.put('task:1', { value: 42 });
    assert.deepEqual(await store.get('task:1'), { value: 42 });
    const files = await (await import('node:fs/promises')).readdir(dir);
    assert.equal(files.length, 1);
    assert.equal(JSON.parse(await readFile(join(dir, files[0]), 'utf8')).value, 42);
  } finally { await rm(dir, { recursive: true, force: true }); }
});

test('v16 abort signal stops partition scheduling', async () => {
  const controller = new AbortController(); controller.abort(new Error('stop'));
  await assert.rejects(() => executeDistributedPartitions([1,2], async x => x, { signal: controller.signal }), /stop/);
});
