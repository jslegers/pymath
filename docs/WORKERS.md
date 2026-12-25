# Worker runtime and operation protocol

pymath uses the same operation implementations in browser Web Workers and Node.js
`worker_threads`. The environment-specific entry points are transport adapters only:

- `src/workers/compute-worker.js` handles browser `message` events.
- `src/node/compute-worker.js` handles Node `parentPort` messages.
- `src/workers/operations.js` owns the shared operation dispatch and algorithms.
- `src/runtime/worker-pool.js` and `src/node/worker-pool.js` own their respective
  scheduling and lifecycle policies.

This separation prevents browser and Node workers from silently drifting apart.
New worker operations should be implemented once in `operations.js` and covered by
`tests/worker-operations.test.js` before being exposed through either runtime.

## Message contract

Requests are structured-cloneable objects with reserved `id` and `operation`
fields. The supported operations are:

| Operation | Inputs | Result |
|---|---|---|
| `hypotBatch` | `values` | Batch hypotenuse values |
| `polynomialBatch` | `coefficients`, `xs` | Polynomial values |
| `groupByPartial` | `values`, `keys`, `aggregations` | Partial per-key aggregates |
| `partitionJoin` | `values`, `right`, `leftOn`, `rightOn`, optional `how`, `suffixes`, `indicator`, `leftColumns` | Joined row objects |

Responses preserve the request `id` and contain either `result` or a serializable
`error` with `name` and `message`. `transferResult: true` permits typed-array
results to transfer their backing `ArrayBuffer` rather than clone it. A transferred
buffer is detached from the worker after posting; callers should opt in only when
that ownership transfer is intended.

## Operational guidance

- Keep worker messages data-only; do not send functions, class instances with
  hidden state, or environment-specific handles.
- Bound pool size to the workload and available CPU parallelism. More workers can
  reduce throughput when tasks are small or memory bandwidth is saturated.
- Treat worker failures as task failures. Retry only operations that are safe to
  execute more than once.
- Pass transfer lists for large buffers when the caller can relinquish ownership.
- Browser and Node worker pools have different lifecycle APIs; the shared
  operation protocol does not imply identical pool lifecycle semantics.
