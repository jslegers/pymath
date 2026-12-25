> **Historical note:** This page describes a past production milestone. For current behavior see [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) and the [documentation index](README.md).

# PyMath v16 production focus

PyMath v16 intentionally prioritizes execution correctness and reliability over adding broad new API surface.

## Distributed partition execution

`executeDistributedPartitions(partitions, execute, options)` runs partition tasks with bounded concurrency, retry, optional fallback, cancellation via `AbortSignal`, and optional checkpoint persistence. Results retain input order. Checkpoint keys incorporate a stable fingerprint of each partition and its index.

```js
import { executeDistributedPartitions, createFileCheckpointStore } from 'pymath';

const store = await createFileCheckpointStore('./.pymath-checkpoints');
const output = await executeDistributedPartitions(partitions, runPartition, {
  store,
  jobId: 'daily-aggregation-v1',
  concurrency: 4,
  retries: 2,
  fallback: (partition) => runLocally(partition)
});
```

`distributedShuffle` now fingerprints bucket input, keys, and partition count in checkpoint identifiers. This avoids returning a prior job's cached partition when a job ID is reused with changed rows.

## GPU kernel tuning

The WebGPU tiled GEMM kernel now uses a 16×16 workgroup tile. This is a conservative tuning step, not a universal optimum: GPU register/shared-memory limits and workload dimensions vary by adapter. Benchmark on target hardware before selecting tile sizes or claiming speedups.

## Numerical compatibility

The differential fuzzer compares PyMath with NumPy for:
- two-dimensional broadcasting,
- paired advanced integer indexing,
- indexed assignment into repeated/random coordinates.

Run:

```bash
npm run test:differential:fuzz
PYMATH_FUZZ_CASES=20000 npm run test:differential:fuzz
```

The Python oracle requires NumPy. The default 2,500-case run passed in the development environment.

## Validation status and limits

Validated in this environment:
- complete Node test suite: 85 passing tests;
- JavaScript syntax checks;
- 2,500 deterministic NumPy differential cases.

Not validated here:
- physical WebGPU device execution or comparative GPU benchmarks;
- multi-host distributed transport, network partitions, and cluster failover;
- full NumPy/pandas API conformance. The fuzzer is a targeted differential suite, not a claim of complete compatibility.

The file checkpoint store is intended for local durable task results. Multi-process coordination and distributed consensus require a shared transactional store or external coordinator.
