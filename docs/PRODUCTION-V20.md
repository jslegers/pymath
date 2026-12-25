> **Historical note:** This page describes a past production milestone. For current behavior see [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) and the [documentation index](README.md).

# PyMath v20 — Consensus Core & GPU Validation Readiness

Version 1.0.0.

## Raft consensus core

`createRaftNode({ id, peers, storage, transport, ... })` implements the core Raft leader-election and replicated-log RPC state machine:

- persistent term/vote/log state through a caller-supplied storage adapter;
- RequestVote and AppendEntries handlers;
- log freshness checks, majority election, leader-only writes and majority commit;
- committed-command application and election timeout polling through `tick()`.

The adapter contracts are deliberately explicit. `storage.save(state)` MUST be atomic and durable (fsync/transactional semantics), and transport RPCs MUST authenticate peer identity, preserve request integrity and enforce bounded timeouts. This package does not ship a network listener, TLS/mTLS configuration, disk-backed transactional adapter, snapshot installation/compaction, joint-consensus membership changes, or a full Jepsen/chaos-tested cluster. The tests simulate three Raft peers in one process; they validate protocol paths, not physical multi-host fault tolerance. Do not expose the RPC methods to untrusted callers or claim production cluster readiness until those pieces and network partitions/restarts are tested.

## GPU factorization status

The existing `webgpuFactorize` implementation remains a single-workgroup/single-invocation correctness prototype. The CPU blocked LU/QR/Cholesky reference algorithms remain available as numerical oracles. This release does **not** claim production multi-workgroup blocked GPU LU, QR or Cholesky.

The execution environment used to build this archive has no WebGPU adapter (`navigator.gpu` is unavailable) and no exposed physical GPU device. Consequently, shader compilation, dispatch correctness, numerical residuals on device, performance, and vendor-specific behavior could not be validated. Physical GPU validation is a release blocker for production GPU factorization, not something inferred from CPU tests.

## Validation performed

- `npm test`: full suite (run at packaging time; see release summary).
- `npm run test:v20`: three-peer in-process Raft election, majority commit/application, and no-majority refusal.
- `npm run check`: JavaScript syntax validation.
- ZIP integrity check.

These checks do not substitute for multi-machine fault-injection or physical GPU validation.
