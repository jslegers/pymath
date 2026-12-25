> **Historical note:** This page describes a past production milestone. For current behavior see [PRODUCTION-RUNTIME.md](PRODUCTION-RUNTIME.md) and the [documentation index](README.md).

# PyMath v19 — Cluster Resilience & Blocked Factorization

Version 0.9.0.

## Quorum-backed cluster registry

`createQuorumClusterRegistry({ replicas, writeQuorum, leaseMs, now, prefix })` provides replicated membership storage over adapters implementing async `get(key)`, `set(key,value)`, `delete(key)`, and `list(prefix)`. Registration and heartbeat updates require a write quorum; discovery merges live records by revision and requires a read quorum.

**Important boundary:** this is a quorum storage adapter, not a consensus implementation. It does not provide compare-and-swap, leader election, fencing-token enforcement, or linearizable split-brain prevention by itself. Use a strongly consistent backend (or consensus-backed store), TLS, authentication, durable backups, and multi-host chaos tests before production deployment. The in-memory adapter tests validate quorum behavior only, not a real cluster.

## Blocked factorization reference kernels

`blockedLU`, `blockedQR`, and `blockedCholesky` provide blocked CPU reference algorithms with explicit factor outputs and reconstruction tests. These establish correctness oracles for the GPU implementation work.

**GPU status:** these functions are CPU reference implementations, not GPU kernels. `webgpuFactorize` remains the previous single-invocation prototype. Multi-workgroup GPU LU with panel pivoting, blocked Householder QR, and tiled Cholesky are not complete or claimed production-ready in v19. Actual GPU adapter testing is required.

## Changelog organization

All root-level release changelogs have been moved into `changelogs/`. Release history is retained; links in project documentation are updated.

## Validation

Run `npm run test:v19`, `npm test`, and `npm run check`. The v19 tests verify quorum replication/failure behavior and numerical reconstruction for LU, QR and Cholesky. They do not substitute for multi-machine fault-injection or hardware GPU tests.
