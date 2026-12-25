# PyMath v20

## Added
- Raft consensus core with RequestVote, AppendEntries, leader election, majority log replication and committed-command application.
- Explicit durable-storage and authenticated-transport adapter contracts.
- Three-peer in-process protocol tests and v20 validation documentation.

## Not claimed / outstanding
- Production multi-host deployment, disk-backed transactional persistence, TLS/mTLS, log snapshotting/compaction, dynamic membership changes and network-partition chaos validation.
- Production multi-workgroup WebGPU LU, QR and Cholesky. Existing GPU factorization remains a prototype pending implementation and physical-device validation.
