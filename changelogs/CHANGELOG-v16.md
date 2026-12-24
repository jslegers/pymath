# PyMath v16

## Focus: production execution, accelerated kernels, and numerical compatibility

### Distributed execution
- Added `executeDistributedPartitions` for bounded-concurrency partition scheduling.
- Added deterministic input-fingerprinted checkpoint keys to prevent stale shuffle/task result reuse.
- Added retry, fallback, cancellation, and structured lifecycle events.
- Strengthened file checkpoint writes with exclusive temporary creation, file sync, atomic rename, and best-effort directory sync.

### GPU kernels
- Increased the WebGPU GEMM workgroup tile from 8×8 to 16×16, including corresponding dispatch geometry.
- Kept hardware execution explicit; no GPU performance claim is made without a supported adapter and hardware validation.

### Numerical compatibility
- Expanded the NumPy differential fuzzer to compare broadcasting, paired advanced indexing reads, and indexed assignment against NumPy.
- Default run: 2,500 deterministic cases.

### Validation
- `npm test`: 85 tests passed.
- `npm run check`: passed.
- `npm run test:differential:fuzz`: 2,500 NumPy differential cases passed.
