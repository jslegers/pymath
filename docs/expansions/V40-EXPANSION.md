# pymath v40 — WebGPU / WASM / structure

- Shared `accel/buffers.js` numeric kernels (deduplicated hypot/dot/sum/saxpy)
- Shared `matmulCpu` for WASM & WebGPU fallbacks
- WASM backend expanded: dot, sum, saxpy, add, mul + probe
- WebGPU: device/pipeline cache, axpy/add/mul kernels, GPU enum polyfill for Node
- Unified `accel` facade with adaptive routing
- Docs: `ACCEL-WEBGPU-WASM.md`
