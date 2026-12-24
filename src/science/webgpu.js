/** Optional WebGPU compute backend. Uses WGSL f32 kernels and never silently claims GPU execution. */
export async function createWebGPUDevice({ powerPreference = 'high-performance' } = {}) {
  if (!globalThis.navigator?.gpu) throw new Error('WebGPU is not available in this environment');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference });
  if (!adapter) throw new Error('No compatible WebGPU adapter found');
  const device = await adapter.requestDevice();
  return Object.freeze({ adapter, device, destroy: () => device.destroy() });
}

const WGSL = `
struct Params { m:u32, k:u32, n:u32, _pad:u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
 let row=gid.y; let col=gid.x;
 if(row>=p.m || col>=p.n){return;}
 var acc=0.0;
 for(var i=0u;i<p.k;i=i+1u){acc+=A[row*p.k+i]*B[i*p.n+col];}
 C[row*p.n+col]=acc;
}`;

export async function webgpuMatmul(a, b, m, k, n, { device: suppliedDevice = null } = {}) {
  for (const [name, value] of Object.entries({ m, k, n })) if (!Number.isInteger(value) || value < 0) throw new RangeError(`${name} must be a non-negative integer`);
  if (a.length !== m*k || b.length !== k*n) throw new RangeError('matrix dimensions do not match buffers');
  const owned = suppliedDevice ? null : await createWebGPUDevice();
  const device = suppliedDevice ?? owned.device;
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const readbackUsage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
  const A = device.createBuffer({size:Math.max(4,m*k*4),usage});
  const B = device.createBuffer({size:Math.max(4,k*n*4),usage});
  const C = device.createBuffer({size:Math.max(4,m*n*4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
  const U = device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
  const R = device.createBuffer({size:Math.max(4,m*n*4),usage:readbackUsage});
  try {
    device.queue.writeBuffer(A,0,Float32Array.from(a)); device.queue.writeBuffer(B,0,Float32Array.from(b));
    device.queue.writeBuffer(U,0,new Uint32Array([m,k,n,0]));
    const module=device.createShaderModule({code:WGSL});
    const pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'main'}});
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:A}},{binding:1,resource:{buffer:B}},{binding:2,resource:{buffer:C}},{binding:3,resource:{buffer:U}}]});
    const encoder=device.createCommandEncoder(); const pass=encoder.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0,bind); pass.dispatchWorkgroups(Math.ceil(n/8),Math.ceil(m/8)); pass.end(); encoder.copyBufferToBuffer(C,0,R,0,Math.max(4,m*n*4)); device.queue.submit([encoder.finish()]);
    await R.mapAsync(GPUMapMode.READ); const result=Float32Array.from(new Float32Array(R.getMappedRange()).slice(0,m*n)); R.unmap(); return result;
  } finally { for(const buffer of [A,B,C,U,R]) buffer.destroy(); if(owned) owned.destroy(); }
}

/**
 * Allocate a reusable GPU-resident buffer. Reusing this handle between kernels avoids
 * repeated CPU readback/re-upload; WebGPU does not expose a generally zero-copy mapping
 * from ordinary JavaScript typed arrays into device-local memory.
 */
export function createGPUResidentBuffer(device, byteLength, { usage = null, label = 'pymath-resident-buffer' } = {}) {
  if (!device?.createBuffer || !Number.isInteger(byteLength) || byteLength < 4) throw new TypeError('a WebGPU device and byteLength >= 4 are required');
  const flags = globalThis.GPUBufferUsage;
  if (!flags) throw new Error('WebGPU buffer usage constants are unavailable');
  const buffer = device.createBuffer({ size: Math.ceil(byteLength / 4) * 4, usage: usage ?? (flags.STORAGE | flags.COPY_SRC | flags.COPY_DST), label });
  let destroyed = false;
  return Object.freeze({
    buffer, byteLength: Math.ceil(byteLength / 4) * 4,
    write(data, offset = 0) { if (destroyed) throw new Error('GPU buffer is destroyed'); device.queue.writeBuffer(buffer, offset, data); return this; },
    async read(Type = Float32Array, length = this.byteLength / Type.BYTES_PER_ELEMENT) {
      if (destroyed) throw new Error('GPU buffer is destroyed');
      const flags = globalThis.GPUBufferUsage, staging = device.createBuffer({ size: this.byteLength, usage: flags.MAP_READ | flags.COPY_DST });
      try { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(buffer, 0, staging, 0, this.byteLength); device.queue.submit([enc.finish()]); await staging.mapAsync(globalThis.GPUMapMode.READ); return new Type(staging.getMappedRange().slice(0), 0, length); }
      finally { if (staging.mapState === 'mapped') staging.unmap(); staging.destroy(); }
    },
    destroy() { if (!destroyed) { buffer.destroy(); destroyed = true; } }
  });
}

const FFT_WGSL = `
struct Params { n:u32, inverse:u32, _a:u32, _b:u32 };
@group(0) @binding(0) var<storage,read> input:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
 let k=gid.x; if(k>=p.n){return;}
 let sign=select(-1.0,1.0,p.inverse!=0u); var acc=vec2<f32>(0.0,0.0);
 for(var t=0u;t<p.n;t=t+1u){let angle=sign*6.283185307179586*f32(k*t)/f32(p.n);let w=vec2<f32>(cos(angle),sin(angle));let z=input[t];acc+=vec2<f32>(z.x*w.x-z.y*w.y,z.x*w.y+z.y*w.x);}
 if(p.inverse!=0u){acc=acc/f32(p.n);} output[k]=acc;
}`;

/** GPU DFT/FFT-compatible transform (O(n^2) direct DFT; useful as a correctness/reference GPU path). */
export async function webgpuFFT(input, { inverse = false, device: suppliedDevice = null } = {}) {
  if (!input?.length) throw new RangeError('FFT input cannot be empty');
  const owned = suppliedDevice ? null : await createWebGPUDevice(); const device = suppliedDevice ?? owned.device;
  const n = input.length, bytes = Math.max(8, n * 8), usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const A = device.createBuffer({ size: bytes, usage }), B = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const U = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const R = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const packed = new Float32Array(n * 2); for (let i=0;i<n;i++) { const z=input[i]; packed[2*i]=typeof z==='number'?z:z.re; packed[2*i+1]=typeof z==='number'?0:z.im; }
    device.queue.writeBuffer(A,0,packed); device.queue.writeBuffer(U,0,new Uint32Array([n,inverse?1:0,0,0]));
    const module=device.createShaderModule({code:FFT_WGSL}), pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'main'}});
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:A}},{binding:1,resource:{buffer:B}},{binding:2,resource:{buffer:U}}]});
    const enc=device.createCommandEncoder(),pass=enc.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(n/64));pass.end();enc.copyBufferToBuffer(B,0,R,0,bytes);device.queue.submit([enc.finish()]);
    await R.mapAsync(GPUMapMode.READ);const raw=new Float32Array(R.getMappedRange().slice(0));R.unmap();const {Complex}=await import('./complex.js');return Array.from({length:n},(_,i)=>new Complex(raw[2*i],raw[2*i+1]));
  } finally { for(const b of [A,B,U,R])b.destroy(); if(owned)owned.destroy(); }
}
