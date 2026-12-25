/** Optional WebGPU compute backend. Uses WGSL f32 kernels and never silently claims GPU execution. */
import { toF32, asContiguousF32, assertMatmulBuffers } from './accel/buffers.js';
import { matmulCpu } from './performance.js';

// WebGPU enums are not defined in Node without the GPU runtime — use numeric constants.
const GPUShaderStage = globalThis.GPUShaderStage ?? { COMPUTE: 0x4 };
const GPUBufferUsage = globalThis.GPUBufferUsage ?? {
  MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
  INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080, INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200
};
const GPUMapMode = globalThis.GPUMapMode ?? { READ: 0x0001, WRITE: 0x0002 };


// ---- Device & pipeline cache (avoids re-requesting adapters / recompiling shaders) ----
let _cachedDeviceBundle = null;
const _pipelineCache = new Map(); // key -> { pipeline, bindGroupLayout, ... }

export async function createWebGPUDevice({ powerPreference = 'high-performance', forceNew = false } = {}) {
  if (!forceNew && _cachedDeviceBundle?.device) return _cachedDeviceBundle;
  if (!globalThis.navigator?.gpu) throw new Error('WebGPU is not available in this environment');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference });
  if (!adapter) throw new Error('No compatible WebGPU adapter found');
  const device = await adapter.requestDevice();
  device.lost.then(() => {
    if (_cachedDeviceBundle?.device === device) _cachedDeviceBundle = null;
    _pipelineCache.clear();
  });
  _cachedDeviceBundle = Object.freeze({ adapter, device, destroy: () => { device.destroy(); _cachedDeviceBundle = null; _pipelineCache.clear(); } });
  return _cachedDeviceBundle;
}

export function clearWebGPUCache() {
  if (_cachedDeviceBundle?.device) {
    try { _cachedDeviceBundle.device.destroy(); } catch { /* ignore */ }
  }
  _cachedDeviceBundle = null;
  _pipelineCache.clear();
}

export function isWebGPUAvailable() {
  return Boolean(globalThis.navigator?.gpu);
}

async function getPipeline(device, key, wgsl, layoutEntries) {
  const cacheKey = key;
  if (_pipelineCache.has(cacheKey)) return _pipelineCache.get(cacheKey);
  const module = device.createShaderModule({ code: wgsl });
  const bindGroupLayout = device.createBindGroupLayout({ entries: layoutEntries });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
    compute: { module, entryPoint: 'main' },
  });
  const entry = { pipeline, bindGroupLayout, module };
  _pipelineCache.set(cacheKey, entry);
  return entry;
}

function storageBuffer(device, dataF32, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) {
  const buf = device.createBuffer({ size: Math.max(4, dataF32.byteLength), usage });
  device.queue.writeBuffer(buf, 0, dataF32);
  return buf;
}

function emptyStorage(device, bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC) {
  return device.createBuffer({ size: Math.max(4, bytes), usage });
}

async function readbackF32(device, src, bytes) {
  const staging = device.createBuffer({ size: Math.max(4, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(src, 0, staging, 0, bytes);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return out;
}

const WGSL_AXPY = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@group(0) @binding(3) var<uniform> alpha: f32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&Out)) { return; }
  Out[i] = alpha * X[i] + Y[i];
}`;

const WGSL_ADD = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&Out)) { return; }
  Out[i] = X[i] + Y[i];
}`;

const WGSL_MUL = `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&Out)) { return; }
  Out[i] = X[i] * Y[i];
}`;

const layout2in1out = [
  { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
  { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
  { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
];
const layout2in1outAlpha = [
  ...layout2in1out,
  { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
];

/** Element-wise alpha*x + y on GPU (f32). Falls back to CPU Float64 if WebGPU unavailable when fallback:true. */
export async function webgpuAxpy(alpha, x, y, { device: supplied = null, fallback = true } = {}) {
  try {
    const owned = supplied ? null : await createWebGPUDevice();
    const device = supplied ?? owned.device;
    const X = asContiguousF32(x), Y = asContiguousF32(y);
    const n = Math.min(X.length, Y.length);
    const outBytes = n * 4;
    const xBuf = storageBuffer(device, X);
    const yBuf = storageBuffer(device, Y);
    const oBuf = emptyStorage(device, outBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const aBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(aBuf, 0, new Float32Array([alpha]));
    const { pipeline, bindGroupLayout } = await getPipeline(device, 'axpy', WGSL_AXPY, layout2in1outAlpha);
    const bind = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: yBuf } },
        { binding: 2, resource: { buffer: oBuf } },
        { binding: 3, resource: { buffer: aBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(n / 256));
    pass.end();
    device.queue.submit([enc.finish()]);
    const out = await readbackF32(device, oBuf, outBytes);
    xBuf.destroy(); yBuf.destroy(); oBuf.destroy(); aBuf.destroy();
    return out;
  } catch (e) {
    if (!fallback) throw e;
    const X = Float64Array.from(x), Y = Float64Array.from(y);
    const n = Math.min(X.length, Y.length);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = alpha * X[i] + Y[i];
    return out;
  }
}

export async function webgpuAdd(x, y, { device: supplied = null, fallback = true } = {}) {
  try {
    const owned = supplied ? null : await createWebGPUDevice();
    const device = supplied ?? owned.device;
    const X = asContiguousF32(x), Y = asContiguousF32(y);
    const n = Math.min(X.length, Y.length);
    const xBuf = storageBuffer(device, X);
    const yBuf = storageBuffer(device, Y);
    const oBuf = emptyStorage(device, n * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const { pipeline, bindGroupLayout } = await getPipeline(device, 'add', WGSL_ADD, layout2in1out);
    const bind = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: yBuf } },
        { binding: 2, resource: { buffer: oBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(n / 256));
    pass.end();
    device.queue.submit([enc.finish()]);
    const out = await readbackF32(device, oBuf, n * 4);
    xBuf.destroy(); yBuf.destroy(); oBuf.destroy();
    return out;
  } catch (e) {
    if (!fallback) throw e;
    const X = Float64Array.from(x), Y = Float64Array.from(y);
    const n = Math.min(X.length, Y.length);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = X[i] + Y[i];
    return out;
  }
}

export async function webgpuMul(x, y, { device: supplied = null, fallback = true } = {}) {
  try {
    const owned = supplied ? null : await createWebGPUDevice();
    const device = supplied ?? owned.device;
    const X = asContiguousF32(x), Y = asContiguousF32(y);
    const n = Math.min(X.length, Y.length);
    const xBuf = storageBuffer(device, X);
    const yBuf = storageBuffer(device, Y);
    const oBuf = emptyStorage(device, n * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const { pipeline, bindGroupLayout } = await getPipeline(device, 'mul', WGSL_MUL, layout2in1out);
    const bind = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: yBuf } },
        { binding: 2, resource: { buffer: oBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(n / 256));
    pass.end();
    device.queue.submit([enc.finish()]);
    const out = await readbackF32(device, oBuf, n * 4);
    xBuf.destroy(); yBuf.destroy(); oBuf.destroy();
    return out;
  } catch (e) {
    if (!fallback) throw e;
    const X = Float64Array.from(x), Y = Float64Array.from(y);
    const n = Math.min(X.length, Y.length);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = X[i] * Y[i];
    return out;
  }
}


const WGSL = `
struct Params { m:u32, k:u32, n:u32, _pad:u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> tileA: array<array<f32,16>,16>;
var<workgroup> tileB: array<array<f32,16>,16>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid:vec3<u32>, @builtin(local_invocation_id) lid:vec3<u32>) {
 let row=gid.y; let col=gid.x; let lr=lid.y; let lc=lid.x;
 var acc=0.0;
 for(var base=0u;base<p.k;base=base+16u){
  let ak=base+lc;let bk=base+lr;
  if(row<p.m && ak<p.k){tileA[lr][lc]=A[row*p.k+ak];}else{tileA[lr][lc]=0.0;}
  if(bk<p.k && col<p.n){tileB[lr][lc]=B[bk*p.n+col];}else{tileB[lr][lc]=0.0;}
  workgroupBarrier();
  for(var t=0u;t<16u;t=t+1u){acc+=tileA[lr][t]*tileB[t][lc];}
  workgroupBarrier();
 }
 if(row<p.m && col<p.n){C[row*p.n+col]=acc;}
}`

export async function webgpuMatmul(a, b, m, k, n, { device: suppliedDevice = null, tileSize = 16 } = {}) {
  assertMatmulBuffers(a, b, m, k, n);
  if (![8, 16].includes(tileSize)) throw new RangeError('tileSize must be 8 or 16');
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
    const shader = tileSize === 16 ? WGSL : WGSL.replaceAll('16', String(tileSize));
    const module=device.createShaderModule({code:shader});
    const pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'main'}});
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:A}},{binding:1,resource:{buffer:B}},{binding:2,resource:{buffer:C}},{binding:3,resource:{buffer:U}}]});
    const encoder=device.createCommandEncoder(); const pass=encoder.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0,bind); pass.dispatchWorkgroups(Math.ceil(n/tileSize),Math.ceil(m/tileSize)); pass.end(); encoder.copyBufferToBuffer(C,0,R,0,Math.max(4,m*n*4)); device.queue.submit([encoder.finish()]);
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

const FFT_BITREV_WGSL = `
struct Params { n:u32, levels:u32, inverse:u32, _pad:u32 };
@group(0) @binding(0) var<storage,read> src:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> dst:array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=p.n){return;}var x=i;var r=0u;
 for(var b=0u;b<p.levels;b=b+1u){r=(r<<1u)|(x&1u);x=x>>1u;}dst[r]=src[i];
}`;
const FFT_STAGE_WGSL = `
struct Params { n:u32, len:u32, inverse:u32, _pad:u32 };
@group(0) @binding(0) var<storage,read> src:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> dst:array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>){
 let i=gid.x;if(i>=p.n){return;}let half=p.len/2u;let j=i%p.len;let base=(i/p.len)*p.len;let jj=select(j-half,j,j<half);
 let u=src[base+jj];let v=src[base+jj+half];let sign=select(-1.0,1.0,p.inverse!=0u);
 let angle=sign*6.283185307179586*f32(jj)/f32(p.len);let w=vec2<f32>(cos(angle),sin(angle));
 let t=vec2<f32>(v.x*w.x-v.y*w.y,v.x*w.y+v.y*w.x);
 dst[i]=select(u-t,u+t,j<half);
}`;

/** O(n log n) radix-2 GPU FFT. Requires a power-of-two input length. */
export async function webgpuFFTOptimized(input,{inverse=false,device:suppliedDevice=null}={}){
 const n=input?.length??0;if(!n||(n&(n-1))!==0)throw new RangeError('optimized WebGPU FFT requires a non-empty power-of-two length');
 const owned=suppliedDevice?null:await createWebGPUDevice(),device=suppliedDevice??owned.device;
 const usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,bytes=n*8;
 const source=device.createBuffer({size:bytes,usage}),a=device.createBuffer({size:bytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),b=device.createBuffer({size:bytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
 const readback=device.createBuffer({size:bytes,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
 const params=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
 try{
  const packed=new Float32Array(n*2);for(let i=0;i<n;i++){const z=input[i];packed[2*i]=typeof z==='number'?z:z.re;packed[2*i+1]=typeof z==='number'?0:z.im;}device.queue.writeBuffer(source,0,packed);
  const levels=Math.log2(n),bitModule=device.createShaderModule({code:FFT_BITREV_WGSL}),bitPipeline=device.createComputePipeline({layout:'auto',compute:{module:bitModule,entryPoint:'main'}});
  device.queue.writeBuffer(params,0,new Uint32Array([n,levels,inverse?1:0,0]));
  const bitBind=device.createBindGroup({layout:bitPipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:source}},{binding:1,resource:{buffer:a}},{binding:2,resource:{buffer:params}}]});
  let enc=device.createCommandEncoder(),pass=enc.beginComputePass();pass.setPipeline(bitPipeline);pass.setBindGroup(0,bitBind);pass.dispatchWorkgroups(Math.ceil(n/64));pass.end();device.queue.submit([enc.finish()]);
  const stageModule=device.createShaderModule({code:FFT_STAGE_WGSL}),stagePipeline=device.createComputePipeline({layout:'auto',compute:{module:stageModule,entryPoint:'main'}});let current=a,next=b;
  for(let len=2;len<=n;len*=2){device.queue.writeBuffer(params,0,new Uint32Array([n,len,inverse?1:0,0]));const bind=device.createBindGroup({layout:stagePipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:current}},{binding:1,resource:{buffer:next}},{binding:2,resource:{buffer:params}}]});enc=device.createCommandEncoder();pass=enc.beginComputePass();pass.setPipeline(stagePipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(n/64));pass.end();device.queue.submit([enc.finish()]);[current,next]=[next,current];}
  enc=device.createCommandEncoder();enc.copyBufferToBuffer(current,0,readback,0,bytes);device.queue.submit([enc.finish()]);await readback.mapAsync(GPUMapMode.READ);const raw=new Float32Array(readback.getMappedRange().slice(0));readback.unmap();const {Complex}=await import('./complex.js');const scale=inverse?1/n:1;return Array.from({length:n},(_,i)=>new Complex(raw[2*i]*scale,raw[2*i+1]*scale));
 }finally{for(const buffer of [source,a,b,readback,params])buffer.destroy();if(owned)owned.destroy();}
}

/** Explicit GPU GEMM entry point; currently uses the WebGPU compute matrix kernel. */
export async function webgpuGemm(a,b,m,k,n,options={}){return webgpuMatmul(a,b,m,k,n,options);}

const FACTOR_WGSL = `
struct Params { n:u32, mode:u32, _a:u32, _b:u32 };
@group(0) @binding(0) var<storage,read> A:array<f32>;
@group(0) @binding(1) var<storage,read_write> O:array<f32>;
@group(0) @binding(2) var<uniform> p:Params;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
 if(gid.x!=0u){return;} let n=p.n; let nn=n*n;
 for(var i=0u;i<nn;i=i+1u){O[i]=A[i];}
 if(p.mode==0u){
  for(var i=0u;i<n;i=i+1u){O[nn+i]=f32(i);}
  for(var k=0u;k<n;k=k+1u){
   var pivot=k;var best=abs(O[k*n+k]);
   for(var r=k+1u;r<n;r=r+1u){let v=abs(O[r*n+k]);if(v>best){best=v;pivot=r;}}
   if(best<1e-20){O[2u*nn]=-1.0;return;}
   if(pivot!=k){for(var c=0u;c<n;c=c+1u){let t=O[k*n+c];O[k*n+c]=O[pivot*n+c];O[pivot*n+c]=t;}let t=O[nn+k];O[nn+k]=O[nn+pivot];O[nn+pivot]=t;}
   for(var r=k+1u;r<n;r=r+1u){O[r*n+k]=O[r*n+k]/O[k*n+k];for(var c=k+1u;c<n;c=c+1u){O[r*n+c]=O[r*n+c]-O[r*n+k]*O[k*n+c];}}
  }
 } else if(p.mode==1u){
  for(var i=0u;i<nn;i=i+1u){O[i]=0.0;} for(var j=0u;j<n;j=j+1u){
   for(var r=0u;r<n;r=r+1u){O[r*n+j]=A[r*n+j];}
   for(var k=0u;k<j;k=k+1u){var dot=0.0;for(var r=0u;r<n;r=r+1u){dot=dot+O[r*n+k]*O[r*n+j];}O[nn+k*n+j]=dot;for(var r=0u;r<n;r=r+1u){O[r*n+j]=O[r*n+j]-dot*O[r*n+k];}}
   var norm=0.0;for(var r=0u;r<n;r=r+1u){norm=norm+O[r*n+j]*O[r*n+j];}norm=sqrt(norm);if(norm<1e-20){O[2u*nn]=-1.0;return;}O[nn+j*n+j]=norm;for(var r=0u;r<n;r=r+1u){O[r*n+j]=O[r*n+j]/norm;}
  }
 } else {
  for(var i=0u;i<nn;i=i+1u){O[i]=0.0;}
  for(var i=0u;i<n;i=i+1u){for(var j=0u;j<=i;j=j+1u){var s=A[i*n+j];for(var k=0u;k<j;k=k+1u){s=s-O[i*n+k]*O[j*n+k];}if(i==j){if(s<=0.0){O[2u*nn]=-1.0;return;}O[i*n+j]=sqrt(s);}else{O[i*n+j]=s/O[j*n+j];}}}
 }
 O[2u*nn]=0.0;
}`;

/**
 * Correctness-first GPU factorization prototype. LU uses partial pivoting (P*A=L*U),
 * QR uses modified Gram-Schmidt, and Cholesky requires symmetric positive-definite input.
 * The current WGSL kernel is single-invocation and is not a high-throughput solver yet.
 */
export async function webgpuFactorize(matrix, { method = 'lu', device: suppliedDevice = null } = {}) {
  const n = matrix?.length;
  if (!Number.isInteger(n) || n < 1 || matrix.some(row => !row || row.length !== n)) throw new TypeError('factorization requires a non-empty square matrix');
  const modes = { lu: 0, qr: 1, cholesky: 2 };
  if (!(method in modes)) throw new TypeError('method must be lu, qr or cholesky');
  const flat = Float32Array.from(matrix.flat());
  const owned = suppliedDevice ? null : await createWebGPUDevice();
  const device = suppliedDevice ?? owned.device;
  const nn = n * n, bytes = Math.max(4, (2 * nn + 1) * 4);
  const input = device.createBuffer({ size: nn * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const output = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    device.queue.writeBuffer(input, 0, flat); device.queue.writeBuffer(params, 0, new Uint32Array([n, modes[method], 0, 0]));
    const module = device.createShaderModule({ code: FACTOR_WGSL });
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }, { binding: 2, resource: { buffer: params } }] });
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(1); pass.end(); encoder.copyBufferToBuffer(output, 0, staging, 0, bytes); device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Float32Array(staging.getMappedRange().slice(0)); staging.unmap();
    if (raw[2 * nn] !== 0) throw new RangeError(`${method} factorization failed: singular matrix or matrix is not positive definite`);
    const factor = Array.from({ length: n }, (_, r) => Array.from(raw.slice(r * n, (r + 1) * n)));
    if (method === 'lu') return { method, backend: 'webgpu', factor, pivots: Array.from(raw.slice(nn, nn + n), Number) };
    if (method === 'qr') return { method, backend: 'webgpu', Q: factor, R: Array.from({ length: n }, (_, r) => Array.from(raw.slice(nn + r * n, nn + (r + 1) * n))) };
    return { method, backend: 'webgpu', L: factor };
  } finally { input.destroy(); output.destroy(); params.destroy(); staging.destroy(); if (owned) owned.destroy(); }
}


/** Benchmark supported GEMM tile configurations on the supplied WebGPU device.
 * Returns measurements and the fastest valid configuration; it does not persist a cache.
 */
export async function tuneWebGPUGemm(a, b, m, k, n, { device, candidates = [8, 16], warmup = 1, repeats = 3 } = {}) {
  if (!device?.createBuffer) throw new TypeError('an existing WebGPU device is required');
  if (!Array.isArray(candidates) || !candidates.length || candidates.some(x => ![8, 16].includes(x)) || !Number.isInteger(warmup) || warmup < 0 || !Number.isInteger(repeats) || repeats < 1) throw new RangeError('invalid tuning candidates, warmup or repeats');
  const results = [];
  for (const tileSize of [...new Set(candidates)]) {
    for (let i = 0; i < warmup; i++) await webgpuMatmul(a, b, m, k, n, { device, tileSize });
    const times = [];
    for (let i = 0; i < repeats; i++) { const start = performance.now(); await webgpuMatmul(a, b, m, k, n, { device, tileSize }); times.push(performance.now() - start); }
    times.sort((x, y) => x - y); results.push({ tileSize, medianMs: times[Math.floor(times.length / 2)], samplesMs: times });
  }
  results.sort((x, y) => x.medianMs - y.medianMs);
  const info = await device.adapterInfo?.requestAdapterInfo?.().catch?.(() => null);
  return Object.freeze({ selectedTileSize: results[0].tileSize, medianMs: results[0].medianMs, device: info ?? null, candidates: results, note: 'Measured end-to-end WebGPU dispatch and readback; repeat on a stable device for reliable tuning.' });
}
