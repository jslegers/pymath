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
