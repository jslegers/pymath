// Optional Rust/WebAssembly kernels with scalar fallbacks and wasm32 simd128 matrix multiplication.
use wasm_bindgen::prelude::*;
#[wasm_bindgen]
pub fn hypot_batch(values:&[f64])->f64{let m=values.iter().fold(0.0_f64,|a,x|a.max(x.abs()));if m.is_infinite(){return f64::INFINITY}if m==0.0{return 0.0}m*values.iter().map(|x|(x/m)*(x/m)).sum::<f64>().sqrt()}
#[wasm_bindgen]
pub fn polynomial_batch(c:&[f64],xs:&[f64])->Vec<f64>{xs.iter().map(|x|c.iter().rev().fold(0.0,|a,v|a*x+v)).collect()}
#[wasm_bindgen]
pub fn matmul_batch(a:&[f64],b:&[f64],m:usize,k:usize,n:usize)->Vec<f64>{
    assert_eq!(a.len(),m*k); assert_eq!(b.len(),k*n);
    let mut out=vec![0.0;m*n];
    for i in 0..m { for p in 0..k { let v=a[i*k+p]; for j in 0..n { out[i*n+j]+=v*b[p*n+j]; } } }
    out
}
#[cfg(target_arch="wasm32")]
#[target_feature(enable="simd128")]
unsafe fn matmul_simd_inner(a:&[f64],b:&[f64],m:usize,k:usize,n:usize)->Vec<f64>{
    use core::arch::wasm32::{f64x2_add,f64x2_mul,f64x2_splat,v128_load,v128_store};
    let mut out=vec![0.0;m*n];
    for i in 0..m { for p in 0..k { let v=f64x2_splat(a[i*k+p]); let mut j=0;
        while j+1<n { let bp=v128_load(b.as_ptr().add(p*n+j) as *const _); let op=v128_load(out.as_ptr().add(i*n+j) as *const _); v128_store(out.as_mut_ptr().add(i*n+j) as *mut _,f64x2_add(op,f64x2_mul(v,bp))); j+=2; }
        while j<n { out[i*n+j]+=a[i*k+p]*b[p*n+j]; j+=1; }
    }} out
}
#[cfg(target_arch="wasm32")]
#[wasm_bindgen]
pub fn matmul_simd(a:&[f64],b:&[f64],m:usize,k:usize,n:usize)->Vec<f64>{
    assert_eq!(a.len(),m*k); assert_eq!(b.len(),k*n);
    unsafe { matmul_simd_inner(a,b,m,k,n) }
}
