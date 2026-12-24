use wasm_bindgen::prelude::*;
#[wasm_bindgen]
pub fn hypot_batch(values:&[f64])->f64{let m=values.iter().fold(0.0_f64,|a,x|a.max(x.abs()));if m.is_infinite(){return f64::INFINITY}if m==0.0{return 0.0}m*values.iter().map(|x|(x/m)*(x/m)).sum::<f64>().sqrt()}
#[wasm_bindgen]
pub fn polynomial_batch(c:&[f64],xs:&[f64])->Vec<f64>{xs.iter().map(|x|c.iter().rev().fold(0.0,|a,v|a*x+v)).collect()}
