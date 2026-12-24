import test from "node:test";import assert from "node:assert/strict";
import {Matrix} from "../src/science/matrix.js";import {Complex} from "../src/science/complex.js";
import {integrate} from "../src/science/integration.js";import {linearTable} from "../src/science/interpolation.js";
import * as s from "../src/science/statistics.js";import {fft,ifft} from "../src/science/fft.js";
test("matrix",()=>{const a=Matrix.from([[2,1],[5,3]]);assert.ok(Math.abs(a.determinant()-1)<1e-12);assert.ok(a.solve([1,2]).every((v,i)=>Math.abs(v-[1,-1][i])<1e-12));assert.deepEqual(a.multiply(Matrix.identity(2)).toArray(),[[2,1],[5,3]])});
test("complex",()=>{const z=new Complex(1,2).mul(new Complex(3,-1));assert.equal(z.re,5);assert.equal(z.im,5);assert.equal(new Complex(3,4).abs(),5)});
test("integration/interpolation",()=>{assert.ok(Math.abs(integrate(x=>x*x,0,1)-1/3)<1e-9);assert.equal(linearTable([0,1,2],[0,2,4],1.5),3)});
test("statistics",()=>{assert.equal(s.mean([1,2,3,4]),2.5);assert.equal(s.median([1,4,2,3]),2.5);assert.equal(s.variance([1,2,3],{sample:false}),2/3)});
test("fft round trip",()=>{const a=[1,0,0,0].map(x=>new Complex(x,0));const b=ifft(fft(a));assert.ok(b.every((z,i)=>Math.abs(z.re-a[i].re)<1e-10&&Math.abs(z.im)<1e-10))});
