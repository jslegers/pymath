/** Immutable complex number arithmetic (Cartesian, polar, exponential, logarithmic, and power operations). */
export class Complex{
 constructor(re=0,im=0){this.re=Number(re);this.im=Number(im)}
 static from(z){return z instanceof Complex?z:new Complex(z,0)}
 add(z){z=Complex.from(z);return new Complex(this.re+z.re,this.im+z.im)}
 sub(z){z=Complex.from(z);return new Complex(this.re-z.re,this.im-z.im)}
 mul(z){z=Complex.from(z);return new Complex(this.re*z.re-this.im*z.im,this.re*z.im+this.im*z.re)}
 div(z){z=Complex.from(z);if(z.re===0&&z.im===0)throw new RangeError("division by zero");const d=z.re*z.re+z.im*z.im;return new Complex((this.re*z.re+this.im*z.im)/d,(this.im*z.re-this.re*z.im)/d)}
 abs(){return Math.hypot(this.re,this.im)} arg(){return Math.atan2(this.im,this.re)} conj(){return new Complex(this.re,-this.im)}
 exp(){const e=Math.exp(this.re);return new Complex(e*Math.cos(this.im),e*Math.sin(this.im))}
 log(){return new Complex(Math.log(this.abs()),this.arg())}
 sqrt(){const r=this.abs();return new Complex(Math.sqrt((r+this.re)/2),Math.sign(this.im||1)*Math.sqrt(Math.max(0,(r-this.re)/2)))}
 pow(z){return this.log().mul(Complex.from(z)).exp()}
 toString(){return `${this.re}${this.im<0?"":"+"}${this.im}i`}
}
