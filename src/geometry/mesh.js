/** Lightweight 3D math and indexed triangle mesh utilities. */
export class Vector3 {
  constructor(x=0,y=0,z=0){if(![x,y,z].every(Number.isFinite))throw new TypeError('Vector components must be finite');this.x=x;this.y=y;this.z=z;}
  add(v){return new Vector3(this.x+v.x,this.y+v.y,this.z+v.z);}
  subtract(v){return new Vector3(this.x-v.x,this.y-v.y,this.z-v.z);}
  scale(s){return new Vector3(this.x*s,this.y*s,this.z*s);}
  dot(v){return this.x*v.x+this.y*v.y+this.z*v.z;}
  cross(v){return new Vector3(this.y*v.z-this.z*v.y,this.z*v.x-this.x*v.z,this.x*v.y-this.y*v.x);}
  get length(){return Math.hypot(this.x,this.y,this.z);}
  normalize(){return this.scale(1/this.length);}
  toArray(){return [this.x,this.y,this.z];}
}
export class Quaternion {
  constructor(x=0,y=0,z=0,w=1){Object.assign(this,{x,y,z,w});}
  static fromAxisAngle(axis,angle){const a=axis instanceof Vector3?axis:new Vector3(...axis),n=a.normalize(),s=Math.sin(angle/2);return new Quaternion(n.x*s,n.y*s,n.z*s,Math.cos(angle/2));}
  multiply(q){return new Quaternion(this.w*q.x+this.x*q.w+this.y*q.z-this.z*q.y,this.w*q.y-this.x*q.z+this.y*q.w+this.z*q.x,this.w*q.z+this.x*q.y-this.y*q.x+this.z*q.w,this.w*q.w-this.x*q.x-this.y*q.y-this.z*q.z);}
  rotate(v){const qv=new Quaternion(v.x,v.y,v.z,0),inv=new Quaternion(-this.x,-this.y,-this.z,this.w),r=this.multiply(qv).multiply(inv);return new Vector3(r.x,r.y,r.z);}
}
export class Matrix4 {
  constructor(elements){this.elements=elements?Array.from(elements):[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];if(this.elements.length!==16)throw new TypeError('Matrix4 requires 16 elements');}
  static identity(){return new Matrix4();}
  static translation(x,y,z){const m=new Matrix4();m.elements[12]=x;m.elements[13]=y;m.elements[14]=z;return m;}
  transformPoint(v){const e=this.elements,x=v.x,y=v.y,z=v.z,w=e[3]*x+e[7]*y+e[11]*z+e[15];return new Vector3((e[0]*x+e[4]*y+e[8]*z+e[12])/w,(e[1]*x+e[5]*y+e[9]*z+e[13])/w,(e[2]*x+e[6]*y+e[10]*z+e[14])/w);}
  multiply(m){const a=this.elements,b=m.elements,o=Array(16).fill(0);for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return new Matrix4(o);}
}
export class Mesh {
  constructor(positions,indices){if(!Array.isArray(positions)||positions.length%3)throw new TypeError('positions must be a flat xyz array');this.positions=Float64Array.from(positions);this.indices=Uint32Array.from(indices??[]);if(this.indices.some(i=>i>=positions.length/3)||this.indices.length%3)throw new RangeError('Invalid triangle indices');}
  get vertexCount(){return this.positions.length/3;}
  get triangleCount(){return this.indices.length/3;}
  boundingBox(){if(!this.vertexCount)return null;const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];for(let i=0;i<this.positions.length;i+=3)for(let k=0;k<3;k++){min[k]=Math.min(min[k],this.positions[i+k]);max[k]=Math.max(max[k],this.positions[i+k]);}return {min,max};}
  surfaceArea(){let area=0;for(let i=0;i<this.indices.length;i+=3){const v=k=>new Vector3(...this.positions.slice(this.indices[i+k]*3,this.indices[i+k]*3+3));area+=v(1).subtract(v(0)).cross(v(2).subtract(v(0))).length/2;}return area;}
  computeNormals(){const n=new Float64Array(this.positions.length);for(let i=0;i<this.indices.length;i+=3){const ids=[this.indices[i],this.indices[i+1],this.indices[i+2]],v=k=>new Vector3(...this.positions.slice(ids[k]*3,ids[k]*3+3)),normal=v(1).subtract(v(0)).cross(v(2).subtract(v(0)));for(const id of ids){n[id*3]+=normal.x;n[id*3+1]+=normal.y;n[id*3+2]+=normal.z;}}for(let i=0;i<n.length;i+=3){const l=Math.hypot(n[i],n[i+1],n[i+2])||1;n[i]/=l;n[i+1]/=l;n[i+2]/=l;}return n;}
  transform(matrix){for(let i=0;i<this.positions.length;i+=3){const p=matrix.transformPoint(new Vector3(...this.positions.slice(i,i+3)));this.positions.set(p.toArray(),i);}return this;}
}
