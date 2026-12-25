/** Polygon utilities and convex-polygon clipping operations. Rings are arrays of [x,y]. */
import { point } from './primitives.js';
import { pointInRing, orientation } from './topology.js';
export function signedArea(ring) {
  let s=0; for(let i=0;i<ring.length;i++){const a=point(ring[i]),b=point(ring[(i+1)%ring.length]);s+=a.x*b.y-b.x*a.y;} return s/2;
}
export function isConvex(ring,tol=1e-10) {
  if(ring.length<3) return false; let sign=0;
  for(let i=0;i<ring.length;i++){const c=orientation(ring[i],ring[(i+1)%ring.length],ring[(i+2)%ring.length]);if(Math.abs(c)<=tol)continue;const s=Math.sign(c);if(sign&&s!==sign)return false;sign=s;}
  return sign!==0;
}
export class Polygon {
  constructor(ring) {
    if(!Array.isArray(ring)||ring.length<3) throw new TypeError('Polygon requires at least three vertices');
    this.coordinates=ring.map(v=>point(v).toArray());
    if(this.coordinates.length>3 && this.coordinates[0][0]===this.coordinates.at(-1)[0] && this.coordinates[0][1]===this.coordinates.at(-1)[1]) this.coordinates.pop();
    if(Math.abs(signedArea(this.coordinates))<1e-14) throw new RangeError('Polygon area must be non-zero');
  }
  static fromPoints(ring){return new Polygon(ring);}
  get area(){return Math.abs(signedArea(this.coordinates));}
  get isConvex(){return isConvex(this.coordinates);}
  get centroid(){
    let x=0,y=0,a=0;const r=this.coordinates;
    for(let i=0;i<r.length;i++){const p=r[i],q=r[(i+1)%r.length],c=p[0]*q[1]-q[0]*p[1];x+=(p[0]+q[0])*c;y+=(p[1]+q[1])*c;a+=c;}
    return [x/(3*a),y/(3*a)];
  }
  contains(p,{boundary=true,tolerance=1e-10}={}){const v=pointInRing(p,this.coordinates,tolerance);return v===1||(boundary&&v===0);}
  toJSON(){return this.coordinates.map(p=>[...p]);}
  intersection(other){
    other=asPolygon(other); if(!other.isConvex) throw new RangeError('Intersection currently requires a convex clipping polygon');
    let output=this.toJSON(), clip=other.toJSON(), sign=Math.sign(signedArea(clip));
    for(let i=0;i<clip.length&&output.length;i++){
      const a=clip[i],b=clip[(i+1)%clip.length],input=output;output=[];
      const inside=p=>sign*orientation(a,b,p)>=-1e-10;
      const intersect=(p,q)=>{const dx=q[0]-p[0],dy=q[1]-p[1],ex=b[0]-a[0],ey=b[1]-a[1],den=dx*ey-dy*ex;if(Math.abs(den)<1e-14)return q;const t=((a[0]-p[0])*ey-(a[1]-p[1])*ex)/den;return [p[0]+t*dx,p[1]+t*dy];};
      for(let j=0;j<input.length;j++){const cur=input[j],prev=input[(j+input.length-1)%input.length],ci=inside(cur),pi=inside(prev);if(ci){if(!pi)output.push(intersect(prev,cur));output.push(cur);}else if(pi)output.push(intersect(prev,cur));}
    }
    return output.length>=3&&Math.abs(signedArea(output))>1e-12?new Polygon(output):null;
  }
  union(other){
    other=asPolygon(other);
    if(!this.intersection(other)) return [this,other];
    if(other.contains(this.coordinates[0])&&other.area>=this.area)return other;
    if(this.contains(other.coordinates[0])&&this.area>=other.area)return this;
    throw new RangeError('Union of overlapping polygons is not yet supported; use convex intersection or disjoint union');
  }
  difference(other){
    other=asPolygon(other);
    if(!this.intersection(other)) return [this];
    if(other.contains(this.coordinates[0])&&other.area>=this.area)return [];
    throw new RangeError('General polygon difference is not yet supported');
  }
  symmetricDifference(other){return [...this.difference(other),...asPolygon(other).difference(this)];}
}
function asPolygon(p){return p instanceof Polygon?p:new Polygon(p);}
