/** Robust-ish planar predicates; tolerance is expressed in coordinate units. */
import { point } from './primitives.js';
export function orientation(a,b,c) {
  a=point(a); b=point(b); c=point(c);
  return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
export function pointOnSegment(p,a,b,tolerance=1e-10) {
  p=point(p); a=point(a); b=point(b);
  const cross=Math.abs(orientation(a,b,p));
  const scale=Math.max(1,Math.hypot(b.x-a.x,b.y-a.y));
  return cross<=tolerance*scale &&
    p.x>=Math.min(a.x,b.x)-tolerance && p.x<=Math.max(a.x,b.x)+tolerance &&
    p.y>=Math.min(a.y,b.y)-tolerance && p.y<=Math.max(a.y,b.y)+tolerance;
}
export function segmentIntersection(a,b,c,d,tolerance=1e-10) {
  a=point(a); b=point(b); c=point(c); d=point(d);
  const r={x:b.x-a.x,y:b.y-a.y}, s={x:d.x-c.x,y:d.y-c.y};
  const cross=r.x*s.y-r.y*s.x, q={x:c.x-a.x,y:c.y-a.y};
  if (Math.abs(cross)<=tolerance) {
    if (Math.abs(q.x*r.y-q.y*r.x)>tolerance) return null;
    const rr=r.x*r.x+r.y*r.y;
    if (!rr) return a.equals(c,tolerance)?a:null;
    const t0=(q.x*r.x+q.y*r.y)/rr, t1=t0+(s.x*r.x+s.y*r.y)/rr;
    const lo=Math.max(0,Math.min(t0,t1)), hi=Math.min(1,Math.max(t0,t1));
    if (lo>hi+tolerance) return null;
    return { type:'overlap', start:[a.x+lo*r.x,a.y+lo*r.y], end:[a.x+hi*r.x,a.y+hi*r.y] };
  }
  const t=(q.x*s.y-q.y*s.x)/cross, u=(q.x*r.y-q.y*r.x)/cross;
  if (t < -tolerance || t > 1+tolerance || u < -tolerance || u > 1+tolerance) return null;
  return { type:'point', point:[a.x+t*r.x,a.y+t*r.y], t, u };
}
export function pointInRing(p, ring, tolerance=1e-10) {
  p=point(p); let inside=false;
  for(let i=0,j=ring.length-1;i<ring.length;j=i++) {
    const a=point(ring[j]), b=point(ring[i]);
    if(pointOnSegment(p,a,b,tolerance)) return 0;
    if((a.y>p.y)!==(b.y>p.y) && p.x < (b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x) inside=!inside;
  }
  return inside?1:-1;
}
