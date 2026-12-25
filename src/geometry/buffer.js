/** Miter-offset buffering for simple convex polygons. */
import { Polygon, signedArea } from './polygon.js';
export function offsetPolygon(polygon,distance,{miterLimit=10}={}) {
  const ring=polygon instanceof Polygon?polygon.coordinates:polygon;
  if(!Array.isArray(ring)||ring.length<3) throw new TypeError('Expected polygon ring');
  if(!Number.isFinite(distance)||!Number.isFinite(miterLimit)||miterLimit<=0) throw new TypeError('Invalid offset options');
  const area=signedArea(ring); if(!area) throw new RangeError('Degenerate polygon');
  const lines=ring.map((p,i)=>{
    const q=ring[(i+1)%ring.length],dx=q[0]-p[0],dy=q[1]-p[1],len=Math.hypot(dx,dy);
    if(!len) throw new RangeError('Polygon contains duplicate adjacent vertices');
    const nx=(area>0?dy:-dy)/len,ny=(area>0?-dx:dx)/len;
    return {p:[p[0]+nx*distance,p[1]+ny*distance],d:[dx,dy]};
  });
  const out=[];
  for(let i=0;i<lines.length;i++){
    const a=lines[(i+lines.length-1)%lines.length],b=lines[i];
    const cross=a.d[0]*b.d[1]-a.d[1]*b.d[0];
    if(Math.abs(cross)<1e-12){out.push(b.p);continue;}
    const t=((b.p[0]-a.p[0])*b.d[1]-(b.p[1]-a.p[1])*b.d[0])/cross;
    const x=a.p[0]+t*a.d[0],y=a.p[1]+t*a.d[1];
    const m=Math.hypot(x-ring[i][0],y-ring[i][1]);
    if(m>Math.abs(distance)*miterLimit+1e-10) throw new RangeError('Offset exceeds miter limit');
    out.push([x,y]);
  }
  return new Polygon(out);
}
export function bufferPolygon(polygon,distance,options){return offsetPolygon(polygon,distance,options);}
