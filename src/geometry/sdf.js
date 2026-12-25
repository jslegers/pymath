/** Signed distance functions for common 2D shapes; negative means inside. */
export const SDF = {
  circle(center,radius){if(!(radius>=0))throw new RangeError('radius must be non-negative');return p=>Math.hypot(p[0]-center[0],p[1]-center[1])-radius;},
  rectangle(width,height,center=[0,0]){if(width<0||height<0)throw new RangeError('dimensions must be non-negative');return p=>{const x=Math.abs(p[0]-center[0])-width/2,y=Math.abs(p[1]-center[1])-height/2;return Math.hypot(Math.max(x,0),Math.max(y,0))+Math.min(Math.max(x,y),0);};},
  union(a,b){return p=>Math.min(a(p),b(p));},
  intersection(a,b){return p=>Math.max(a(p),b(p));},
  difference(a,b){return p=>Math.max(a(p),-b(p));},
  smoothUnion(a,b,k){if(!(k>0))throw new RangeError('k must be positive');return p=>{const x=a(p),y=b(p),h=Math.max(k-Math.abs(x-y),0)/k;return Math.min(x,y)-h*h*k*0.25;};}
};
