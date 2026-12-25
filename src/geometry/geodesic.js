/** Spherical and ellipsoidal geodesic helpers (longitude/latitude in degrees). */
const rad=d=>d*Math.PI/180, deg=r=>r*180/Math.PI;
export function haversineDistance(a,b,{radius=6371008.8}={}) {
  const [lon1,lat1]=a.map(rad),[lon2,lat2]=b.map(rad),dlat=lat2-lat1,dlon=lon2-lon1;
  const h=Math.sin(dlat/2)**2+Math.cos(lat1)*Math.cos(lat2)*Math.sin(dlon/2)**2;
  return 2*radius*Math.asin(Math.min(1,Math.sqrt(h)));
}
export function initialBearing(a,b){
  const [l1,p1]=a.map(rad),[l2,p2]=b.map(rad),dl=l2-l1;
  return (deg(Math.atan2(Math.sin(dl)*Math.cos(p2),Math.cos(p1)*Math.sin(p2)-Math.sin(p1)*Math.cos(p2)*Math.cos(dl)))+360)%360;
}
export function interpolateGreatCircle(a,b,f,{radius=6371008.8}={}){
  if(!Number.isFinite(f))throw new TypeError('fraction must be finite');
  const [l1,p1]=a.map(rad),[l2,p2]=b.map(rad);
  const va=[Math.cos(p1)*Math.cos(l1),Math.cos(p1)*Math.sin(l1),Math.sin(p1)];
  const vb=[Math.cos(p2)*Math.cos(l2),Math.cos(p2)*Math.sin(l2),Math.sin(p2)];
  const dot=Math.max(-1,Math.min(1,va.reduce((s,v,i)=>s+v*vb[i],0))),omega=Math.acos(dot);
  if(omega<1e-12)return [...a];
  const k=Math.sin((1-f)*omega)/Math.sin(omega),m=Math.sin(f*omega)/Math.sin(omega);
  const v=va.map((x,i)=>k*x+m*vb[i]);return [deg(Math.atan2(v[1],v[0])),deg(Math.atan2(v[2],Math.hypot(v[0],v[1])))];
}
export function vincentyDistance(a,b,{semiMajor=6378137,flattening=1/298.257223563,maxIterations=200,tolerance=1e-12}={}){
  const [L1,P1]=a.map(rad),[L2,P2]=b.map(rad),U1=Math.atan((1-flattening)*Math.tan(P1)),U2=Math.atan((1-flattening)*Math.tan(P2));
  const L=L2-L1;let lambda=L,sigma=0,sinSigma=0,cosSigma=0,sinAlpha=0,cosSqAlpha=0,cos2SigmaM=0;
  for(let i=0;i<maxIterations;i++){
    const sl=Math.sin(lambda),cl=Math.cos(lambda),x=Math.cos(U2)*sl,y=Math.cos(U1)*Math.sin(U2)-Math.sin(U1)*Math.cos(U2)*cl;
    sinSigma=Math.hypot(x,y);if(!sinSigma)return 0;cosSigma=Math.sin(U1)*Math.sin(U2)+Math.cos(U1)*Math.cos(U2)*cl;sigma=Math.atan2(sinSigma,cosSigma);
    sinAlpha=Math.cos(U1)*Math.cos(U2)*sl/sinSigma;cosSqAlpha=1-sinAlpha*sinAlpha;cos2SigmaM=cosSqAlpha?cosSigma-2*Math.sin(U1)*Math.sin(U2)/cosSqAlpha:0;
    const C=flattening/16*cosSqAlpha*(4+flattening*(4-3*cosSqAlpha)),next=L+(1-C)*flattening*sinAlpha*(sigma+C*sinSigma*(cos2SigmaM+C*cosSigma*(-1+2*cos2SigmaM*cos2SigmaM)));
    if(Math.abs(next-lambda)<tolerance){lambda=next;break;}lambda=next;
    if(i===maxIterations-1)return haversineDistance(a,b,{radius:semiMajor*(1-flattening/3)});
  }
  const uSq=cosSqAlpha*(semiMajor**2-(semiMajor*(1-flattening))**2)/(semiMajor*(1-flattening))**2;
  const A=1+uSq/16384*(4096+uSq*(-768+uSq*(320-175*uSq))),B=uSq/1024*(256+uSq*(-128+uSq*(74-47*uSq)));
  const delta=B*sinSigma*(cos2SigmaM+B/4*(cosSigma*(-1+2*cos2SigmaM**2)-B/6*cos2SigmaM*(-3+4*sinSigma**2)*(-3+4*cos2SigmaM**2)));
  return semiMajor*(1-flattening)*A*(sigma-delta);
}
