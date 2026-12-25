/** Shape-oriented 2D geometry inspired by the shape model in the supplied reference.
 * Coordinates are Cartesian [x,y]; angles are radians unless stated otherwise.
 */
import { point } from './primitives.js';
import { Polygon, signedArea } from './polygon.js';
import { pointInRing } from './topology.js';

const finite=(v,n)=>{if(!Number.isFinite(v))throw new TypeError(`${n} must be finite`);return v;};
const pair=p=>point(p).toArray();

export class Bounds2D {
  constructor(minX,minY,maxX,maxY){
    [minX,minY,maxX,maxY].forEach((v,i)=>finite(v,['minX','minY','maxX','maxY'][i]));
    if(maxX<minX||maxY<minY)throw new RangeError('Bounds maximums must not be below minimums');
    Object.assign(this,{minX,minY,maxX,maxY});Object.freeze(this);
  }
  static fromPoints(points){
    if(!Array.isArray(points)||!points.length) return null;
    const ps=points.map(pair),xs=ps.map(p=>p[0]),ys=ps.map(p=>p[1]);
    return new Bounds2D(Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys));
  }
  get width(){return this.maxX-this.minX;} get height(){return this.maxY-this.minY;}
  get area(){return this.width*this.height;}
  get center(){return [(this.minX+this.maxX)/2,(this.minY+this.maxY)/2];}
  contains(p,tolerance=0){p=pair(p);return p[0]>=this.minX-tolerance&&p[0]<=this.maxX+tolerance&&p[1]>=this.minY-tolerance&&p[1]<=this.maxY+tolerance;}
  intersects(b,tolerance=0){return this.minX<=b.maxX+tolerance&&this.maxX>=b.minX-tolerance&&this.minY<=b.maxY+tolerance&&this.maxY>=b.minY-tolerance;}
  intersection(b){if(!this.intersects(b))return null;return new Bounds2D(Math.max(this.minX,b.minX),Math.max(this.minY,b.minY),Math.min(this.maxX,b.maxX),Math.min(this.maxY,b.maxY));}
  union(b){return new Bounds2D(Math.min(this.minX,b.minX),Math.min(this.minY,b.minY),Math.max(this.maxX,b.maxX),Math.max(this.maxY,b.maxY));}
  expand(distance){finite(distance,'distance');return new Bounds2D(this.minX-distance,this.minY-distance,this.maxX+distance,this.maxY+distance);}
  toJSON(){return [this.minX,this.minY,this.maxX,this.maxY];}
}

export class Circle2D {
  constructor(center,radius){this.center=pair(center);this.radius=finite(radius,'radius');if(radius<0)throw new RangeError('radius must be non-negative');}
  get area(){return Math.PI*this.radius*this.radius;} get circumference(){return 2*Math.PI*this.radius;}
  get bounds(){const [x,y]=this.center,r=this.radius;return new Bounds2D(x-r,y-r,x+r,y+r);}
  contains(p,{boundary=true,tolerance=1e-10}={}){const d=Math.hypot(...pair(p).map((v,i)=>v-this.center[i]));return boundary?d<=this.radius+tolerance:d<this.radius-tolerance;}
  pointAt(angle){finite(angle,'angle');return [this.center[0]+this.radius*Math.cos(angle),this.center[1]+this.radius*Math.sin(angle)];}
  toPolygon(segments=64){if(!Number.isInteger(segments)||segments<3)throw new RangeError('segments must be an integer >= 3');return new Polygon(Array.from({length:segments},(_,i)=>this.pointAt(2*Math.PI*i/segments)));}
}

export class Ellipse2D {
  constructor(center,radiusX,radiusY,rotation=0){this.center=pair(center);this.radiusX=finite(radiusX,'radiusX');this.radiusY=finite(radiusY,'radiusY');this.rotation=finite(rotation,'rotation');if(radiusX<0||radiusY<0)throw new RangeError('Ellipse radii must be non-negative');}
  get area(){return Math.PI*this.radiusX*this.radiusY;}
  get bounds(){const c=Math.cos(this.rotation),s=Math.sin(this.rotation),rx=Math.hypot(this.radiusX*c,this.radiusY*s),ry=Math.hypot(this.radiusX*s,this.radiusY*c),[x,y]=this.center;return new Bounds2D(x-rx,y-ry,x+rx,y+ry);}
  pointAt(angle){const x=this.radiusX*Math.cos(angle),y=this.radiusY*Math.sin(angle),c=Math.cos(this.rotation),s=Math.sin(this.rotation);return [this.center[0]+x*c-y*s,this.center[1]+x*s+y*c];}
  toPolygon(segments=64){if(!Number.isInteger(segments)||segments<3)throw new RangeError('segments must be an integer >= 3');return new Polygon(Array.from({length:segments},(_,i)=>this.pointAt(2*Math.PI*i/segments)));}
}

export class Arc2D {
  constructor(center,radius,startAngle,endAngle,{clockwise=false}={}){this.center=pair(center);this.radius=finite(radius,'radius');this.startAngle=finite(startAngle,'startAngle');this.endAngle=finite(endAngle,'endAngle');this.clockwise=!!clockwise;if(radius<0)throw new RangeError('radius must be non-negative');}
  get sweep(){let d=this.endAngle-this.startAngle;if(this.clockwise){while(d>0)d-=2*Math.PI;}else{while(d<0)d+=2*Math.PI;}return d;}
  get length(){return Math.abs(this.sweep)*this.radius;}
  pointAt(t){finite(t,'t');const a=this.startAngle+this.sweep*t;return [this.center[0]+this.radius*Math.cos(a),this.center[1]+this.radius*Math.sin(a)];}
  toPolyline(segments=Math.max(2,Math.ceil(Math.abs(this.sweep)*this.radius/2))){if(!Number.isInteger(segments)||segments<1)throw new RangeError('segments must be a positive integer');return new Polyline2D(Array.from({length:segments+1},(_,i)=>this.pointAt(i/segments)));}
  get bounds(){return Bounds2D.fromPoints(this.toPolyline(128).coordinates);}
}

export class Polyline2D {
  constructor(coordinates){if(!Array.isArray(coordinates)||coordinates.length<2)throw new TypeError('Polyline requires at least two points');this.coordinates=coordinates.map(pair);}
  get length(){let n=0;for(let i=1;i<this.coordinates.length;i++)n+=Math.hypot(this.coordinates[i][0]-this.coordinates[i-1][0],this.coordinates[i][1]-this.coordinates[i-1][1]);return n;}
  get bounds(){return Bounds2D.fromPoints(this.coordinates);}
  pointAt(t){finite(t,'t');if(t<0||t>1)throw new RangeError('t must be in [0,1]');const target=t*this.length;let walked=0;for(let i=1;i<this.coordinates.length;i++){const a=this.coordinates[i-1],b=this.coordinates[i],d=Math.hypot(b[0]-a[0],b[1]-a[1]);if(walked+d>=target||i===this.coordinates.length-1){const f=d?(target-walked)/d:0;return [a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f];}walked+=d;}return [...this.coordinates[0]];}
  resample(maxSegmentLength){finite(maxSegmentLength,'maxSegmentLength');if(maxSegmentLength<=0)throw new RangeError('maxSegmentLength must be positive');const out=[this.coordinates[0]];for(let i=1;i<this.coordinates.length;i++){const a=this.coordinates[i-1],b=this.coordinates[i],d=Math.hypot(b[0]-a[0],b[1]-a[1]),n=Math.ceil(d/maxSegmentLength);for(let j=1;j<=n;j++){const t=j/n;out.push([a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t]);}}return new Polyline2D(out);}
  simplify(tolerance){finite(tolerance,'tolerance');if(tolerance<0)throw new RangeError('tolerance must be non-negative');if(this.coordinates.length<=2||tolerance===0)return new Polyline2D(this.coordinates);const sq=tolerance*tolerance,distSq=(p,a,b)=>{let x=b[0]-a[0],y=b[1]-a[1],l=x*x+y*y,t=l?Math.max(0,Math.min(1,((p[0]-a[0])*x+(p[1]-a[1])*y)/l)):0,dx=p[0]-(a[0]+t*x),dy=p[1]-(a[1]+t*y);return dx*dx+dy*dy;};const keep=new Set([0,this.coordinates.length-1]),stack=[[0,this.coordinates.length-1]];while(stack.length){const [a,b]=stack.pop();let best=sq,index=-1;for(let i=a+1;i<b;i++){const d=distSq(this.coordinates[i],this.coordinates[a],this.coordinates[b]);if(d>best){best=d;index=i;}}if(index>=0){keep.add(index);stack.push([a,index],[index,b]);}}return new Polyline2D([...keep].sort((a,b)=>a-b).map(i=>this.coordinates[i]));}
}

export class ComplexPolygon2D {
  constructor(shell,holes=[]){this.shell=shell instanceof Polygon?shell:new Polygon(shell);this.holes=holes.map(h=>h instanceof Polygon?h:new Polygon(h));for(const h of this.holes){if(!this.shell.contains(h.coordinates[0]))throw new RangeError('Every hole must lie inside the exterior ring');}}
  get area(){return this.shell.area-this.holes.reduce((s,h)=>s+h.area,0);}
  get bounds(){return Bounds2D.fromPoints(this.shell.coordinates);}
  contains(p,{boundary=true,tolerance=1e-10}={}){if(!this.shell.contains(p,{boundary,tolerance}))return false;return !this.holes.some(h=>{const state=pointInRing(p,h.coordinates,tolerance);return state===1||state===0;});}
  get rings(){return [this.shell.toJSON(),...this.holes.map(h=>h.toJSON())];}
}
