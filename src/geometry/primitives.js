/** Basic 2D Cartesian geometry primitives. */
const finite = (n, name) => {
  if (!Number.isFinite(n)) throw new TypeError(`${name} must be finite`);
  return n;
};
export class Point2 {
  constructor(x, y) { this.x = finite(x, 'x'); this.y = finite(y, 'y'); Object.freeze(this); }
  equals(p, tolerance = 0) { p=point(p); return Math.hypot(this.x-p.x, this.y-p.y) <= tolerance; }
  distanceTo(p) { p=point(p); return Math.hypot(this.x-p.x, this.y-p.y); }
  toArray() { return [this.x, this.y]; }
}
export class Vector2 {
  constructor(x, y) { this.x = finite(x, 'x'); this.y = finite(y, 'y'); }
  get length() { return Math.hypot(this.x, this.y); }
  add(v) { return new Vector2(this.x+v.x, this.y+v.y); }
  subtract(v) { return new Vector2(this.x-v.x, this.y-v.y); }
  scale(k) { return new Vector2(this.x*k, this.y*k); }
  dot(v) { return this.x*v.x+this.y*v.y; }
  cross(v) { return this.x*v.y-this.y*v.x; }
  normalize() { const n=this.length; if (!n) throw new RangeError('Cannot normalize a zero vector'); return this.scale(1/n); }
}
export class LineSegment {
  constructor(a,b) { this.a = point(a); this.b = point(b); }
  get length() { return this.a.distanceTo(this.b); }
  closestPoint(p) {
    p=point(p); const dx=this.b.x-this.a.x, dy=this.b.y-this.a.y;
    const d=dx*dx+dy*dy; if (!d) return this.a;
    const t=Math.max(0,Math.min(1,((p.x-this.a.x)*dx+(p.y-this.a.y)*dy)/d));
    return new Point2(this.a.x+t*dx,this.a.y+t*dy);
  }
  distanceTo(p) { return this.closestPoint(p).distanceTo(point(p)); }
}
export function point(value) {
  if (value instanceof Point2) return value;
  if (Array.isArray(value) && value.length>=2) return new Point2(value[0],value[1]);
  if (value && typeof value==='object') return new Point2(value.x,value.y);
  throw new TypeError('Expected [x, y], {x, y}, or Point2');
}
