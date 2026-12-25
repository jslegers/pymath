import test from 'node:test';
import assert from 'node:assert/strict';
import { Bounds2D, Circle2D, Ellipse2D, Arc2D, Polyline2D, ComplexPolygon2D } from '../src/geometry/index.js';

test('shape bounds intersection, union and expansion',()=>{
 const a=new Bounds2D(0,0,2,2),b=new Bounds2D(1,1,3,4);
 assert.deepEqual(a.intersection(b).toJSON(),[1,1,2,2]);
 assert.deepEqual(a.union(b).toJSON(),[0,0,3,4]);
 assert.equal(a.expand(1).area,16);
 assert.equal(a.intersects(b),true);
});
test('circle and rotated ellipse measurements and sampling',()=>{
 const c=new Circle2D([1,2],2);
 assert.ok(Math.abs(c.area-4*Math.PI)<1e-12);
 assert.deepEqual(c.pointAt(0),[3,2]);
 assert.equal(c.toPolygon(12).coordinates.length,12);
 const e=new Ellipse2D([0,0],3,1,Math.PI/2);
 assert.ok(Math.abs(e.bounds.width-2)<1e-10);
 assert.ok(Math.abs(e.area-3*Math.PI)<1e-12);
});
test('arc sweep and polyline length, interpolation, resampling, simplification',()=>{
 const arc=new Arc2D([0,0],2,0,Math.PI/2);
 assert.ok(Math.abs(arc.length-Math.PI)<1e-12);
 assert.ok(Math.abs(arc.pointAt(1)[0])<1e-12 && Math.abs(arc.pointAt(1)[1]-2)<1e-12);
 const line=new Polyline2D([[0,0],[1,0],[2,0],[3,0]]);
 assert.equal(line.length,3);
 assert.deepEqual(line.pointAt(0.5),[1.5,0]);
 assert.equal(line.resample(0.5).coordinates.length,7);
 assert.deepEqual(line.simplify(0.01).coordinates,[[0,0],[3,0]]);
});
test('complex polygon supports holes and area accounting',()=>{
 const p=new ComplexPolygon2D([[0,0],[10,0],[10,10],[0,10]],[[[2,2],[4,2],[4,4],[2,4]]]);
 assert.equal(p.area,96);
 assert.equal(p.contains([1,1]),true);
 assert.equal(p.contains([3,3]),false);
 assert.equal(p.contains([2,3]),false);
 assert.equal(p.contains([2,3],{boundary:false}),false);
});
