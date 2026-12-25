import test from 'node:test';
import { geometry } from '../src/index.js';
import assert from 'node:assert/strict';
import {
  Point2, Vector2, LineSegment, orientation, pointOnSegment, segmentIntersection,
  pointInRing, Polygon, offsetPolygon, haversineDistance, vincentyDistance,
  interpolateGreatCircle, Vector3, Quaternion, Matrix4, Mesh, SDF
} from '../src/geometry/index.js';

test('2D primitives and topology predicates',()=>{
  assert.equal(new Point2(0,0).distanceTo([3,4]),5);
  assert.equal(new Vector2(1,0).cross(new Vector2(0,1)),1);
  assert.equal(new LineSegment([0,0],[2,0]).distanceTo([1,2]),2);
  assert.equal(orientation([0,0],[1,0],[0,1]),1);
  assert.equal(pointOnSegment([1,0],[0,0],[2,0]),true);
  assert.deepEqual(segmentIntersection([0,0],[2,2],[0,2],[2,0]).point,[1,1]);
  assert.equal(segmentIntersection([0,0],[1,0],[2,0],[3,0]),null);
  assert.equal(pointInRing([1,1],[[0,0],[2,0],[2,2],[0,2]]),1);
});
test('polygon area, centroid, containment and convex intersection',()=>{
  const a=new Polygon([[0,0],[4,0],[4,4],[0,4]]);
  const b=new Polygon([[2,2],[6,2],[6,6],[2,6]]);
  assert.equal(a.area,16);
  assert.deepEqual(a.centroid,[2,2]);
  assert.equal(a.contains([2,2]),true);
  assert.equal(a.intersection(b).area,4);
  assert.equal(a.union(new Polygon([[8,8],[9,8],[9,9],[8,9]])).length,2);
});
test('polygon offset produces expanded rectangle',()=>{
  const p=new Polygon([[0,0],[4,0],[4,3],[0,3]]);
  assert.equal(offsetPolygon(p,1).area,30);
});
test('geodesic functions return sensible metre distances',()=>{
  const d=haversineDistance([0,0],[1,0]);
  assert.ok(d>111000&&d<112000);
  assert.ok(Math.abs(vincentyDistance([0,0],[1,0])-d)<200);
  const mid=interpolateGreatCircle([0,0],[2,0],0.5);
  assert.ok(Math.abs(mid[0]-1)<1e-8);
});
test('3D mesh, transforms and signed distances',()=>{
  const v=new Vector3(1,0,0);
  assert.deepEqual(v.cross(new Vector3(0,1,0)).toArray(),[0,0,1]);
  const q=Quaternion.fromAxisAngle([0,0,1],Math.PI/2);
  const rotated=q.rotate(v);
  assert.ok(Math.abs(rotated.y-1)<1e-10);
  const m=new Mesh([0,0,0,1,0,0,0,1,0],[0,1,2]);
  assert.equal(m.surfaceArea(),0.5);
  assert.deepEqual(m.boundingBox().max,[1,1,0]);
  assert.deepEqual(Matrix4.translation(1,2,3).transformPoint(v).toArray(),[2,2,3]);
  assert.equal(SDF.circle([0,0],2)([0,0]),-2);
  assert.equal(SDF.union(SDF.circle([0,0],1),SDF.circle([3,0],1))([0,0]),-1);
});

test('geometry is exposed from the main library entry point',()=>{ assert.equal(geometry.Polygon, Polygon); });
