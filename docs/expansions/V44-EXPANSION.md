# v44 — Computational Geometry

v44 adds a dependency-free computational geometry surface as a new `pymath/geometry`
subpath and the `geometry` namespace on the main entry point.

## Modules

- **Primitives:** `Point2`, `Vector2`, `LineSegment`.
- **Topology:** orientation, point-on-segment, segment intersections (including collinear overlap), and point-in-ring classification.
- **Polygons:** area, centroid, convexity, containment, and convex-clipping intersection.
- **Buffering:** miter-offset polygon construction with a configurable miter limit.
- **Geodesics:** spherical distance/bearing/interpolation and Vincenty ellipsoidal inverse distance (with a spherical fallback if iteration does not converge).
- **3D mesh:** `Vector3`, `Quaternion`, `Matrix4`, indexed `Mesh`, bounds, surface area, normals, and transforms.
- **SDF:** circle/rectangle signed distances and union/intersection/difference composition.

## Usage

```js
import { Polygon, offsetPolygon, haversineDistance, Mesh, SDF } from 'pymath/geometry';
// Or: import { geometry } from 'pymath';

const a = new Polygon([[0, 0], [4, 0], [4, 4], [0, 4]]);
const b = new Polygon([[2, 2], [6, 2], [6, 6], [2, 6]]);
const overlap = a.intersection(b);
console.log(overlap?.area); // 4
console.log(offsetPolygon(a, 1).area);
console.log(haversineDistance([0, 0], [1, 0]));
const circle = SDF.circle([0, 0], 2);
console.log(circle([0, 0])); // -2
const mesh = new Mesh([0,0,0, 1,0,0, 0,1,0], [0,1,2]);
console.log(mesh.surfaceArea()); // 0.5
```

## Scope and numerical notes

- Polygon `intersection` uses Sutherland–Hodgman clipping and currently requires the
  clipping polygon to be convex. `union` supports disjoint polygons or containment;
  overlapping non-contained union is explicitly rejected. `difference` supports
  disjoint polygons and cases where the other polygon fully covers the subject; general clipping with holes is not yet
  implemented. `symmetricDifference` inherits those limits.
- `offsetPolygon` is a miter-offset operation intended for simple polygons. It does
  not resolve self-intersections or generate round/bevel joins. It rejects excessive
  miters rather than silently producing unbounded spikes.
- Planar predicates use a configurable coordinate tolerance; they are not exact
  arithmetic predicates.
- Geodesic coordinates are `[longitude, latitude]` in degrees and distances are metres.
  Vincenty may fall back to a spherical approximation for near-antipodal cases.
- Mesh positions are flat xyz arrays and indices describe triangles. Mesh operations
  do not parse glTF or perform manifold repair.
- SDF values are negative inside, zero on the boundary, and positive outside.

These limits are deliberate: v44 establishes a tested native-JavaScript foundation
without importing the attachment's legacy AMD/browser-loader dependencies.
