# Computational geometry (v44)

Import from `pymath/geometry`, or use the `geometry` namespace from the main entry point.

```js
import { Polygon, Point2, segmentIntersection, offsetPolygon, Mesh, SDF } from 'pymath/geometry';
import { geometry } from 'pymath';
```

## 2D primitives

- `Point2(x, y)`: immutable point with `equals`, `distanceTo`, and `toArray`.
- `Vector2(x, y)`: vector arithmetic, dot/cross products, length and normalization.
- `LineSegment(a, b)`: segment length, closest point, and point distance.

## Topology

- `orientation(a, b, c)`: signed 2D cross product.
- `pointOnSegment(p, a, b, tolerance?)`.
- `segmentIntersection(a, b, c, d, tolerance?)`: point result, collinear overlap result, or `null`.
- `pointInRing(p, ring, tolerance?)`: `1` inside, `0` boundary, `-1` outside.

## Polygons and offsets

- `Polygon(ring)` / `Polygon.fromPoints(ring)`.
- Read-only-style accessors: `area`, `centroid`, `isConvex`; methods `contains`, `toJSON`, `intersection`, `union`, `difference`, `symmetricDifference`.
- `signedArea(ring)`, `isConvex(ring)`.
- `offsetPolygon(polygon, distance, { miterLimit })` and alias `bufferPolygon`.

Boolean limitations are important: clipping intersection requires a convex clip ring; union is limited to disjoint polygons or containment; difference is limited to disjoint polygons or cases where the other polygon fully covers the subject. General overlapping union/difference, holes, and repair are not implemented.

## Geodesics

- `haversineDistance(a, b, { radius })`: spherical distance in metres.
- `initialBearing(a, b)`: initial bearing in degrees clockwise from north.
- `interpolateGreatCircle(a, b, fraction, { radius })`: `[longitude, latitude]` in degrees.
- `vincentyDistance(a, b, options)`: ellipsoidal inverse distance in metres.

## 3D meshes

- `Vector3`, `Quaternion`, `Matrix4`, `Mesh`.
- `Mesh` accepts a flat xyz positions array and optional triangle index array.
- Mesh methods: `boundingBox`, `surfaceArea`, `computeNormals`, `transform`.

## Signed distance functions

`SDF.circle`, `SDF.rectangle`, `SDF.union`, `SDF.intersection`, `SDF.difference`, and `SDF.smoothUnion`. Distances are negative inside and positive outside.

See the [v44 expansion guide](../expansions/V44-EXPANSION.md) for examples and numerical caveats.

## v45 shape-oriented geometry

v45 adds shape objects inspired by the supplied shape-model reference. These are
dependency-free Cartesian 2D types; coordinates are `[x, y]` and arc angles are
in radians.

```js
import { geometry } from 'pymath';

const bounds = new geometry.Bounds2D(0, 0, 10, 8);
const circle = new geometry.Circle2D([2, 3], 4);
const ellipse = new geometry.Ellipse2D([0, 0], 5, 2, Math.PI / 4);
const arc = new geometry.Arc2D([0, 0], 3, 0, Math.PI);
const path = new geometry.Polyline2D([[0, 0], [2, 0], [2, 3]]);
const region = new geometry.ComplexPolygon2D(
  [[0, 0], [10, 0], [10, 10], [0, 10]],
  [[[2, 2], [4, 2], [4, 4], [2, 4]]]
);
```

- `Bounds2D`: extents, area, center, containment, intersection, union and expansion.
- `Circle2D` / `Ellipse2D`: measurements, analytic bounds, point sampling and polygon approximation.
- `Arc2D`: directed angular sweep, length, point evaluation, polyline approximation and sampled bounds.
- `Polyline2D`: length, bounds, normalized distance interpolation, maximum-segment resampling and Douglas–Peucker simplification.
- `ComplexPolygon2D`: one exterior ring plus interior holes, net area, bounds and point containment.

These additions complement rather than replace the lower-level `Polygon`, `Point2`,
`LineSegment`, topology, geodesic and mesh APIs. `ComplexPolygon2D` currently
validates that hole starting points lie inside the shell; it is not a full ring
validity/intersection validator. Polygon Boolean operations and robust arbitrary
offsets remain separate limitations documented in v44.
