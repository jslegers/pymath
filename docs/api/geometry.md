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
