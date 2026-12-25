# Changelog — v45

## Added
- Added shape-oriented Cartesian 2D geometry types inspired by the supplied shape library:
  `Bounds2D`, `Circle2D`, `Ellipse2D`, `Arc2D`, `Polyline2D`, and `ComplexPolygon2D`.
- Added bounds union/intersection/expansion and analytic circle/rotated-ellipse bounds.
- Added arc sweep, length, point evaluation and polyline approximation.
- Added polyline distance interpolation, resampling and Douglas–Peucker simplification.
- Added polygon shell/hole area accounting and hole-aware containment.
- Exported the new types through `pymath/geometry` and the main `geometry` namespace.
- Added API documentation and focused regression tests.

## Compatibility and scope
- Existing v44 geometry APIs remain unchanged.
- The reference archive uses an AMD/RequireJS architecture and has dependencies outside
  the supplied shape package. Its code was treated as design inspiration; no legacy
  implementation or third-party dependency was copied.
- Coordinate formats such as UTM/MGRS, full geodetic shape hierarchies, CAD constraints,
  general-purpose shape factories, and arbitrary polygon Boolean operations are not
  claimed as implemented in v45.
