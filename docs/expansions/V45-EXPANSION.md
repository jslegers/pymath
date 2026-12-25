# v45 — Shape-oriented geometry enrichment

v45 builds on v44's computational geometry core with a higher-level 2D shape model.
The supplied shape archive informed the separation between primitives, bounds,
curves, paths and polygonal areas, but its AMD modules and external dependencies
were not transplanted.

## New APIs

- `Bounds2D`: immutable axis-aligned extents with intersection, union, containment
  and expansion.
- `Circle2D`: radius-based shape, circumference, area, analytic bounds and sampling.
- `Ellipse2D`: rotated ellipse with analytic axis-aligned bounds and sampling.
- `Arc2D`: directed circular arc with radians-based angles and polyline conversion.
- `Polyline2D`: path length, normalized interpolation, resampling and simplification.
- `ComplexPolygon2D`: polygon shell with holes, net area and hole-aware containment.

## Design choices

All new classes use Cartesian coordinates `[x, y]`, consistent with v44's 2D
geometry conventions. Curves can be approximated as polygons or polylines with an
explicit segment count. No external runtime dependency is introduced.

## Deliberate limitations

This release does not claim complete CAD parity with the reference archive.
Constrained editing, reference/CRS-aware shape hierarchies, geodetic bounds,
UTM/UPS/MGRS formatting, arbitrary polygon Boolean operations, and robust
multi-ring topology validation remain future work.
