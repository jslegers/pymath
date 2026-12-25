# Changelog — v44

## Added
- Introduced a dependency-free computational geometry module at `pymath/geometry`.
- Added 2D primitives, planar topology predicates, segment intersections, and ring classification.
- Added polygon area, centroid, containment, convexity, and convex clipping intersection.
- Added miter polygon offsets with miter-limit validation.
- Added spherical geodesic distance, bearing and interpolation, plus Vincenty ellipsoidal distance.
- Added 3D vectors, quaternions, 4×4 transforms, indexed triangle meshes, bounds, normals and surface area.
- Added composable 2D signed distance functions.
- Added v44 API guide, examples, and geometry tests.

## Compatibility and limitations
- Existing APIs remain unchanged; geometry is exposed through `pymath/geometry` and `geometry` on the main entry point.
- Polygon Boolean operations are intentionally limited in this release: general overlapping union, arbitrary difference, holes and self-intersection repair are not implemented.
- Legacy AMD modules and browser-specific glTF loading code from the reference archive were not copied into the runtime.
