"""Tests for studio/geo.py.  Run with the blender-run wrapper; exit 0 = pass.

Every check is numeric: volumes against exact (or polygon-exact) formulas,
edge/face counts, orientation, dimensions, UV range and overlap, error
handling, determinism and runtime.
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy
import bmesh
from studio import geo

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def close(a, b, tol, msg):
    if abs(a - b) > tol:
        FAILURES.append(f"{msg}: {a!r} != {b!r} (tol {tol})")
        print(f"FAIL: {msg}: {a!r} != {b!r} (tol {tol})")


def poly_area(n, r):
    """Area of a regular n-gon with circumradius r."""
    return 0.5 * n * r * r * math.sin(2.0 * math.pi / n)


def scene_count():
    return len(bpy.context.scene.collection.objects)


def stats(obj):
    """(V, E, F, bad_edges, signed_volume, dims, has_uvmap)"""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(obj.matrix_world)
    bad = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    vol = bm.calc_volume(signed=True)
    bm.free()
    xs = [(obj.matrix_world @ v.co).x for v in me.vertices]
    ys = [(obj.matrix_world @ v.co).y for v in me.vertices]
    zs = [(obj.matrix_world @ v.co).z for v in me.vertices]
    dims = (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    uv = me.uv_layers.active
    return (len(me.vertices), len(me.edges), len(me.polygons), bad, vol,
            dims, uv is not None and uv.name == "UVMap")


def no_doubles(obj):
    me = obj.data
    keys = set()
    for v in me.vertices:
        keys.add((geo._f32(v.co.x), geo._f32(v.co.y), geo._f32(v.co.z)))
    return len(keys) == len(me.vertices)


def no_zero_faces(obj):
    return all(p.area > 1e-12 for p in obj.data.polygons)


def clean(obj, label, expect_euler=None):
    v, e, f, bad, vol, dims, uv = stats(obj)
    check(bad == 0, f"{label}: {bad} non-manifold edges")
    check(uv, f"{label}: missing UVMap")
    check(no_doubles(obj), f"{label}: doubled vertices")
    check(no_zero_faces(obj), f"{label}: zero-area face")
    if expect_euler is not None:
        check(v - e + f == expect_euler,
              f"{label}: euler {v - e + f} != {expect_euler}")
    return vol, dims


def point_in_tri(pt, tri):
    (x, y) = pt
    s = []
    for k in range(3):
        x0, y0 = tri[k]
        x1, y1 = tri[(k + 1) % 3]
        s.append((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0))
    eps = -1e-12
    return all(v >= eps for v in s) or all(v <= eps for v in s)


def uv_check(obj, label, res=96):
    """UVs inside 0..1, no zero UV area, no face overlap (grid raster)."""
    me = obj.data
    uv = me.uv_layers.active
    if uv is None:
        check(False, f"{label}: no UV layer")
        return
    for d in uv.data:
        u, v = d.uv
        if not (-1e-6 <= u <= 1.0 + 1e-6 and -1e-6 <= v <= 1.0 + 1e-6):
            check(False, f"{label}: UV out of 0..1: ({u}, {v})")
            return
    grid = {}
    for p in me.polygons:
        uvs = [tuple(uv.data[li].uv) for li in p.loop_indices]
        for k in range(1, len(uvs) - 1):
            tri = (uvs[0], uvs[k], uvs[k + 1])
            a2 = ((tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
                  - (tri[1][1] - tri[0][1]) * (tri[2][0] - tri[0][0]))
            if abs(a2) < 1e-11:
                check(False, f"{label}: zero UV area in face {p.index}")
                return
            xs = [t[0] for t in tri]
            ys = [t[1] for t in tri]
            i0 = max(0, int(min(xs) * res))
            i1 = min(res - 1, int(max(xs) * res))
            j0 = max(0, int(min(ys) * res))
            j1 = min(res - 1, int(max(ys) * res))
            for i in range(i0, i1 + 1):
                cx = (i + 0.5) / res
                for j in range(j0, j1 + 1):
                    cy = (j + 0.5) / res
                    if point_in_tri((cx, cy), tri):
                        key = (i, j)
                        if key in grid and grid[key] != p.index:
                            check(False,
                                  f"{label}: UV overlap at cell {key} "
                                  f"(faces {grid[key]} and {p.index})")
                            return
                        grid[key] = p.index


def expect_value_error(fn, label, before):
    try:
        fn()
    except ValueError:
        pass
    except Exception as exc:  # noqa: BLE001
        check(False, f"{label}: raised {type(exc).__name__}, want ValueError")
        return
    else:
        check(False, f"{label}: no ValueError raised")
        return
    check(scene_count() == before, f"{label}: stray objects left behind")


# --------------------------------------------------------------------------
print("== rounded_box ==")
t0 = time.time()
obj = geo.rounded_box("t_box0", (2.0, 1.4, 1.0), 0.0)
vol, dims = clean(obj, "box r=0", expect_euler=2)
close(vol, 2.8, 1e-5, "box r=0 volume")
for a, b in zip(dims, (2.0, 1.4, 1.0)):
    close(a, b, 1e-6, "box r=0 dimension")
uv_check(obj, "box r=0")

obj = geo.rounded_box("t_box1", (2.0, 1.4, 1.0), 0.3)
vol, dims = clean(obj, "box r=0.3", expect_euler=2)
# exact Steiner volume: core + slabs + edge quarter-cylinders + corner sphere
r = 0.3
sx, sy, sz = 2.0, 1.4, 1.0
v_exact = ((sx - 2 * r) * (sy - 2 * r) * (sz - 2 * r)
           + 2 * r * ((sx - 2 * r) * (sy - 2 * r) + (sy - 2 * r) * (sz - 2 * r)
                      + (sx - 2 * r) * (sz - 2 * r))
           + math.pi * r * r / 4.0 * 4.0 * ((sx - 2 * r) + (sy - 2 * r)
                                            + (sz - 2 * r))
           + 4.0 / 3.0 * math.pi * r ** 3)
check(0.96 * v_exact < vol < v_exact,
      f"box r=0.3 volume {vol} not in (0.96, 1.0] x {v_exact:.5f}")
for a, b in zip(dims, (sx, sy, sz)):
    close(a, b, 1e-6, "box r=0.3 dimension")
uv_check(obj, "box r=0.3")

obj = geo.rounded_box("t_box2", (1.0, 1.0, 1.0), 0.9)
vol, dims = clean(obj, "box clamped", expect_euler=2)
for a, b in zip(dims, (1.0, 1.0, 1.0)):
    close(a, b, 1e-6, "box clamped dimension")
check(vol < 1.0, "box clamped volume must be below the cube")

before = scene_count()
expect_value_error(lambda: geo.rounded_box("t_bad1", (-1, 1, 1), 0.1),
                   "box negative size", before)
expect_value_error(lambda: geo.rounded_box("t_bad2", (1, 1, 1), -0.1),
                   "box negative radius", before)
check(time.time() - t0 < 0.5, "rounded_box too slow")

# --------------------------------------------------------------------------
print("== cylinder ==")
t0 = time.time()
n = 32
a_poly = poly_area(n, 1.0)
obj = geo.cylinder("t_cyl", 1.0, 2.0, segments=n)
vol, dims = clean(obj, "cyl", expect_euler=2)
close(vol, a_poly * 2.0, 1e-5, "cyl volume (n-gon prism)")
for a, b in zip(dims, (2.0, 2.0, 2.0)):
    close(a, b, 1e-6, "cyl dimension")
uv_check(obj, "cyl")

obj = geo.cylinder("t_cylb", 1.0, 2.0, segments=n, bevel=0.15)
vol, dims = clean(obj, "cyl bevel", expect_euler=2)
check(0.95 * a_poly * 2.0 < vol < a_poly * 2.0,
      f"cyl bevel volume {vol} not in (0.95, 1.0) x prism")
for a, b in zip(dims, (2.0, 2.0, 2.0)):
    close(a, b, 1e-6, "cyl bevel dimension (straight side keeps full radius)")

obj = geo.cylinder("t_cone", 1.0, 2.0, segments=n, radius_top=0.0)
vol, dims = clean(obj, "cone", expect_euler=2)
close(vol, a_poly * 2.0 / 3.0, 1e-5, "cone volume (pyramid)")
check(stats(obj)[0] == n + 2, "cone vertex count (two poles + one ring)")

obj = geo.cylinder("t_frust", 1.0, 2.0, segments=n, radius_top=0.5)
vol, dims = clean(obj, "frustum", expect_euler=2)
close(vol, 2.0 / 3.0 * a_poly * (1.0 + 0.5 + 0.25), 1e-5,
      "frustum volume (prismatoid)")

# bug 3: radius_top > radius with a bevel must not be fatter than the cone
v_nob = 2.0 / 3.0 * a_poly * (1.0 + 2.0 + 4.0)
obj = geo.cylinder("t_frustb", 1.0, 2.0, segments=n, radius_top=2.0,
                   bevel=0.15)
vol, dims = clean(obj, "fat frustum bevel", expect_euler=2)
check(vol < v_nob, f"bevelled fat frustum {vol} must be below plain {v_nob}")
check(vol > 0.9 * v_nob, f"bevelled fat frustum {vol} suspiciously small")
check(time.time() - t0 < 0.5, "cylinder too slow")

before = scene_count()
expect_value_error(lambda: geo.cylinder("t_bad3", -1.0, 2.0),
                   "cyl negative radius", before)
expect_value_error(lambda: geo.cylinder("t_bad4", 1.0, 0.0),
                   "cyl zero depth", before)

# --------------------------------------------------------------------------
print("== capsule ==")
t0 = time.time()
obj = geo.capsule("t_cap1", 1.0, 2.0, segments=24, rings=8)
vol, dims = clean(obj, "capsule=sphere", expect_euler=2)
check(0.96 * 4.0 / 3.0 * math.pi < vol < 4.0 / 3.0 * math.pi,
      f"sphere capsule volume {vol} not in (0.96, 1.0) x 4/3 pi")
for a, b in zip(dims, (2.0, 2.0, 2.0)):
    close(a, b, 1e-6, "sphere capsule dimension")
uv_check(obj, "sphere capsule")

obj = geo.capsule("t_cap2", 0.5, 3.0)
vol, dims = clean(obj, "capsule", expect_euler=2)
v_exact = math.pi * 0.25 * 2.0 + 4.0 / 3.0 * math.pi * 0.125
check(0.96 * v_exact < vol < v_exact,
      f"capsule volume {vol} not in (0.96, 1.0] x {v_exact:.5f}")
for a, b in zip(dims, (1.0, 1.0, 3.0)):
    close(a, b, 1e-6, "capsule dimension")
check(time.time() - t0 < 0.5, "capsule too slow")

before = scene_count()
expect_value_error(lambda: geo.capsule("t_bad5", 1.0, 1.5),
                   "capsule too short", before)

# --------------------------------------------------------------------------
print("== torus ==")
t0 = time.time()
obj = geo.torus("t_tor", 2.0, 0.5)
vol, dims = clean(obj, "torus", expect_euler=0)
v_exact = 2.0 * math.pi ** 2 * 2.0 * 0.25
check(0.95 * v_exact < vol < v_exact,
      f"torus volume {vol} not in (0.95, 1.0] x {v_exact:.5f}")
for a, b in zip(dims, (5.0, 5.0, 1.0)):
    close(a, b, 1e-6, "torus dimension")
uv_check(obj, "torus")
check(time.time() - t0 < 0.5, "torus too slow")

before = scene_count()
expect_value_error(lambda: geo.torus("t_bad6", 1.0, 1.0),
                   "torus minor >= major", before)

# --------------------------------------------------------------------------
print("== lathe ==")
t0 = time.time()
n = 32
a_poly = poly_area(n, 1.0)
obj = geo.lathe("t_lat1", [(1.0, 0.0), (1.0, 2.0)], segments=n)
vol, dims = clean(obj, "lathe open cylinder", expect_euler=2)
close(vol, a_poly * 2.0, 1e-5, "lathe open cylinder volume")
zs = [v.co.z for v in obj.data.vertices]
close(min(zs), 0.0, 1e-6, "lathe not re-centred in z")
close(max(zs), 2.0, 1e-6, "lathe not re-centred in z (top)")
uv_check(obj, "lathe open cylinder")

obj = geo.lathe("t_lat2", [(1.0, 2.0), (1.0, 0.0)], segments=n)
vol2 = clean(obj, "lathe downward", expect_euler=2)[0]
close(vol2, a_poly * 2.0, 1e-5, "lathe downward volume")

obj = geo.lathe("t_lat3", [(0.0, 0.0), (1.0, 2.0)], segments=n)
vol, dims = clean(obj, "lathe cone", expect_euler=2)
close(vol, a_poly * 2.0 / 3.0, 1e-5, "lathe cone volume")

# closed profile: circle -> torus-like, genus 1
prof = [(2.0 + 0.5 * math.cos(i * math.pi / 8.0), 0.5 * math.sin(i * math.pi / 8.0))
        for i in range(17)]
obj = geo.lathe("t_lat4", prof, segments=n)
vol, dims = clean(obj, "lathe closed", expect_euler=0)
check(0.93 * v_exact < vol < v_exact,
      f"lathe closed volume {vol} not in (0.93, 1.0] x {v_exact:.5f}")

# profile touching the axis in the middle (two cones at one apex):
# volume must still be the sum of the two cones, not zero
obj = geo.lathe("t_lat5", [(1.0, 0.0), (0.0, 1.0), (1.0, 2.0)], segments=n)
vol, dims = clean(obj, "lathe pinch", expect_euler=None)
close(vol, 2.0 * a_poly * 1.0 / 3.0, 1e-4, "lathe pinch volume")
check(time.time() - t0 < 0.5, "lathe too slow")

before = scene_count()
expect_value_error(lambda: geo.lathe("t_bad7", [(1.0, 0.0)]),
                   "lathe 1 point", before)
expect_value_error(lambda: geo.lathe("t_bad8", [(-1.0, 0.0), (1.0, 1.0)]),
                   "lathe negative r", before)

# --------------------------------------------------------------------------
print("== extrude_polygon ==")
t0 = time.time()
obj = geo.extrude_polygon("t_ex1", [(-1, -1), (1, -1), (1, 1), (-1, 1)], 1.0)
vol, dims = clean(obj, "extrude square", expect_euler=2)
close(vol, 4.0, 1e-9, "extrude square volume")
for a, b in zip(dims, (2.0, 2.0, 1.0)):
    close(a, b, 1e-6, "extrude square dimension")
zs = [v.co.z for v in obj.data.vertices]
close(min(zs), -0.5, 1e-6, "extrude centred in z")
uv_check(obj, "extrude square")

obj = geo.extrude_polygon("t_ex2", [(-1, -1), (-1, 1), (1, 1), (1, -1)], 1.0)
vol = clean(obj, "extrude cw", expect_euler=2)[0]
close(vol, 4.0, 1e-9, "extrude cw volume")

obj = geo.extrude_polygon("t_ex3", [(-1, -1), (0, -1), (1, -1), (1, 1), (-1, 1)],
                          1.0)
vol = clean(obj, "extrude collinear", expect_euler=2)[0]
close(vol, 4.0, 1e-9, "extrude with collinear point volume")

obj = geo.extrude_polygon(
    "t_ex4", [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], 0.5)
vol, dims = clean(obj, "extrude L concave", expect_euler=2)
close(vol, 1.5, 1e-9, "extrude L volume")

obj = geo.extrude_polygon("t_ex5", [(2, 3), (4, 3), (4, 5), (2, 5)], 1.0)
vol, dims = clean(obj, "extrude offset", expect_euler=2)
close(vol, 4.0, 1e-9, "extrude offset volume")
xs = [v.co.x for v in obj.data.vertices]
ys = [v.co.y for v in obj.data.vertices]
close(min(xs), 2.0, 1e-6, "extrude not re-centred in x")
close(min(ys), 3.0, 1e-6, "extrude not re-centred in y")

obj = geo.extrude_polygon("t_ex6", [(-1, -1), (1, -1), (1, 1), (-1, 1)],
                          1.0, bevel=0.1)
vol, dims = clean(obj, "extrude bevel", expect_euler=2)
check(vol < 4.0, f"bevelled extrude {vol} must be below plain 4.0")
check(vol > 3.8, f"bevelled extrude {vol} suspiciously small")
for a, b in zip(dims, (2.0, 2.0, 1.0)):
    close(a, b, 1e-6, "extrude bevel keeps overall size")
check(time.time() - t0 < 0.5, "extrude_polygon too slow")

before = scene_count()
expect_value_error(lambda: geo.extrude_polygon("t_bad9", [(0, 0), (1, 1)], 1.0),
                   "extrude 2 points", before)
expect_value_error(lambda: geo.extrude_polygon("t_bad10",
                                               [(0, 0), (1, 0), (0, 1)], 0.0),
                   "extrude zero depth", before)

# --------------------------------------------------------------------------
print("== tube ==")
t0 = time.time()
obj = geo.tube("t_tu1", [(0, 0, 0), (0, 0, 3)], 0.2, sides=12)
vol, dims = clean(obj, "tube straight", expect_euler=2)
close(vol, 3.0 * 0.04 * 3.0, 1e-6, "tube straight volume (12-gon prism)")
for a, b in zip(dims, (0.4, 0.4, 3.0)):
    close(a, b, 1e-6, "tube straight dimension")
uv_check(obj, "tube straight")

# open 90-degree bends in space
obj = geo.tube("t_tu2", [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)],
               0.1, sides=12)
vol, dims = clean(obj, "tube bends", expect_euler=2)
close(vol, 3.0 * 0.01 * 3.0, 1e-5, "tube bends volume")
uv_check(obj, "tube bends")

# closed square loop: bug 4 - volume must equal polygon-prism x perimeter
a_side = 2.0
r_t = 0.15
loop = [(a_side / 2, -a_side / 2, 0), (a_side / 2, a_side / 2, 0),
        (-a_side / 2, a_side / 2, 0), (-a_side / 2, -a_side / 2, 0)]
obj = geo.tube("t_tu3", loop, r_t, sides=12, closed=True)
vol, dims = clean(obj, "tube square loop", expect_euler=0)
close(vol, 3.0 * r_t * r_t * 4.0 * a_side, 1e-5,
      "tube square loop volume (no pinch at corners)")
# thickness kept through the corners: every vertex lies at distance r from
# the axis line of both segments meeting at its joint
segs = [(loop[i], loop[(i + 1) % 4]) for i in range(4)]
segs = [(p, geo._norm(geo._sub(q, p))) for (p, q) in segs]
worst = 0.0
for v in obj.data.vertices:
    co = tuple(v.co)
    dmin = min(geo._length(geo._sub(co, geo._add(p, geo._scale(t,
               geo._dot(geo._sub(co, p), t))))) for (p, t) in segs)
    worst = max(worst, abs(dmin - r_t))
check(worst < 1e-6, f"tube corner thickness off by {worst}")
uv_check(obj, "tube square loop")

# long helix: UVs must not overlap (bug 5)
helix = []
for i in range(60):
    th = 10.0 * 2.0 * math.pi * i / 59.0
    helix.append((math.cos(th), math.sin(th), i * 0.05))
obj = geo.tube("t_tu4", helix, 0.05, sides=8)
vol, dims = clean(obj, "tube helix", expect_euler=2)
uv_check(obj, "tube helix")

# per-point radii
obj = geo.tube("t_tu5", [(0, 0, 0), (0, 0, 1), (0, 0, 2)], [0.3, 0.2, 0.1],
               sides=12)
vol, dims = clean(obj, "tube taper", expect_euler=2)
check(vol > 0.0, "tube taper volume positive")
check(time.time() - t0 < 0.5, "tube too slow")

before = scene_count()
expect_value_error(lambda: geo.tube("t_bad11", [(0, 0, 0)], 0.1),
                   "tube 1 point", before)
expect_value_error(lambda: geo.tube("t_bad12", [(0, 0, 0), (0, 0, 1)],
                                    [0.1, 0.1, 0.1]),
                   "tube radius list mismatch", before)
expect_value_error(lambda: geo.tube("t_bad13", [(0, 0, 0), (0, 0, 0), (1, 0, 0)],
                                    0.1),
                   "tube duplicate points", before)

# --------------------------------------------------------------------------
print("== inset_panel ==")
t0 = time.time()
box = geo.rounded_box("t_in_box", (1.0, 2.0, 0.5), 0.06)
v0 = stats(box)[4]
# top face: flat region (1-0.12) x (2-0.12); inner after inset 0.06:
# 0.76 x 1.76.  Pushing the inner part in by depth removes the inner prism
# plus half the border prism (the border tilts from full height to zero):
# removed = depth * (outer + inner) / 2
outer_top = 0.88 * 1.88
inner_top = (0.88 - 0.12) * (1.88 - 0.12)
removed_top = 0.03 * (outer_top + inner_top) / 2.0
ti = time.time()
geo.inset_panel(box, (0, 0, 1), 0.06, 0.03)
check(time.time() - ti < 0.5, "inset_panel too slow")
v1 = stats(box)[4]
clean(box, "inset top")
close(v0 - v1, removed_top, 2e-3, "inset top removed volume")

for normal, outer, inner, label in (
        ((0, 0, -1), 0.88 * 1.88, (0.88 - 0.12) * (1.88 - 0.12),
         "inset bottom"),
        ((1, 0, 0), 1.88 * 0.38, (1.88 - 0.12) * (0.38 - 0.12), "inset +x"),
        ((-1, 0, 0), 1.88 * 0.38, (1.88 - 0.12) * (0.38 - 0.12), "inset -x"),
        ((0, 1, 0), 0.88 * 0.38, (0.88 - 0.12) * (0.38 - 0.12), "inset +y"),
        ((0, -1, 0), 0.88 * 0.38, (0.88 - 0.12) * (0.38 - 0.12), "inset -y")):
    b2 = geo.rounded_box("t_in_" + label.replace(" ", "_"), (1.0, 2.0, 0.5),
                         0.06)
    va = stats(b2)[4]
    geo.inset_panel(b2, normal, 0.06, 0.03)
    vb = stats(b2)[4]
    clean(b2, label)
    close(va - vb, 0.03 * (outer + inner) / 2.0, 2e-3,
          f"{label} removed volume")
    check(time.time() - t0 < 3.0, "inset_panel section too slow")

# negative depth raises the panel
b3 = geo.rounded_box("t_in_raise", (1.0, 2.0, 0.5), 0.06)
va = stats(b3)[4]
geo.inset_panel(b3, (0, 0, 1), 0.06, -0.03)
vb = stats(b3)[4]
clean(b3, "inset raise")
close(vb - va, removed_top, 2e-3, "inset raise added volume")

before = scene_count()
expect_value_error(lambda: geo.inset_panel(b3, (0, 0, 1), 0.06, 0.0),
                   "inset zero depth", before)

# --------------------------------------------------------------------------
print("== mirror_x ==")
t0 = time.time()
src = geo.rounded_box("t_mir_src", (1.0, 1.0, 1.0), 0.1)
src.location = (3.0, 1.0, 2.0)
src.rotation_euler = (0.0, 0.0, math.radians(30.0))
bpy.context.view_layer.update()
vs, es, fs, bad, vsrc, dimss, _ = stats(src)
mir = geo.mirror_x("t_mir", src)
vm, em, fm, badm, vmir, dimsm, uvm = stats(mir)
check(badm == 0, "mirror: non-manifold edges")
check(uvm, "mirror: missing UVMap")
check(no_doubles(mir), "mirror: doubled vertices")
close(vmir, vsrc, 1e-6, "mirror volume equal")
check(vmir > 0.0, "mirror normals not outward")
for a, b in zip(dimsm, dimss):
    close(a, b, 1e-6, "mirror dimensions equal")
# world positions mirrored across x = 0
worst = 0.0
for v_src, v_mir in zip(src.data.vertices, mir.data.vertices):
    p = src.matrix_world @ v_src.co
    q = mir.data.vertices[v_mir.index].co
    worst = max(worst, abs(q.x + p.x), abs(q.y - p.y), abs(q.z - p.z))
check(worst < 1e-6, f"mirror world positions off by {worst}")
check(len(src.data.vertices) == vs and tuple(src.location) == (3.0, 1.0, 2.0),
      "mirror changed the source")
check(time.time() - t0 < 0.5, "mirror_x too slow")

# --------------------------------------------------------------------------
print("== join ==")
t0 = time.time()
ba = geo.rounded_box("t_j_a", (1.0, 1.0, 1.0), 0.0)
bb = geo.rounded_box("t_j_b", (1.0, 1.0, 1.0), 0.0)
bc = geo.rounded_box("t_j_c", (1.0, 1.0, 1.0), 0.0)
bb.location = (3.0, 0.0, 0.0)
bb.rotation_euler = (0.0, 0.0, math.radians(30.0))
bb.scale = (1.0, 2.0, 0.5)          # non-uniform
bc.scale = (-1.0, 1.0, 1.0)         # negative scale
bc.location = (0.0, 3.0, 0.0)
mat_a = bpy.data.materials.new("t_mat_a")
mat_b = bpy.data.materials.new("t_mat_b")
ba.data.materials.append(mat_a)
bb.data.materials.append(mat_b)
for p in ba.data.polygons:
    p.material_index = 0
for p in bb.data.polygons:
    p.material_index = 0
bpy.context.view_layer.update()
j = geo.join("t_joined", [ba, bb, bc])
vj, ej, fj, badj, volj, dimsj, uvj = stats(j)
check(badj == 0, "join: non-manifold edges")
check(uvj, "join: missing UVMap")
check(no_doubles(j), "join: doubled vertices")
close(volj, 1.0 + 1.0 * abs(1.0 * 2.0 * 0.5) + 1.0, 1e-5,
      "join volume (sum of parts, |det| scaling)")
check(volj > 0.0, "join normals not outward")
check(bpy.data.objects.get("t_j_a") is None
      and bpy.data.objects.get("t_j_b") is None
      and bpy.data.objects.get("t_j_c") is None, "join left sources behind")
check(len(j.data.materials) == 2, "join lost materials")
mats = [m.name if m else None for m in j.data.materials]
check(set(mats) >= {"t_mat_a", "t_mat_b"}, f"join material list {mats}")
# per-face materials: every face of the joined mesh has a valid index
for p in j.data.polygons:
    if p.material_index >= len(j.data.materials):
        check(False, "join face material index out of range")
        break
check(time.time() - t0 < 0.5, "join too slow")

# --------------------------------------------------------------------------
print("== unwrap / shade_smooth ==")
t0 = time.time()
obj = geo.cylinder("t_uv", 1.0, 2.0, segments=8)
uv_check(obj, "unwrap cylinder n=8", res=64)
obj2 = geo.rounded_box("t_uv2", (2.0, 1.0, 0.5), 0.15)
uv_check(obj2, "unwrap rounded box", res=64)
# re-unwrap in place keeps a valid UVMap
geo.unwrap(obj, margin=0.02)
uv_check(obj, "re-unwrap cylinder", res=64)

cyl = geo.cylinder("t_sh", 1.0, 2.0, segments=8)
geo.shade_smooth(cyl, angle_deg=35.0)
check(all(p.use_smooth for p in cyl.data.polygons),
      "shade_smooth: not all faces smooth")
sharp = sum(1 for e in cyl.data.edges if e.use_edge_sharp)
# 8 vertical side edges at 45 deg + 8 + 8 rim edges at 90 deg = 24
check(sharp == 24, f"shade_smooth: {sharp} sharp edges, want 24")
check(len(cyl.modifiers) == 0, "shade_smooth left a modifier")
check(no_doubles(cyl), "shade_smooth: doubled vertices")
before = scene_count()
expect_value_error(lambda: geo.shade_smooth(cyl, angle_deg=-1.0),
                   "shade_smooth bad angle", before)
check(time.time() - t0 < 0.5, "unwrap/shade_smooth too slow")

# --------------------------------------------------------------------------
print("== determinism ==")
def snapshot():
    out = []
    for name, fn in (
            ("d_box", lambda: geo.rounded_box("d_box", (2, 1, 0.5), 0.2)),
            ("d_cyl", lambda: geo.cylinder("d_cyl", 1, 2, bevel=0.1)),
            ("d_tube", lambda: geo.tube("d_tube",
                                        [(0, 0, 0), (0, 0, 1), (1, 0, 1)],
                                        0.1)),
            ("d_lat", lambda: geo.lathe("d_lat", [(0, 0), (1, 1), (1, 2)]))):
        o = fn()
        out.append(tuple((v.co.x, v.co.y, v.co.z) for v in o.data.vertices))
        bpy.data.objects.remove(o)
    return out

s1 = snapshot()
s2 = snapshot()
check(s1 == s2, "repeat builds are not bit-identical")

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES")
    for m in FAILURES:
        print(" -", m)
    sys.exit(1)
print("all tests passed")
sys.exit(0)