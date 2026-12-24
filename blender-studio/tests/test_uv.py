"""Tests for studio/uv.py.  Run with the blender-run wrapper; exit 0 = pass.

Every check is numeric: UV range, zero UV area, rasterised face overlap,
UV island count, texel-density percentile ratio, coverage for rounded
boxes, determinism, runtime, error handling and trace-lessness (vertices,
selection, active object, mode, hidden state and other objects unchanged).
"""

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy
from studio import geo
from studio.uv import unwrap

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def close(a, b, tol, msg):
    if abs(a - b) > tol:
        FAILURES.append(f"{msg}: {a!r} != {b!r} (tol {tol})")
        print(f"FAIL: {msg}: {a!r} != {b!r} (tol {tol})")


# ---------------------------------------------------------------- metrics
def face_uv_area(obj, p):
    """Signed UV polygon area of a face (shoelace)."""
    uv = obj.data.uv_layers.active
    pts = [tuple(uv.data[li].uv) for li in p.loop_indices]
    a = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def uv_island_count(obj):
    """Faces joined across mesh edges whose UVs match on both ends."""
    me = obj.data
    uv = me.uv_layers.active
    n = len(me.polygons)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge_map = {}
    for p in me.polygons:
        li = list(p.loop_indices)
        k = len(li)
        for i in range(k):
            l0, l1 = li[i], li[(i + 1) % k]
            v0 = me.loops[l0].vertex_index
            v1 = me.loops[l1].vertex_index
            key = (v0, v1) if v0 < v1 else (v1, v0)
            if v0 < v1:
                uv0, uv1 = tuple(uv.data[l0].uv), tuple(uv.data[l1].uv)
            else:
                uv1, uv0 = tuple(uv.data[l0].uv), tuple(uv.data[l1].uv)
            edge_map.setdefault(key, []).append((p.index, uv0, uv1))
    for uses in edge_map.values():
        if len(uses) == 2:
            (f0, u00, u01), (f1, u10, u11) = uses
            if (abs(u00[0] - u10[0]) < 1e-6 and abs(u00[1] - u10[1]) < 1e-6
                    and abs(u01[0] - u11[0]) < 1e-6
                    and abs(u01[1] - u11[1]) < 1e-6):
                ra, rb = find(f0), find(f1)
                if ra != rb:
                    parent[ra] = rb
    return len({find(i) for i in range(n)})


def point_in_tri(pt, tri):
    (x, y) = pt
    s = []
    for k in range(3):
        x0, y0 = tri[k]
        x1, y1 = tri[(k + 1) % 3]
        s.append((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0))
    eps = -1e-12
    return all(v >= eps for v in s) or all(v <= eps for v in s)


def raster(obj, res=96):
    """(overlap cell count, covered cell count) on a res x res grid."""
    me = obj.data
    uv = me.uv_layers.active
    grid = {}
    covered = set()
    overlaps = 0
    for p in me.polygons:
        uvs = [tuple(uv.data[li].uv) for li in p.loop_indices]
        for k in range(1, len(uvs) - 1):
            tri = (uvs[0], uvs[k], uvs[k + 1])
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
                        covered.add(key)
                        if key in grid and grid[key] != p.index:
                            overlaps += 1
                        grid[key] = p.index
    return overlaps, len(covered)


def density_ratio(obj):
    """p95 / p5 of sqrt(UV area / real area) over all faces."""
    me = obj.data
    dens = []
    for p in me.polygons:
        if p.area > 1e-12:
            dens.append(math.sqrt(abs(face_uv_area(obj, p)) / p.area))
    if len(dens) < 2:
        return 1.0
    dens.sort()
    lo = dens[max(0, int(0.05 * (len(dens) - 1)))]
    hi = dens[min(len(dens) - 1, int(0.95 * (len(dens) - 1)))]
    return hi / max(lo, 1e-12)


def verts_snapshot(obj):
    return [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices]


def timed_unwrap(obj, label, margin=0.01):
    t0 = time.time()
    ret = unwrap(obj, margin=margin)
    dt = time.time() - t0
    check(ret is obj, f"{label}: unwrap did not return obj")
    check(dt < 0.5, f"{label}: unwrap took {dt:.3f}s, want < 0.5s")
    return dt


def check_uv(obj, label, simple=False, coverage=False, res=96):
    """All numeric UV requirements for one object."""
    me = obj.data
    nf = len(me.polygons)
    layers = [l.name for l in me.uv_layers]
    check(layers == ["UVMap"], f"{label}: UV layers {layers}, want ['UVMap']")
    uv = me.uv_layers.active
    if uv is None or uv.name != "UVMap":
        check(False, f"{label}: active layer is not UVMap")
        return
    check(len(uv.data) == len(me.loops), f"{label}: UV count != loop count")
    for d in uv.data:
        u, v = d.uv
        if not (-1e-6 <= u <= 1.0 + 1e-6 and -1e-6 <= v <= 1.0 + 1e-6):
            check(False, f"{label}: UV out of 0..1: ({u}, {v})")
            return
    zero = 0
    for p in me.polygons:
        if abs(face_uv_area(obj, p)) < 1e-11:
            zero += 1
    check(zero == 0, f"{label}: {zero} faces with zero UV area")
    overlaps, covered = raster(obj, res)
    check(overlaps == 0, f"{label}: {overlaps} overlapping UV cells")
    islands = uv_island_count(obj)
    check(islands < max(14, math.ceil(nf / 4.0)),
          f"{label}: {islands} islands for {nf} faces")
    if simple:
        check(islands <= 14,
              f"{label}: {islands} islands, want about <= 14 for a simple part")
    ratio = density_ratio(obj)
    check(ratio < 2.5, f"{label}: texel density ratio {ratio:.2f} >= 2.5")
    if coverage:
        cov = covered / float(res * res)
        check(cov >= 0.30, f"{label}: UV coverage {cov:.3f} < 0.30")
        print(f"  {label}: islands={islands} density={ratio:.2f} "
              f"coverage={cov:.3f}")
    return islands


def clean_up(obj):
    bpy.data.objects.remove(obj, do_unlink=True)


# ---------------------------------------------------------------- checks
check(geo.unwrap is unwrap, "geo.unwrap is not studio.uv.unwrap")

# --------------------------------------------------------------------------
print("== rounded_box ==")
for size, radius, label in (
        ((2.0, 1.4, 1.0), 0.3, "box 2x1.4x1 r0.3"),
        ((1.0, 1.0, 1.0), 0.1, "box 1x1x1 r0.1"),
        ((0.3, 0.3, 0.3), 0.08, "box small r0.08"),
        ((1.0, 1.0, 1.0), 0.0, "box sharp")):
    obj = geo.rounded_box("t_uv_box", size, radius)
    before = verts_snapshot(obj)
    timed_unwrap(obj, label)
    check(verts_snapshot(obj) == before, f"{label}: unwrap moved vertices")
    check_uv(obj, label, simple=True, coverage=True)
    # re-unwrap with a bigger margin stays valid
    timed_unwrap(obj, label + " remargin", margin=0.02)
    check_uv(obj, label + " remargin", simple=True, coverage=True, res=64)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== cylinder and cones ==")
for kwargs, label, simple in (
        (dict(radius=1.0, depth=2.0, segments=32), "cyl 32", True),
        (dict(radius=1.0, depth=2.0, segments=8), "cyl 8", True),
        (dict(radius=1.0, depth=2.0, segments=32, bevel=0.15),
         "cyl bevel", False),
        (dict(radius=1.0, depth=2.0, segments=32, radius_top=0.0),
         "cone", True),
        (dict(radius=1.0, depth=2.0, segments=32, radius_top=0.5),
         "frustum", True),
        (dict(radius=0.2, depth=0.1, segments=16), "cyl thin", True)):
    obj = geo.cylinder("t_uv_cyl", **kwargs)
    timed_unwrap(obj, label)
    check_uv(obj, label, simple=simple)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== capsule ==")
for kwargs, label in (
        (dict(radius=1.0, length=2.0, segments=24, rings=8), "capsule sphere"),
        (dict(radius=0.5, length=3.0), "capsule long"),
        (dict(radius=0.2, length=0.5, segments=12, rings=4), "capsule small")):
    obj = geo.capsule("t_uv_cap", **kwargs)
    timed_unwrap(obj, label)
    check_uv(obj, label)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== torus ==")
for kwargs, label in (
        (dict(major=2.0, minor=0.5), "torus 48x16"),
        (dict(major=0.5, minor=0.1, major_segments=24, minor_segments=8),
         "torus coarse"),
        (dict(major=1.0, minor=0.25, major_segments=64, minor_segments=24),
         "torus fine")):
    obj = geo.torus("t_uv_tor", **kwargs)
    timed_unwrap(obj, label)
    check_uv(obj, label)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== lathe ==")
n = 32
_prof = [(2.0 + 0.5 * math.cos(i * math.pi / 8.0),
          0.5 * math.sin(i * math.pi / 8.0)) for i in range(17)]
for profile, label, simple in (
        ([(1.0, 0.0), (1.0, 2.0)], "lathe open cyl", True),
        ([(0.0, 0.0), (1.0, 2.0)], "lathe cone", True),
        (_prof, "lathe closed", False),
        ([(1.0, 0.0), (0.0, 1.0), (1.0, 2.0)], "lathe pinch", False)):
    obj = geo.lathe("t_uv_lat", profile, segments=n)
    timed_unwrap(obj, label)
    check_uv(obj, label, simple=simple)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== tube ==")
_helix = [(math.cos(10.0 * 2.0 * math.pi * i / 59.0),
           math.sin(10.0 * 2.0 * math.pi * i / 59.0), i * 0.05)
          for i in range(60)]
_spiral = []
for i in range(240):
    th = 15.0 * 2.0 * math.pi * i / 239.0
    _spiral.append((0.5 * math.cos(th), 0.5 * math.sin(th), i * 0.02))
_knot = []
for i in range(160):
    t = i / 160.0 * 2.0 * math.pi
    _knot.append(((2 + math.cos(3 * t)) * math.cos(2 * t) * 0.3,
                  (2 + math.cos(3 * t)) * math.sin(2 * t) * 0.3,
                  math.sin(3 * t) * 0.3))
_loop = [(1.0, -1.0, 0), (1.0, 1.0, 0), (-1.0, 1.0, 0), (-1.0, -1.0, 0)]
for pts, rad, sides, closed, label in (
        ([(0, 0, 0), (0, 0, 3)], 0.2, 12, False, "tube straight"),
        ([(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)], 0.1, 12, False,
         "tube bends"),
        (_loop, 0.15, 12, True, "tube square loop"),
        (_helix, 0.05, 8, False, "tube helix 10 turns"),
        (_spiral, 0.03, 8, False, "tube long spiral"),
        ([(0, 0, 0), (0, 0, 1), (0, 0, 2)], [0.3, 0.2, 0.1], 12, False,
         "tube taper"),
        (_knot, 0.04, 8, True, "tube knot")):
    obj = geo.tube("t_uv_tube", pts, rad, sides=sides, closed=closed)
    timed_unwrap(obj, label)
    check_uv(obj, label)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== bent pipes, random ==")
# A pipe whose number of bends is odd makes the depth banding of
# unroll_chunks put two segments that meet at a miter joint into one band
# component: the whole 2 x sides grid is unrolled at once and folds at the
# joint vertices, whose cone angle exceeds 2 pi (up to +58 degrees for a
# 90 degree bend).  The "tube bends" case above has two bends, so its
# bands stay separate ring chains and the res-96 raster never saw the
# fold; these trials use 1 to 6 bends (odd bend counts fold) and rasterise
# at res 128, which catches the fold even for tiny radii.  sides >= 8: a
# 6-sided pipe has 60 degree dihedrals, above the 45 degree island rule,
# so every face would be its own island whatever the unwrap does.
_rng = random.Random(20261223)


def _turn(d, ang, axis):
    """Rotate the unit vector d by ang around the unit axis (Rodrigues)."""
    c, s = math.cos(ang), math.sin(ang)
    dot = d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]
    cx = axis[1] * d[2] - axis[2] * d[1]
    cy = axis[2] * d[0] - axis[0] * d[2]
    cz = axis[0] * d[1] - axis[1] * d[0]
    return (d[0] * c + cx * s + axis[0] * dot * (1.0 - c),
            d[1] * c + cy * s + axis[1] * dot * (1.0 - c),
            d[2] * c + cz * s + axis[2] * dot * (1.0 - c))


def _perp_axis(d, rng):
    """A random unit axis perpendicular to d."""
    for _ in range(20):
        r = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
        dot = r[0] * d[0] + r[1] * d[1] + r[2] * d[2]
        a = (r[0] - d[0] * dot, r[1] - d[1] * dot, r[2] - d[2] * dot)
        nl = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
        if nl > 1e-6:
            return (a[0] / nl, a[1] / nl, a[2] / nl)
    return (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)


def _random_pipe(rng, in_plane, closed):
    """Random walk of 1 to 6 bends with turn angles of 5 to 120 degrees.

    Returns (points, radius).  For a closed pipe the walk is retried until
    the closing segment is long enough for a sane miter ring."""
    n_bends = rng.randint(1, 6)
    for _ in range(60):
        pts = [(0.0, 0.0, 0.0)]
        d = (1.0, 0.0, 0.0)
        for i in range(n_bends + 1):
            seg = rng.uniform(0.6, 2.0)
            pts.append(tuple(pts[-1][k] + d[k] * seg for k in range(3)))
            if i < n_bends:
                ang = math.radians(rng.uniform(5.0, 120.0))
                if in_plane:
                    axis = (0.0, 0.0, 1.0)
                    if rng.random() < 0.5:
                        ang = -ang
                else:
                    axis = _perp_axis(d, rng)
                d = _turn(d, ang, axis)
        if not closed:
            break
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        dz = pts[-1][2] - pts[0][2]
        if 0.8 <= math.sqrt(dx * dx + dy * dy + dz * dz) <= 3.0:
            break
    if rng.random() < 0.5:
        rad = [rng.uniform(0.04, 0.18) for _ in pts]
    else:
        rad = rng.choice((0.03, 0.06, 0.1, 0.2))
    return pts, rad


for trial in range(16):
    in_plane = trial % 2 == 0
    closed = trial % 5 == 4
    pts, rad = _random_pipe(_rng, in_plane, closed)
    sides = _rng.choice((8, 12, 16))
    rdesc = "list" if isinstance(rad, list) else rad
    label = (f"pipe t{trial} {'plane' if in_plane else 'space'} "
             f"{'closed' if closed else 'open'} r{rdesc} s{sides}")
    obj = geo.tube("t_uv_pipe", pts, rad, sides=sides, closed=closed)
    before = verts_snapshot(obj)
    timed_unwrap(obj, label)
    check(verts_snapshot(obj) == before, f"{label}: unwrap moved vertices")
    check_uv(obj, label, res=128)
    clean_up(obj)

# a fixed odd-bend stair pipe: the case the old code got wrong
_stair = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0),
          (2.0, 0.0, 2.0)]
obj = geo.tube("t_uv_stair", _stair, 0.2, 12)
timed_unwrap(obj, "stair 3 bends r0.2")
check_uv(obj, "stair 3 bends r0.2", res=128)
clean_up(obj)

# --------------------------------------------------------------------------
print("== extrude_polygon ==")
_star = []
for i in range(10):
    r = 1.0 if i % 2 == 0 else 0.4
    a = i * math.pi / 5.0
    _star.append((r * math.cos(a), r * math.sin(a)))
for outline, depth, bevel, label in (
        ([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1.0, 0.0, "extrude square"),
        ([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], 0.5, 0.0,
         "extrude L"),
        (_star, 0.3, 0.0, "extrude star"),
        ([(0, 0), (0.001, 0), (0.001, 1.0), (0, 1.0)], 0.5, 0.0,
         "extrude sliver"),
        ([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1.0, 0.1, "extrude bevel")):
    obj = geo.extrude_polygon("t_uv_ex", outline, depth, bevel=bevel)
    timed_unwrap(obj, label)
    check_uv(obj, label, simple=True)
    clean_up(obj)

# --------------------------------------------------------------------------
print("== edited meshes (inset, mirror, join) ==")
box = geo.rounded_box("t_uv_inset", (1.0, 2.0, 0.5), 0.06)
geo.inset_panel(box, (0, 0, 1), 0.06, 0.03)
before = verts_snapshot(box)
timed_unwrap(box, "inset_panel")
check(verts_snapshot(box) == before, "inset_panel: unwrap moved vertices")
check_uv(box, "inset_panel")
clean_up(box)

src = geo.rounded_box("t_uv_mir_src", (1.0, 1.0, 1.0), 0.1)
mir = geo.mirror_x("t_uv_mir", src)
timed_unwrap(mir, "mirror_x")
check_uv(mir, "mirror_x", simple=True)
clean_up(src)
clean_up(mir)

ba = geo.rounded_box("t_uv_j_a", (1.0, 1.0, 1.0), 0.1)
bb = geo.rounded_box("t_uv_j_b", (1.0, 1.0, 1.0), 0.1)
bb.location = (3.0, 0.0, 0.0)
bpy.context.view_layer.update()
j = geo.join("t_uv_j", [ba, bb])
timed_unwrap(j, "join")
check_uv(j, "join")
clean_up(j)

# --------------------------------------------------------------------------
print("== determinism ==")
for fn, label in (
        (lambda: geo.rounded_box("t_uv_d", (2.0, 1.4, 1.0), 0.3), "box"),
        (lambda: geo.cylinder("t_uv_d", 1.0, 2.0, 32, bevel=0.1), "cyl bevel"),
        (lambda: geo.tube("t_uv_d", _helix, 0.05, sides=8), "helix"),
        (lambda: geo.tube("t_uv_d", _stair, 0.2, sides=12), "stair pipe")):
    o1 = fn()
    o2 = fn()
    unwrap(o1)
    unwrap(o2)
    uv1 = [tuple(d.uv) for d in o1.data.uv_layers.active.data]
    uv2 = [tuple(d.uv) for d in o2.data.uv_layers.active.data]
    check(uv1 == uv2, f"determinism: {label} UVs differ between runs")
    clean_up(o1)
    clean_up(o2)

# --------------------------------------------------------------------------
print("== transforms, hidden state, existing UVMap, trace ==")
obj = geo.rounded_box("t_uv_tr", (1.0, 1.0, 1.0), 0.1)
obj.location = (5.0, -2.0, 1.0)
obj.rotation_euler = (0.3, 0.0, 1.1)
obj.scale = (2.0, 1.0, 0.5)
bpy.context.view_layer.update()
before = verts_snapshot(obj)
timed_unwrap(obj, "transformed")
check(verts_snapshot(obj) == before, "transformed: unwrap moved vertices")
check_uv(obj, "transformed")
clean_up(obj)

obj = geo.rounded_box("t_uv_hid", (1.0, 1.0, 1.0), 0.1)
obj.hide_set(True)
timed_unwrap(obj, "hidden")
check(obj.hide_get(), "hidden: unwrap un-hid the object")
check_uv(obj, "hidden")
clean_up(obj)

obj = geo.cylinder("t_uv_exist", 1.0, 2.0, segments=16)
for d in obj.data.uv_layers.active.data:
    d.uv = (0.5, 0.5)
timed_unwrap(obj, "existing UVMap")
moved = sum(1 for d in obj.data.uv_layers.active.data
            if abs(d.uv[0] - 0.5) > 1e-9 or abs(d.uv[1] - 0.5) > 1e-9)
check(moved > 0, "existing UVMap: unwrap did not change the UVs")
check_uv(obj, "existing UVMap")
clean_up(obj)

# selection, active object and mode stay as they were
a = geo.rounded_box("t_uv_st_a", (1.0, 1.0, 1.0), 0.1)
b = geo.cylinder("t_uv_st_b", 0.5, 1.0, segments=8)
vl = bpy.context.view_layer
vl.objects.active = b
b.select_set(True)
a.select_set(False)
state0 = (sorted(o.name for o in vl.objects if o.select_get()),
          vl.objects.active.name if vl.objects.active else None,
          bpy.context.mode)
timed_unwrap(a, "state")
state1 = (sorted(o.name for o in vl.objects if o.select_get()),
          vl.objects.active.name if vl.objects.active else None,
          bpy.context.mode)
check(state0 == state1, f"unwrap changed scene state {state0} -> {state1}")
clean_up(a)
clean_up(b)

# --------------------------------------------------------------------------
print("== errors and edge cases ==")
before_objects = len(bpy.data.objects)
try:
    unwrap(None)
    check(False, "unwrap(None): no ValueError")
except ValueError:
    pass
except Exception as exc:  # noqa: BLE001
    check(False, f"unwrap(None): raised {type(exc).__name__}, want ValueError")
empty = bpy.data.objects.new("t_uv_empty", None)
try:
    unwrap(empty)
    check(False, "unwrap(empty object): no ValueError")
except ValueError:
    pass
except Exception as exc:  # noqa: BLE001
    check(False, f"unwrap(empty): raised {type(exc).__name__}, "
                 f"want ValueError")
bpy.data.objects.remove(empty)
obj = geo.rounded_box("t_uv_bad", (1.0, 1.0, 1.0), 0.1)
for bad in (-0.1, 0.5, float("nan")):
    try:
        unwrap(obj, margin=bad)
        check(False, f"unwrap margin={bad}: no ValueError")
    except ValueError:
        pass
    except Exception as exc:  # noqa: BLE001
        check(False, f"unwrap margin={bad}: raised {type(exc).__name__}, "
                     f"want ValueError")
clean_up(obj)
check(len(bpy.data.objects) == before_objects,
      "error cases left objects behind")

# empty mesh: no faces, must not crash and must still get a UVMap
me = bpy.data.meshes.new("t_uv_blank_mesh")
me.from_pydata([], [], [])
blank = bpy.data.objects.new("t_uv_blank", me)
bpy.context.scene.collection.objects.link(blank)
try:
    ret = unwrap(blank)
    check(ret is blank, "empty mesh: unwrap did not return obj")
    check([l.name for l in me.uv_layers] == ["UVMap"],
          f"empty mesh: UV layers {[l.name for l in me.uv_layers]}")
except Exception as exc:  # noqa: BLE001
    check(False, f"empty mesh: raised {type(exc).__name__}: {exc}")
bpy.data.objects.remove(blank)

# --------------------------------------------------------------------------
print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES")
    for m in FAILURES:
        print(" -", m)
    sys.exit(1)
print("all tests passed")
sys.exit(0)