"""Tests for studio/qa.py and qa_file.py.  Run with the blender-run
wrapper; exit 0 = pass.

Good meshes are built from studio.geo, from bmesh and from raw vertex and
face lists; broken ones plant one fault per code (and a few combinations)
and check the exact set of codes and the counts.  Also checked: the stats,
the issue structure, read-only behaviour (no trace on the object, scene,
selection, mode or data blocks), error handling, the speed limit for a
60,000-triangle mesh in 80 parts, and qa_file.py end to end.
"""

import math
import os
import sys
import time
from collections import defaultdict, deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
import bmesh
from studio import geo
from studio.qa import check_mesh

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def clean_up(obj):
    bpy.data.objects.remove(obj, do_unlink=True)


def codes_of(res):
    return {i['code']: i['count'] for i in res['issues']}


def expect(res, expected, label, obj=None):
    """Exact set of codes and counts, plus the issue and stats structure."""
    got = codes_of(res)
    if got != expected:
        FAILURES.append(f"{label}: codes {got} != expected {expected}")
        print(f"FAIL: {label}: codes {got} != expected {expected}")
    check(res['ok'] == (not res['issues']), f"{label}: ok flag inconsistent")
    seen = set()
    for iss in res['issues']:
        check(set(iss) == {'code', 'object', 'count', 'detail'},
              f"{label}: issue keys {sorted(iss)}")
        if obj is not None:
            check(iss['object'] == obj.name,
                  f"{label}: issue object {iss['object']!r} != {obj.name!r}")
        check(iss['code'] not in seen,
              f"{label}: code repeated: {iss['code']}")
        seen.add(iss['code'])
        check(isinstance(iss['count'], int) and iss['count'] > 0,
              f"{label}: bad count {iss['count']!r} for {iss['code']}")
    st = res['stats']
    check(set(st) == {'verts', 'faces', 'tris', 'parts'},
          f"{label}: stats keys {sorted(st)}")
    check(st['tris'] >= st['faces'], f"{label}: tris < faces")


# ---------------------------------------------------------------- builders
BOX8 = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
BOXF = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def _vol(verts, faces):
    """Signed volume of a closed face list (faces are vertex tuples)."""
    n = len(verts)
    cx = sum(v[0] for v in verts) / n
    cy = sum(v[1] for v in verts) / n
    cz = sum(v[2] for v in verts) / n
    vol = 0.0
    for f in faces:
        a = verts[f[0]]
        for k in range(1, len(f) - 1):
            b, c = verts[f[k]], verts[f[k + 1]]
            ax, ay, az = a[0] - cx, a[1] - cy, a[2] - cz
            bx, by, bz = b[0] - cx, b[1] - cy, b[2] - cz
            ex, ey, ez = c[0] - cx, c[1] - cy, c[2] - cz
            vol += (ax * (by * ez - bz * ey)
                    - ay * (bx * ez - bz * ex)
                    + az * (bx * ey - by * ex)) / 6.0
    return vol


def _fix_winding(verts, faces):
    """Flip faces so every two-face edge is traversed in opposite
    directions by its two faces (BFS over the edge adjacency)."""
    edge_uses = defaultdict(list)
    for fi, f in enumerate(faces):
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            edge_uses[(a, b) if a < b else (b, a)].append((fi, a, b))
    adj = defaultdict(list)
    for uses in edge_uses.values():
        if len(uses) == 2:
            (f0, a0, b0), (f1, a1, b1) = uses
            opposite = (a0 == b1 and b0 == a1)
            adj[f0].append((f1, opposite))
            adj[f1].append((f0, opposite))
    state = {}
    for start in range(len(faces)):
        if start in state:
            continue
        state[start] = False
        q = deque([start])
        while q:
            f0 = q.popleft()
            for (f1, opposite) in adj[f0]:
                if f1 not in state:
                    state[f1] = state[f0] if opposite else not state[f0]
                    q.append(f1)
    return [tuple(reversed(f)) if state.get(fi, False) else tuple(f)
            for fi, f in enumerate(faces)]


def orient_outward(verts, faces):
    """Consistent winding, every closed component wound outward."""
    faces = _fix_winding(verts, faces)
    n = len(verts)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for f in faces:
        for v in f[1:]:
            union(f[0], v)
    groups = defaultdict(list)
    for fi, f in enumerate(faces):
        groups[find(f[0])].append(fi)
    out = list(faces)
    for fl in groups.values():
        vs = set()
        for fi in fl:
            vs.update(faces[fi])
        order = sorted(vs)
        remap = {v: i for i, v in enumerate(order)}
        vlist = [verts[v] for v in order]
        cfaces = [tuple(remap[v] for v in faces[fi]) for fi in fl]
        if _vol(vlist, cfaces) < 0.0:
            for fi in fl:
                out[fi] = tuple(reversed(out[fi]))
    return out


def add_box(verts, faces, center, half):
    """Append one axis-aligned box (half sizes) to the lists."""
    base_v = len(verts)
    base_f = len(faces)
    cx, cy, cz = center
    for (x, y, z) in BOX8:
        verts.append((cx + x * half, cy + y * half, cz + z * half))
    for f in BOXF:
        faces.append(tuple(base_v + i for i in f))
    return base_f


def mesh_from(verts, faces, name, edges=()):
    me = bpy.data.meshes.new(name + "_m")
    me.from_pydata(verts, list(edges), faces)
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def grid_uvs(obj):
    """Deterministic non-overlapping UVs: one small inscribed polygon per
    face in its own grid cell, all inside 0..1."""
    me = obj.data
    layer = me.uv_layers.new(name="UVMap")
    nf = len(me.polygons)
    if nf == 0:
        return
    ncol = max(1, int(math.sqrt(nf)))
    nrow = max(1, (nf + ncol - 1) // ncol)
    for fi, p in enumerate(me.polygons):
        col, row = fi % ncol, fi // ncol
        sx = 0.9 / ncol
        sy = 0.9 / nrow
        cu = 0.05 + (col + 0.5) * sx
        cv = 0.05 + (row + 0.5) * sy
        ru = 0.4 * sx
        rv = 0.4 * sy
        k = len(p.vertices)
        for j, li in enumerate(p.loop_indices):
            a = 2.0 * math.pi * j / k
            layer.data[li].uv = (cu + ru * math.cos(a),
                                 cv + rv * math.sin(a))


def build_box_mesh(name, center=(0.0, 0.0, 0.0), half=0.5, grid=True,
                   inward=False):
    verts, faces = [], []
    add_box(verts, faces, center, half)
    faces = orient_outward(verts, faces)
    if inward:
        faces = [tuple(reversed(f)) for f in faces]
    obj = mesh_from(verts, faces, name)
    if grid:
        grid_uvs(obj)
    return obj


def build_multi_box(name, boxes, grid=True):
    """boxes: list of (center, half, inward)."""
    verts, faces = [], []
    ranges = []
    for (center, half, _inward) in boxes:
        base_f = add_box(verts, faces, center, half)
        ranges.append((base_f, base_f + 6))
    faces = orient_outward(verts, faces)
    for (lo, hi), (_c, _h, inward) in zip(ranges, boxes):
        if inward:
            for fi in range(lo, hi):
                faces[fi] = tuple(reversed(faces[fi]))
    obj = mesh_from(verts, faces, name)
    if grid:
        grid_uvs(obj)
    return obj


# ---------------------------------------------------------------- good meshes
print("== good meshes from studio.geo ==")
GOOD = [
    (lambda: geo.rounded_box("t_qa_g1", (1.0, 0.8, 0.6), 0.15), "box r0.15"),
    (lambda: geo.rounded_box("t_qa_g2", (1.0, 1.0, 1.0), 0.0), "box sharp"),
    (lambda: geo.cylinder("t_qa_g3", 0.5, 1.0, segments=32, bevel=0.1),
     "cylinder bevel"),
    (lambda: geo.cylinder("t_qa_g4", 0.5, 1.0, segments=32, radius_top=0.0),
     "cone"),
    (lambda: geo.torus("t_qa_g5", 1.0, 0.3, 32, 12), "torus"),
    (lambda: geo.tube("t_qa_g6", [(0, 0, 0), (0, 0, 1), (1, 0, 1)], 0.1, 12),
     "tube bends"),
    (lambda: geo.lathe("t_qa_g9", [(1.0, 0.0), (1.0, 2.0)], segments=32),
     "lathe cyl"),
    (lambda: geo.extrude_polygon("t_qa_g7", [(-1, -1), (1, -1), (1, 1),
                                             (-1, 1)], 1.0), "extrude sq"),
    (lambda: geo.capsule("t_qa_g8", 0.5, 2.0, segments=24, rings=8),
     "capsule"),
]
for fn, label in GOOD:
    obj = fn()
    res = check_mesh(obj)
    expect(res, {}, label, obj)
    me = obj.data
    st = res['stats']
    check(st['verts'] == len(me.vertices), f"{label}: verts stat")
    check(st['faces'] == len(me.polygons), f"{label}: faces stat")
    check(st['tris'] == sum(len(p.vertices) - 2 for p in me.polygons),
          f"{label}: tris stat")
    check(st['parts'] == 1, f"{label}: parts stat {st['parts']}")
    check(res['ok'] is True, f"{label}: ok not True")
    clean_up(obj)

print("== good meshes from bmesh and raw data ==")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new("t_qa_bm_m")
bm.to_mesh(me)
bm.free()
me.update()
obj = bpy.data.objects.new("t_qa_bm", me)
bpy.context.scene.collection.objects.link(obj)
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {}, "bmesh cube", obj)
clean_up(obj)

obj = build_box_mesh("t_qa_raw")
res = check_mesh(obj)
expect(res, {}, "raw box + grid uvs", obj)
clean_up(obj)

# multi-part good: chain of boxes, first overlapping, next 0.2 mm apart
obj = build_multi_box("t_qa_chain", [((0.0, 0, 0), 0.5, False),
                                     ((0.9, 0, 0), 0.5, False),
                                     ((1.9002, 0, 0), 0.5, False)])
res = check_mesh(obj)
expect(res, {}, "chain attached (overlap + 0.2mm gap)", obj)
check(res['stats']['parts'] == 3, f"chain: parts {res['stats']['parts']}")
clean_up(obj)

# two overlapping boxes, unwrapped as one mesh
va, fa = [], []
add_box(va, fa, (0, 0, 0), 0.5)
add_box(va, fa, (0.9, 0, 0), 0.5)
fa = orient_outward(va, fa)
obj = mesh_from(va, fa, "t_qa_uvm")
geo.unwrap(obj)
res = check_mesh(obj)
expect(res, {}, "two boxes, unwrap", obj)
clean_up(obj)

print("== floating: attachment distance and main body ==")
# gap just under 0.5 mm: attached, nothing reported
obj = build_multi_box("t_qa_gap_ok", [((0, 0, 0), 0.5, False),
                                      ((1.0004, 0, 0), 0.5, False)])
res = check_mesh(obj)
expect(res, {}, "gap 0.4mm attached", obj)
check(res['stats']['parts'] == 2, "gap ok: parts")
clean_up(obj)

# gap just over 0.5 mm: the second part floats
obj = build_multi_box("t_qa_gap_bad", [((0, 0, 0), 0.5, False),
                                       ((1.0006, 0, 0), 0.5, False)])
res = check_mesh(obj)
expect(res, {'floating_part': 1}, "gap 0.6mm floating", obj)
clean_up(obj)

# chain with a 2 mm gap at the end: one floating part
obj = build_multi_box("t_qa_chain2", [((0, 0, 0), 0.5, False),
                                      ((0.9, 0, 0), 0.5, False),
                                      ((1.9002, 0, 0), 0.5, False),
                                      ((2.9022, 0, 0), 0.5, False)])
res = check_mesh(obj)
expect(res, {'floating_part': 1}, "chain + 2mm gap", obj)
check(res['stats']['parts'] == 4, "chain2: parts")
clean_up(obj)

# main body = the attached group with the most volume:
# G1 = two small boxes chained (volume 0.016), G2 = 0.125, G3 = 0.216
obj = build_multi_box("t_qa_vol", [((0, 0, 0), 0.1, False),
                                   ((0.15, 0, 0), 0.1, False),
                                   ((3, 0, 0), 0.25, False),
                                   ((6, 0, 0), 0.3, False)])
res = check_mesh(obj)
expect(res, {'floating_part': 3}, "main body by volume", obj)
check(res['stats']['parts'] == 4, "vol: parts")
clean_up(obj)

# ---------------------------------------------------------------- single faults
print("== single planted faults ==")

# open_edge: box without its top face -> 4 boundary edges
verts, faces = [], []
add_box(verts, faces, (0, 0, 0), 0.5)
faces = orient_outward(verts, faces)
faces.pop(1)
obj = mesh_from(verts, faces, "t_qa_open")
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'open_edge': 4}, "open box", obj)
clean_up(obj)

# non_manifold_edge: two cubes sharing one face (12 verts, 11 faces);
# the four edges of the shared face carry three faces each
verts = [(-1.0, -0.5, -0.5), (-1.0, 0.5, -0.5), (-1.0, 0.5, 0.5),
         (-1.0, -0.5, 0.5),
         (0.0, -0.5, -0.5), (0.0, 0.5, -0.5), (0.0, 0.5, 0.5),
         (0.0, -0.5, 0.5),
         (1.0, -0.5, -0.5), (1.0, 0.5, -0.5), (1.0, 0.5, 0.5),
         (1.0, -0.5, 0.5)]
faces = [(0, 1, 2, 3),          # A left
         (0, 4, 5, 1),          # A bottom
         (3, 7, 6, 2),          # A top
         (1, 5, 6, 2),          # A back
         (0, 3, 7, 4),          # A front
         (4, 5, 6, 7),          # shared
         (4, 8, 9, 5),          # B bottom
         (7, 11, 10, 6),        # B top
         (5, 9, 10, 6),         # B back
         (4, 7, 11, 8),         # B front
         (8, 9, 10, 11)]        # B right
faces = orient_outward(verts, faces)
obj = mesh_from(verts, faces, "t_qa_nm")
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'non_manifold_edge': 4}, "double cube", obj)
check(res['stats']['parts'] == 1, f"double cube parts {res['stats']['parts']}")
clean_up(obj)

# loose_geometry: a lone edge and two vertices 0.2 mm from the box surface
verts, faces = [], []
add_box(verts, faces, (0, 0, 0), 0.5)
faces = orient_outward(verts, faces)
verts.append((0.5002, 0.0, 0.0))
verts.append((0.5002, 0.1, 0.0))
obj = mesh_from(verts, faces, "t_qa_loose", edges=[(8, 9)])
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'loose_geometry': 3}, "loose edge + 2 verts (attached)", obj)
check(res['stats']['parts'] == 2, f"loose parts {res['stats']['parts']}")
clean_up(obj)

# a lone vertex touching the surface: only loose_geometry
verts, faces = [], []
add_box(verts, faces, (0, 0, 0), 0.5)
faces = orient_outward(verts, faces)
verts.append((0.5002, 0.0, 0.0))
obj = mesh_from(verts, faces, "t_qa_loose_v")
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'loose_geometry': 1}, "lone touching vertex", obj)
clean_up(obj)

# inconsistent_winding: one face of a box wound the wrong way -> its
# 4 edges disagree with the neighbours
verts, faces = [], []
add_box(verts, faces, (0, 0, 0), 0.5)
faces = orient_outward(verts, faces)
faces[2] = tuple(reversed(faces[2]))
obj = mesh_from(verts, faces, "t_qa_wind")
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'inconsistent_winding': 4}, "one flipped face", obj)
clean_up(obj)

# flipped_normals: a whole box wound inwards
obj = build_box_mesh("t_qa_flip", inward=True)
res = check_mesh(obj)
expect(res, {'flipped_normals': 1}, "inward box", obj)
clean_up(obj)

# flipped_normals: a small inside-out box on a big good one
obj = build_multi_box("t_qa_flip_in", [((0, 0, 0), 0.5, False),
                                       ((0, 0, 0), 0.1, True)])
res = check_mesh(obj)
expect(res, {'flipped_normals': 1}, "inside-out part inside good part", obj)
check(res['stats']['parts'] == 2, "flip-in: parts")
clean_up(obj)

# flipped_normals: the same, far from the origin
obj = build_multi_box("t_qa_flip_far", [((1000, 1000, 1000), 0.5, False),
                                        ((1000, 1000, 1000), 0.1, True)])
res = check_mesh(obj)
expect(res, {'flipped_normals': 1}, "inside-out part far from origin", obj)
clean_up(obj)

# zero_area_face: box whose top is split by a vertex on its front edge;
# the first triangle is degenerate (collinear), the mesh stays closed
verts, faces = [], []
add_box(verts, faces, (0, 0, 0), 0.5)
faces = orient_outward(verts, faces)
faces[1] = (4, 5, 8)          # degenerate: 8 lies on the edge 4-5
faces += [(5, 6, 8), (6, 7, 8), (7, 4, 8)]
verts.append((0.0, -0.5, 0.5))
obj = mesh_from(verts, faces, "t_qa_zero")
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'zero_area_face': 1}, "degenerate face", obj)
clean_up(obj)

# doubled_vertex: two boxes offset by (5e-6, 3e-6, 3e-6) m: every one of
# the 8 vertex pairs is closer than 1e-5 m; the parts touch, so nothing
# else is reported
obj = build_multi_box("t_qa_dbl", [((0, 0, 0), 0.5, False),
                                   ((5e-6, 3e-6, 3e-6), 0.5, False)])
res = check_mesh(obj)
expect(res, {'doubled_vertex': 16}, "offset boxes", obj)
clean_up(obj)

# tri_budget
obj = build_box_mesh("t_qa_budget")
res = check_mesh(obj, max_tris=None)
expect(res, {}, "budget none", obj)
res = check_mesh(obj, max_tris=12)
expect(res, {}, "budget exactly 12", obj)
res = check_mesh(obj, max_tris=11)
expect(res, {'tri_budget': 12}, "budget 11", obj)
clean_up(obj)

# unapplied_transform
obj = build_box_mesh("t_qa_xform")
obj.location = (5.0, -2.0, 1.0)
res = check_mesh(obj)
expect(res, {}, "location only", obj)
obj.rotation_euler = (0.0, 0.0, 0.3)
res = check_mesh(obj)
expect(res, {'unapplied_transform': 1}, "rotation", obj)
obj.scale = (2.0, 1.0, 1.0)
res = check_mesh(obj)
expect(res, {'unapplied_transform': 1}, "rotation and scale", obj)
obj.rotation_euler = (0.0, 0.0, 0.0)
obj.scale = (1.0, 1.0, 1.0)
obj.scale = (1.0, -1.0, 1.0)
res = check_mesh(obj)
expect(res, {'unapplied_transform': 1}, "negative scale", obj)
clean_up(obj)

# no_uv: raw box without any UV layer; no other uv code is reported
obj = build_box_mesh("t_qa_nouv", grid=False)
res = check_mesh(obj)
expect(res, {'no_uv': 1}, "no uv layer", obj)
layer = obj.data.uv_layers.new(name="UV")
res = check_mesh(obj)
expect(res, {'no_uv': 1}, "wrongly named uv layer", obj)
obj.data.uv_layers.remove(layer)
clean_up(obj)

# uv_out_of_range: two faces' UVs shifted whole out of 0..1 (shifting a
# whole face keeps the raster honest: no distorted polygon over its
# neighbours).  4 + 4 loops are out of range.
obj = build_box_mesh("t_qa_uvr")
me = obj.data
layer = me.uv_layers["UVMap"]
for li in me.polygons[0].loop_indices:
    u, v = layer.data[li].uv
    layer.data[li].uv = (u - 1.2, v)
for li in me.polygons[1].loop_indices:
    u, v = layer.data[li].uv
    layer.data[li].uv = (u, v + 1.2)
res = check_mesh(obj)
expect(res, {'uv_out_of_range': 8}, "uv out of range", obj)
clean_up(obj)

# uv_zero_area: one face's UVs collapsed to a single point
obj = build_box_mesh("t_qa_uvz")
me = obj.data
layer = me.uv_layers["UVMap"]
for li in me.polygons[0].loop_indices:
    layer.data[li].uv = (0.3, 0.3)
res = check_mesh(obj)
expect(res, {'uv_zero_area': 1}, "collapsed uv face", obj)
clean_up(obj)

# uv_overlap: on an unwrapped cylinder, eight side faces' UVs copied onto
# eight other side faces (about 17% of the used area lies on top)
obj = geo.cylinder("t_qa_uvo", 0.5, 1.0, segments=32)
me = obj.data
layer = me.uv_layers["UVMap"]
for k in range(8):
    src = me.polygons[32 + k]
    dst = me.polygons[40 + k]
    uvs = [tuple(layer.data[li].uv) for li in src.loop_indices]
    for li, uv in zip(dst.loop_indices, uvs):
        layer.data[li].uv = uv
res = check_mesh(obj)
expect(res, {'uv_overlap': 16}, "uv overlap", obj)
clean_up(obj)

# ---------------------------------------------------------------- combinations
print("== combinations ==")

# inside-out small box floating 2 mm above a big good box
obj = build_multi_box("t_qa_c1", [((0, 0, 0), 0.5, False),
                                  ((0, 0, 0.702), 0.1, True)])
res = check_mesh(obj)
expect(res, {'flipped_normals': 1, 'floating_part': 1},
       "flipped + floating", obj)
clean_up(obj)

# no UV map and an unapplied rotation
obj = build_box_mesh("t_qa_c2", grid=False)
obj.rotation_euler = (0.2, 0.0, 0.0)
res = check_mesh(obj)
expect(res, {'no_uv': 1, 'unapplied_transform': 1}, "no uv + transform", obj)
clean_up(obj)

# open box (4 open edges) plus a loose vertex 10 cm away (also floating)
verts, faces = [], []
add_box(verts, faces, (0, 0, 0), 0.5)
faces = orient_outward(verts, faces)
faces.pop(1)
verts.append((0.6, 0.0, 0.0))
obj = mesh_from(verts, faces, "t_qa_c3")
grid_uvs(obj)
res = check_mesh(obj)
expect(res, {'open_edge': 4, 'loose_geometry': 1, 'floating_part': 1},
       "open + loose far", obj)
clean_up(obj)

# doubled vertices on a mesh that also has an unapplied scale
obj = build_multi_box("t_qa_c4", [((0, 0, 0), 0.5, False),
                                  ((5e-6, 3e-6, 3e-6), 0.5, False)])
obj.scale = (1.0, 1.0, 2.0)
res = check_mesh(obj)
expect(res, {'doubled_vertex': 16, 'unapplied_transform': 1},
       "doubled + transform", obj)
clean_up(obj)

# ---------------------------------------------------------------- edge cases
print("== edge cases and errors ==")

# empty mesh
me = bpy.data.meshes.new("t_qa_empty_m")
me.from_pydata([], [], [])
obj = bpy.data.objects.new("t_qa_empty", me)
bpy.context.scene.collection.objects.link(obj)
res = check_mesh(obj)
expect(res, {'no_uv': 1}, "empty mesh", obj)
check(res['stats'] == {'verts': 0, 'faces': 0, 'tris': 0, 'parts': 0},
      f"empty mesh stats {res['stats']}")
clean_up(obj)

# non-mesh object and bad max_tris
nonmesh = bpy.data.objects.new("t_qa_nm", None)
bpy.context.scene.collection.objects.link(nonmesh)
try:
    check_mesh(nonmesh)
    check(False, "check_mesh(non-mesh): no ValueError")
except ValueError:
    pass
except Exception as exc:  # noqa: BLE001
    check(False, f"check_mesh(non-mesh): {type(exc).__name__}, want ValueError")
bpy.data.objects.remove(nonmesh)
obj = build_box_mesh("t_qa_err")
for bad in ("x", -1, 2.5):
    try:
        check_mesh(obj, max_tris=bad)
        check(False, f"check_mesh max_tris={bad!r}: no ValueError")
    except ValueError:
        pass
    except Exception as exc:  # noqa: BLE001
        check(False, f"check_mesh max_tris={bad!r}: "
                     f"{type(exc).__name__}, want ValueError")
clean_up(obj)

# read-only: no trace on the object, scene, selection, mode, data blocks
a = geo.rounded_box("t_qa_tr_a", (1.0, 1.0, 1.0), 0.1)
b = geo.cylinder("t_qa_tr_b", 0.5, 1.0, 16)
vl = bpy.context.view_layer
vl.objects.active = b
b.select_set(True)
a.select_set(False)
before_verts = [(v.co.x, v.co.y, v.co.z) for v in a.data.vertices]
state0 = (sorted(o.name for o in vl.objects if o.select_get()),
          vl.objects.active.name if vl.objects.active else None,
          bpy.context.mode,
          len(bpy.data.objects), len(bpy.data.meshes),
          len(bpy.context.scene.objects))
check_mesh(a)
check_mesh(b, max_tris=100000)
after_verts = [(v.co.x, v.co.y, v.co.z) for v in a.data.vertices]
state1 = (sorted(o.name for o in vl.objects if o.select_get()),
          vl.objects.active.name if vl.objects.active else None,
          bpy.context.mode,
          len(bpy.data.objects), len(bpy.data.meshes),
          len(bpy.context.scene.objects))
check(before_verts == after_verts, "check_mesh moved vertices")
check(state0 == state1, f"check_mesh changed scene state {state0} -> {state1}")
clean_up(a)
clean_up(b)

# ---------------------------------------------------------------- speed
print("== speed: 60,000 triangles in 80 parts ==")
n_seg, m_seg = 27, 14          # 27*14 quads = 756 tris per torus
verts, faces = [], []
for k in range(80):
    cx = (k % 9 - 4) * 3.0
    cy = (k // 9 - 4) * 3.0
    base_v = len(verts)
    for i in range(n_seg):
        th = 2.0 * math.pi * i / n_seg
        ct, st_ = math.cos(th), math.sin(th)
        for j in range(m_seg):
            ph = 2.0 * math.pi * j / m_seg
            rad = 1.0 + 0.3 * math.cos(ph)
            verts.append((cx + rad * ct, cy + rad * st_, 0.3 * math.sin(ph)))
    for i in range(n_seg):
        i2 = (i + 1) % n_seg
        for j in range(m_seg):
            j2 = (j + 1) % m_seg
            faces.append((base_v + i * m_seg + j, base_v + i2 * m_seg + j,
                          base_v + i2 * m_seg + j2, base_v + i * m_seg + j2))
t0 = time.time()
faces = orient_outward(verts, faces)
obj = mesh_from(verts, faces, "t_qa_perf")
grid_uvs(obj)
build_dt = time.time() - t0
t0 = time.time()
res = check_mesh(obj)
dt = time.time() - t0
check(dt < 10.0, f"check_mesh took {dt:.2f}s, want < 10s")
print(f"  build {build_dt:.2f}s, check {dt:.2f}s")
st = res['stats']
check(st['verts'] == 80 * n_seg * m_seg, f"perf verts {st['verts']}")
check(st['faces'] == 80 * n_seg * m_seg, f"perf faces {st['faces']}")
check(st['tris'] == 80 * n_seg * m_seg * 2, f"perf tris {st['tris']}")
check(st['parts'] == 80, f"perf parts {st['parts']}")
# the 80 tori are 3 m apart: only the floating parts may be reported
expect(res, {'floating_part': 79}, "perf mesh", obj)
clean_up(obj)

# ---------------------------------------------------------------- qa_file
print("== qa_file.py ==")
import qa_file

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
path_a = os.path.join(ROOT, "out", "t_qa_scene_a.blend")
path_b = os.path.join(ROOT, "out", "t_qa_scene_b.blend")
good = geo.rounded_box("t_qa_f_good", (1.0, 1.0, 1.0), 0.1)
bpy.ops.wm.save_as_mainfile(filepath=path_a)
rc = qa_file.main([path_a])
check(rc == 0, f"qa_file all-good file: rc {rc}, want 0")
bad = build_box_mesh("t_qa_f_bad", grid=False)   # no UV map
bpy.ops.wm.save_as_mainfile(filepath=path_b)
rc = qa_file.main([path_b])
check(rc == 1, f"qa_file file with issues: rc {rc}, want 1")
rc = qa_file.main([path_a, "--max-tris", "10"])
check(rc == 1, f"qa_file budget exceeded: rc {rc}, want 1")
rc = qa_file.main([path_a, "--max-tris", "1000000"])
check(rc == 0, f"qa_file big budget: rc {rc}, want 0")
rc = qa_file.main([os.path.join(ROOT, "out", "t_qa_no_such.blend")])
check(rc == 2, f"qa_file missing file: rc {rc}, want 2")
rc = qa_file.main([])
check(rc == 2, f"qa_file no args: rc {rc}, want 2")
rc = qa_file.main([path_a, "--max-tris", "abc"])
check(rc == 2, f"qa_file bad --max-tris: rc {rc}, want 2")
for p in (path_a, path_b):
    if os.path.isfile(p):
        os.remove(p)

# ---------------------------------------------------------------- verdict
print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES")
    for m in FAILURES:
        print(" -", m)
    sys.exit(1)
print("all tests passed")
sys.exit(0)