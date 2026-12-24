"""Mesh quality checks for Blender 4.5 (bpy, bmesh, mathutils only).

``check_mesh(obj, max_tris=None)`` inspects one mesh object and returns::

    {'ok': bool,
     'issues': [{'code': str, 'object': str, 'count': int, 'detail': str}, ...],
     'stats': {'verts': int, 'faces': int, 'tris': int, 'parts': int}}

``ok`` is True exactly when ``issues`` is empty, there is at most one issue
per code and ``count`` is the number of mesh elements affected.  The check
is read-only: it does not change the object, the scene, the selection or the
mode, and it leaves no data blocks behind (the BVH trees and grids it
builds are local and dropped).

What is checked (one code per fault, every fault that is there is
reported, a clean mesh reports nothing):

* ``open_edge``            edges with exactly one face
* ``non_manifold_edge``    edges with three or more faces
* ``loose_geometry``       vertices or edges without any face
* ``inconsistent_winding`` neighbouring faces whose winding disagrees
* ``flipped_normals``      connected parts that are inside out (every part
  on its own: a small inside-out part on a big good one, parts far from
  the origin)
* ``zero_area_face``       face area below 1e-10 square metres
* ``doubled_vertex``       vertices of the same connected or touching
  geometry closer than 1e-5 m to another vertex
* ``floating_part``        connected parts not attached to the main body;
  two parts are attached when their surfaces cross, come within 0.5 mm of
  each other, or one lies inside the other, and attachment is passed
  along (A touches B, B touches C).  The main body is the attached group
  with the most volume.
* ``tri_budget``           more triangles than ``max_tris`` (only when
  given; exactly ``max_tris`` is fine)
* ``unapplied_transform``  object rotation or scale (location alone is fine)
* ``no_uv``                no UV map named ``UVMap``; no other UV code is
  reported then
* ``uv_out_of_range``      UVs outside 0..1 by more than 1e-5
* ``uv_zero_area``         faces with (almost) no UV area
* ``uv_overlap``           faces whose UVs lie on top of other faces' UVs
  by more than 0.5 percent of the used area; faces that only share an
  edge or touch do not count

``uv_overlap`` is measured on a raster grid (the resolution adapts down
for huge meshes), so the overlap is estimated, not exact; everything else
is exact on the mesh data.
"""

import math
from collections import defaultdict

__all__ = ["check_mesh"]

_ZERO_AREA = 1e-10          # face area below this is a zero-area face (m^2)
_DOUBLED = 1e-5             # vertices closer than this are doubled (m)
_ATTACH = 5e-4              # parts within this distance are attached (m)
_UV_RANGE = 1e-5            # UV slack outside 0..1
_UV_ZERO = 1e-12            # UV polygon area below this is zero
_UV_OVERLAP = 0.005         # overlap above this fraction of used area
_XFORM = 1e-6               # rotation/scale slack around identity
_RASTER_WORK = 2_000_000    # max point-in-poly tests for the UV raster
_RAY_DIRS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
             (0.5773502691896258, 0.5773502691896258,
              0.5773502691896258))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _dist2(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class _UF:
    """Union-find over small integer sets."""

    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def _signed_volume(verts, faces):
    """Signed volume of a closed face list, measured from the mean vertex
    (translation invariant and numerically safe far from the origin)."""
    n = len(verts)
    cx = sum(v[0] for v in verts) / n
    cy = sum(v[1] for v in verts) / n
    cz = sum(v[2] for v in verts) / n
    vol = 0.0
    for f in faces:
        p0 = verts[f[0]]
        a = (p0[0] - cx, p0[1] - cy, p0[2] - cz)
        for k in range(1, len(f) - 1):
            p1 = verts[f[k]]
            p2 = verts[f[k + 1]]
            b = (p1[0] - cx, p1[1] - cy, p1[2] - cz)
            c = (p2[0] - cx, p2[1] - cy, p2[2] - cz)
            vol += _dot(a, _cross(b, c)) / 6.0
    return vol


def _point_in_poly(x, y, pts):
    """Point on or inside a simple polygon (cross-product sign test)."""
    pos = neg = False
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        c = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
        if c > 1e-12:
            pos = True
        elif c < -1e-12:
            neg = True
        if pos and neg:
            return False
    return True


def _bbox_cells(u0, v0, u1, v1, res):
    """Cell index range of a UV bounding box, clamped to the grid."""
    return (max(0, int(u0 * res)), min(res - 1, int(u1 * res)),
            max(0, int(v0 * res)), min(res - 1, int(v1 * res)))


def _raster_uv_overlap(face_uvs):
    """(overlap_cells, covered_cells, involved face indices) on a grid over
    0..1.  Cell centres inside two or more faces count as overlap.  The
    resolution adapts down so the point-in-poly work stays bounded."""
    boxes = []
    for pts in face_uvs:
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        boxes.append((min(us), min(vs), max(us), max(vs)))
    res = 64
    while res > 8:
        work = 0
        for (u0, v0, u1, v1) in boxes:
            i0, i1, j0, j1 = _bbox_cells(u0, v0, u1, v1, res)
            work += max(0, i1 - i0 + 1) * max(0, j1 - j0 + 1)
        if work <= _RASTER_WORK:
            break
        res //= 2
    grid = {}
    inv = 1.0 / res
    for fi, pts in enumerate(face_uvs):
        # skip faces with no UV area: they cover no cells and their sign
        # test would be meaningless
        area = 0.0
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            area += x0 * y1 - x1 * y0
        if abs(area) < 1e-15:
            continue
        i0, i1, j0, j1 = _bbox_cells(*boxes[fi], res)
        for i in range(i0, i1 + 1):
            cx = (i + 0.5) * inv
            for j in range(j0, j1 + 1):
                cy = (j + 0.5) * inv
                if _point_in_poly(cx, cy, pts):
                    grid.setdefault((i, j), []).append(fi)
    covered = len(grid)
    overlap = 0
    involved = set()
    for fl in grid.values():
        if len(fl) >= 2:
            overlap += 1
            involved.update(fl)
    return overlap, covered, involved


def _ray_hits(tree, origin, direction, max_iter=96):
    """Number of surface hits along a ray from origin (ray-cast walking)."""
    hits = 0
    o = tuple(origin)
    for _ in range(max_iter):
        loc = tree.ray_cast(o, direction)
        if loc is None or loc[0] is None:
            break
        p = loc[0]
        t = math.sqrt(_dist2(p, o))
        nxt = (o[0] + direction[0] * (t + 1e-7),
               o[1] + direction[1] * (t + 1e-7),
               o[2] + direction[2] * (t + 1e-7))
        if _dist2(nxt, o) <= 1e-16:
            break
        hits += 1
        o = nxt
    return hits


def _part_samples(verts, faces):
    """Sample points of a part's surface: its vertices, edge midpoints and
    face centroids.  Vertices alone would miss close approaches between
    the interiors of large triangles."""
    pts = []
    eset = set()
    vset = set()
    for f in faces:
        vset.update(f)
        n = len(f)
        for i in range(n):
            a, b = f[i], f[(i + 1) % n]
            eset.add((a, b) if a < b else (b, a))
    pts.extend(verts[v] for v in sorted(vset))
    for (a, b) in sorted(eset):
        pa, pb = verts[a], verts[b]
        pts.append(((pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5,
                    (pa[2] + pb[2]) * 0.5))
    for f in faces:
        n = len(f)
        sx = sy = sz = 0.0
        for v in f:
            p = verts[v]
            sx += p[0]
            sy += p[1]
            sz += p[2]
        pts.append((sx / n, sy / n, sz / n))
    return pts


def _attached(faces_a, faces_b, tree_a, tree_b, verts):
    """True when the two parts' surfaces cross, come within _ATTACH of each
    other, or one lies inside the other."""
    if tree_a.overlap(tree_b):
        return True
    # containment: a vertex of one part inside the other mesh.  Four ray
    # directions (three axes plus a diagonal); a point counts as inside
    # when at least two of them cross the surface an odd number of times,
    # so a single ray grazing an edge cannot decide it.
    for (faces, tree) in ((faces_a, tree_b), (faces_b, tree_a)):
        vset = set()
        for f in faces:
            vset.update(f)
        for v in sorted(vset):
            pt = verts[v]
            odd = 0
            for d in _RAY_DIRS:
                if _ray_hits(tree, pt, d) % 2 == 1:
                    odd += 1
            if odd >= 2:
                return True
    # proximity: sample points of one part within _ATTACH of the other's
    # surface, both ways round
    for (faces, tree) in ((faces_a, tree_b), (faces_b, tree_a)):
        for p in _part_samples(verts, faces):
            hit = tree.find_nearest(p)
            if hit is not None and hit[3] is not None \
                    and hit[3] <= _ATTACH:
                return True
    return False


def _bboxes_overlap(ba, bb, pad):
    return not (ba[3] + pad < bb[0] or bb[3] + pad < ba[0]
                or ba[4] + pad < bb[1] or bb[4] + pad < ba[1]
                or ba[5] + pad < bb[2] or bb[5] + pad < ba[2])


# --------------------------------------------------------------------------
def check_mesh(obj, max_tris=None):
    """Inspect mesh object ``obj``; see the module docstring.  Raises
    ValueError for a non-mesh object or a bad ``max_tris``."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    if max_tris is not None:
        try:
            mt = int(max_tris)
        except (TypeError, ValueError):
            raise ValueError("max_tris must be an integer")
        if mt != max_tris or mt < 0:
            raise ValueError("max_tris must be an integer >= 0, "
                             f"got {max_tris!r}")

    mesh = obj.data
    name = obj.name
    issues = []

    def issue(code, count, detail):
        issues.append({'code': code, 'object': name,
                       'count': int(count), 'detail': detail})

    verts = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    polys = [tuple(p.vertices) for p in mesh.polygons]
    nf = len(polys)
    tris = sum(len(p) - 2 for p in polys)

    # ---- edges: face uses and traversal directions
    edge_uses = defaultdict(list)   # vertex-pair key -> [(face, direction)]
    for fi, pv in enumerate(polys):
        k = len(pv)
        for i in range(k):
            a, b = pv[i], pv[(i + 1) % k]
            key = (a, b) if a < b else (b, a)
            edge_uses[key].append((fi, 1 if a < b else -1))
    mesh_edge_keys = set()
    for e in mesh.edges:
        a, b = e.vertices
        mesh_edge_keys.add((a, b) if a < b else (b, a))

    open_edges = sum(1 for uses in edge_uses.values() if len(uses) == 1)
    non_manifold = sum(1 for uses in edge_uses.values() if len(uses) >= 3)
    if open_edges:
        issue('open_edge', open_edges,
              f"{open_edges} edge(s) used by exactly one face")
    if non_manifold:
        issue('non_manifold_edge', non_manifold,
              f"{non_manifold} edge(s) used by three or more faces")

    # ---- loose geometry: vertices and edges without any face
    faced_verts = set()
    for pv in polys:
        faced_verts.update(pv)
    loose_verts = [i for i in range(len(verts)) if i not in faced_verts]
    loose_edges = [k for k in mesh_edge_keys if k not in edge_uses]
    n_loose = len(loose_verts) + len(loose_edges)
    if n_loose:
        issue('loose_geometry', n_loose,
              f"{len(loose_verts)} vertex(ies) and {len(loose_edges)} "
              f"edge(s) without any face")

    # ---- connected parts (vertices joined by faces and by edges)
    uf = _UF(len(verts))
    for pv in polys:
        for i in range(1, len(pv)):
            uf.union(pv[0], pv[i])
    for e in mesh.edges:
        uf.union(e.vertices[0], e.vertices[1])
    comp_of = [uf.find(i) for i in range(len(verts))]
    comp_faces = defaultdict(list)
    comp_verts = defaultdict(list)
    for fi, pv in enumerate(polys):
        comp_faces[comp_of[pv[0]]].append(fi)
    for v in range(len(verts)):
        comp_verts[comp_of[v]].append(v)
    comps = sorted(set(comp_of) | set(comp_faces))
    n_parts = len(comps)

    # ---- inconsistent winding: two faces on one edge traversing it the
    # same way (only two-face edges have a well-defined disagreement)
    bad_winding = 0
    for uses in edge_uses.values():
        if len(uses) == 2 and uses[0][1] == uses[1][1]:
            bad_winding += 1
    if bad_winding:
        issue('inconsistent_winding', bad_winding,
              f"{bad_winding} edge(s) whose two faces wind the same way")

    # ---- per-part volumes; a part's volume is defined only when its
    # surface is closed (every edge of its faces has exactly two faces)
    bad_comp = set()
    for key, uses in edge_uses.items():
        if len(uses) != 2:
            bad_comp.add(comp_of[key[0]])
    vol_of = {}
    for c in comps:
        cf = comp_faces.get(c, [])
        vol_of[c] = _signed_volume(verts, [polys[f] for f in cf]) \
            if (cf and c not in bad_comp) else None

    # ---- flipped normals: closed parts winding inwards
    flipped = [c for c in comps
               if vol_of[c] is not None and vol_of[c] < 0.0]
    if flipped:
        issue('flipped_normals', len(flipped),
              f"{len(flipped)} connected part(s) wound inside out")

    # ---- zero-area faces
    zero_area = 0
    for p in mesh.polygons:
        if p.area < _ZERO_AREA:
            zero_area += 1
    if zero_area:
        issue('zero_area_face', zero_area,
              f"{zero_area} face(s) with area below {_ZERO_AREA:g} m^2")

    # ---- doubled vertices: any two vertices closer than _DOUBLED.  Such a
    # pair is by definition part of the same connected or touching
    # geometry (0.01 mm is well inside the 0.5 mm attachment distance).
    doubled = set()
    if len(verts) >= 2:
        cell = _DOUBLED
        grid = defaultdict(list)
        for i, (x, y, z) in enumerate(verts):
            grid[(int(math.floor(x / cell)),
                  int(math.floor(y / cell)),
                  int(math.floor(z / cell)))].append(i)
        # half of the 26 neighbour cells plus the own cell, so every pair
        # of cells is visited once from one side only
        offsets = [(0, 0, 0)] + [
            (dx, dy, dz)
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]
        thresh2 = _DOUBLED * _DOUBLED
        for i, (x, y, z) in enumerate(verts):
            gx = int(math.floor(x / cell))
            gy = int(math.floor(y / cell))
            gz = int(math.floor(z / cell))
            for (dx, dy, dz) in offsets:
                for j in grid.get((gx + dx, gy + dy, gz + dz), ()):
                    if j <= i:
                        continue
                    if _dist2((x, y, z), verts[j]) < thresh2:
                        doubled.add(i)
                        doubled.add(j)
    if doubled:
        issue('doubled_vertex', len(doubled),
              f"{len(doubled)} vertex(ies) closer than {_DOUBLED:g} m to "
              f"another vertex of the same or touching geometry")

    # ---- floating parts: attachment groups over the connected parts.
    # Two parts are attached when their surfaces cross, come within
    # _ATTACH of each other, or one lies inside the other; attachment is
    # passed along.  The main body is the group with the most volume.
    if n_parts > 1:
        from mathutils.bvhtree import BVHTree
        bb_of = {}
        trees = {}
        for c in comps:
            cv = comp_verts[c]
            xs = [verts[v][0] for v in cv]
            ys = [verts[v][1] for v in cv]
            zs = [verts[v][2] for v in cv]
            bb_of[c] = (min(xs), min(ys), min(zs),
                        max(xs), max(ys), max(zs))
            cf = comp_faces.get(c, [])
            if cf:
                vset = set()
                for f in cf:
                    vset.update(polys[f])
                index = {v: i for i, v in enumerate(sorted(vset))}
                local_v = [verts[v] for v in sorted(vset)]
                local_f = [tuple(index[v] for v in polys[f]) for f in cf]
                trees[c] = BVHTree.FromPolygons(local_v, local_f,
                                                all_triangles=False)
        groups = _UF(n_parts)
        root_of = {c: i for i, c in enumerate(comps)}
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                ca, cb = comps[i], comps[j]
                if not _bboxes_overlap(bb_of[ca], bb_of[cb], _ATTACH):
                    continue
                if ca in trees and cb in trees:
                    attached = _attached([polys[f] for f in comp_faces[ca]],
                                         [polys[f] for f in comp_faces[cb]],
                                         trees[ca], trees[cb], verts)
                else:
                    # a part without faces (wire or lone vertices):
                    # attached when one of its vertices is within _ATTACH
                    # of the other part's surface
                    attached = False
                    if cb in trees:
                        loose_v, tree = comp_verts[ca], trees[cb]
                    else:
                        loose_v, tree = comp_verts[cb], trees[ca]
                    for v in loose_v:
                        hit = tree.find_nearest(verts[v])
                        if hit is not None and hit[3] is not None \
                                and hit[3] <= _ATTACH:
                            attached = True
                            break
                if attached:
                    groups.union(root_of[ca], root_of[cb])
        group_vol = defaultdict(float)
        for c in comps:
            v = vol_of[c]
            group_vol[groups.find(root_of[c])] += abs(v) if v is not None \
                else 0.0
        if group_vol:
            main = max(group_vol.items(),
                       key=lambda kv: (kv[1], -kv[0]))[0]
        else:
            main = 0
        floating = [c for c in comps if groups.find(root_of[c]) != main]
        if floating:
            issue('floating_part', len(floating),
                  f"{len(floating)} connected part(s) not attached to the "
                  f"main body")

    # ---- triangle budget
    if max_tris is not None and tris > max_tris:
        issue('tri_budget', tris,
              f"{tris} triangles exceed the budget of {max_tris}")

    # ---- unapplied transform: rotation or scale (location alone is fine)
    rot = tuple(obj.rotation_euler)
    sca = tuple(obj.scale)
    bad_rot = any(abs(c) > _XFORM for c in rot)
    bad_sca = any(abs(c - 1.0) > _XFORM for c in sca)
    if bad_rot or bad_sca:
        what = []
        if bad_rot:
            what.append("rotation " + str(tuple(round(c, 6) for c in rot)))
        if bad_sca:
            what.append("scale " + str(tuple(round(c, 6) for c in sca)))
        issue('unapplied_transform', 1,
              "object has unapplied " + " and ".join(what))

    # ---- UV checks
    layer = mesh.uv_layers.get("UVMap")
    if layer is None:
        found = [l.name for l in mesh.uv_layers]
        issue('no_uv', 1,
              "no UV map named 'UVMap'"
              + (f" (found: {found})" if found else ""))
    else:
        uv_data = layer.data
        n_loops = len(mesh.loops)
        uvs = [None] * n_loops
        out_of_range = 0
        for li in range(n_loops):
            u, v = uv_data[li].uv
            uvs[li] = (u, v)
            if (u < -_UV_RANGE or u > 1.0 + _UV_RANGE
                    or v < -_UV_RANGE or v > 1.0 + _UV_RANGE):
                out_of_range += 1
        if out_of_range:
            issue('uv_out_of_range', out_of_range,
                  f"{out_of_range} UV(s) outside 0..1 by more than "
                  f"{_UV_RANGE:g}")
        face_uvs = []
        zero_uv = 0
        for p in mesh.polygons:
            pts = [uvs[l] for l in p.loop_indices]
            face_uvs.append(pts)
            area = 0.0
            n = len(pts)
            for i in range(n):
                x0, y0 = pts[i]
                x1, y1 = pts[(i + 1) % n]
                area += x0 * y1 - x1 * y0
            if abs(area) < _UV_ZERO:
                zero_uv += 1
        if zero_uv:
            issue('uv_zero_area', zero_uv,
                  f"{zero_uv} face(s) with (almost) no UV area")
        overlap, covered, involved = _raster_uv_overlap(face_uvs)
        if covered and overlap > _UV_OVERLAP * covered:
            frac = overlap / covered
            issue('uv_overlap', len(involved),
                  f"UV overlap of about {frac:.1%} of the used area "
                  f"(limit {_UV_OVERLAP:.1%}), {len(involved)} face(s) "
                  f"involved")

    return {'ok': not issues,
            'issues': issues,
            'stats': {'verts': len(verts), 'faces': nf, 'tris': tris,
                      'parts': n_parts}}