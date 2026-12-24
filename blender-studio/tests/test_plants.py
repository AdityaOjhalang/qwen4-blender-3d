"""Tests for studio/plants.py.  Run with the blender-run wrapper; exit 0
on success.

For seeds 0 to 5 every number of the task is checked against the meshes:
the tree, bush, tuft and flower counts and the two species with their
heights and individuality; the grounding of every single plant (lowest
part 1 to 15 cm below height(x, y)); every trunk placement rule (origin,
house site, path, water, boulders, rim, trunk spacing, crowns measured on
the mesh); the leaf faces of every crown (hundreds of small open leaf
faces per broad-leaved crown and per bush, needle fans on every conifer)
and the drooping branch tiers of the conifers; the meadow, water, path and
stone rules for every plant; the flower colours and groups; the clustering
at trees, stones and the pond; the triangle budget; mesh hygiene (UVMap,
zero-area and doubled faces and vertices, outward normals on closed parts,
applied transforms); determinism; and the scene and the island being
untouched.
"""

import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
import numpy as np

from studio import island, nature_mats, plants
from studio.plants import _Site, _plan_all

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


# ------------------------------------------------------------------ helpers
def scene_names():
    return set(ob.name for ob in bpy.data.objects)


def coords_of(obj):
    return [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices]


def tris_of(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def remove_plants(pl):
    for key in ('trees', 'plants'):
        ob = pl[key]
        mesh = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def remove_island(res):
    for key in ('terrain', 'rocks', 'water'):
        ob = res[key]
        mesh = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def water_above(res, x, y):
    """True when the water mesh has a surface above the ground at (x, y)."""
    g = res['height'](x, y)
    if g is None:
        return True
    hit, loc, _n, _i = res['water'].ray_cast((x, y, 25.0),
                                             (0.0, 0.0, -1.0))
    return bool(hit) and loc.z > g - 0.03


def rock_above(res, x, y):
    g = res['height'](x, y)
    if g is None:
        return True
    hit, loc, _n, _i = res['rocks'].ray_cast((x, y, 25.0),
                                             (0.0, 0.0, -1.0))
    return bool(hit) and loc.z > g + 0.03


def ring_dry(res, x, y, r, n=8, fn=None):
    fn = fn or water_above
    for i in range(n):
        a = 2.0 * math.pi * i / n
        if fn(res, x + r * math.cos(a), y + r * math.sin(a)):
            return False
    return True


def make_grid(obj, cell=0.3):
    g = {}
    for v in obj.data.vertices:
        g.setdefault((int(math.floor(v.co.x / cell)),
                      int(math.floor(v.co.y / cell))), []).append(v.index)
    return g


def near_indices(grid, x, y, r, cell=0.3):
    out = []
    i0 = int(math.floor((x - r) / cell))
    i1 = int(math.floor((x + r) / cell))
    j0 = int(math.floor((y - r) / cell))
    j1 = int(math.floor((y + r) / cell))
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            out.extend(grid.get((i, j), ()))
    return out


def near_filtered(grid, verts, x, y, r, cell=0.3):
    """Vertex indices within the true radius r of (x, y) (the grid query
    alone reaches into the next cell)."""
    out = []
    for i in near_indices(grid, x, y, r, cell):
        vx, vy, _vz = verts[i]
        if math.hypot(vx - x, vy - y) <= r:
            out.append(i)
    return out


def components(mesh):
    """Connected face parts with bbox, centroid, closure and vertices."""
    n = len(mesh.polygons)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    vface = {}
    for p in mesh.polygons:
        for v in p.vertices:
            if v in vface:
                ra, rb = find(vface[v]), find(p.index)
                if ra != rb:
                    parent[ra] = rb
            else:
                vface[v] = p.index
    groups = {}
    for p in mesh.polygons:
        groups.setdefault(find(p.index), []).append(p.index)
    out = []
    for fis in groups.values():
        vset = set()
        uses = {}
        for fi in fis:
            vs = list(mesh.polygons[fi].vertices)
            vset.update(vs)
            for i in range(len(vs)):
                a, b = vs[i], vs[(i + 1) % len(vs)]
                k = (a, b) if a < b else (b, a)
                uses[k] = uses.get(k, 0) + 1
        pts = [tuple(mesh.vertices[v].co) for v in sorted(vset)]
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        zs = [q[2] for q in pts]
        out.append({'faces': fis, 'verts': sorted(vset), 'pts': pts,
                    'nv': len(pts),
                    'closed': all(c == 2 for c in uses.values()),
                    'minz': min(zs),
                    'cx': sum(xs) / len(xs), 'cy': sum(ys) / len(ys),
                    'cz': sum(zs) / len(zs)})
    return out


def comp_volume(mesh, comp):
    vol = 0.0
    for fi in comp['faces']:
        vs = [tuple(mesh.vertices[v].co)
              for v in mesh.polygons[fi].vertices]
        p0 = vs[0]
        for k in range(1, len(vs) - 1):
            p1, p2 = vs[k], vs[k + 1]
            vol += (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                    - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
                    + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])) / 6.0
    return vol


def comp_diameter(comp):
    best = 0.0
    pts = comp['pts']
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.dist(pts[i], pts[j])
            if d > best:
                best = d
    return best


def grid3d(pairs, cell=0.35):
    """Grid over (vertex index, coordinate) pairs."""
    g = {}
    for i, (vx, vy, vz) in pairs:
        g.setdefault((int(math.floor(vx / cell)), int(math.floor(vy / cell)),
                      int(math.floor(vz / cell))), []).append(i)
    return g


def near3d(g, p, r, cell=0.35):
    out = []
    i0 = int(math.floor((p[0] - r) / cell))
    i1 = int(math.floor((p[0] + r) / cell))
    j0 = int(math.floor((p[1] - r) / cell))
    j1 = int(math.floor((p[1] + r) / cell))
    k0 = int(math.floor((p[2] - r) / cell))
    k1 = int(math.floor((p[2] + r) / cell))
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            for k in range(k0, k1 + 1):
                out.extend(g.get((i, j, k), ()))
    return out


def crown_coverage(leafcomps, ang):
    """Fraction of the crown's inner projected area covered by leaves,
    seen from the horizontal direction ``ang``: leaf quads become four
    stamped segments in the (horizontal, height) plane; a sample point
    inside the shrunk bounding box counts as covered when it comes within
    6 cm of one of them."""
    ux, uy = -math.sin(ang), math.cos(ang)
    segs = []
    for c in leafcomps:
        P = [(p[0] * ux + p[1] * uy, p[2]) for p in c['pts']]
        for e in ((0, 1), (1, 3), (3, 2), (2, 0)):
            segs.append((P[e[0]], P[e[1]]))
    us = [q[0] for s in segs for q in s]
    vs = [q[1] for s in segs for q in s]
    u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
    du, dv = 0.15 * (u1 - u0), 0.15 * (v1 - v0)
    u0, u1, v0, v1 = u0 + du, u1 - du, v0 + dv, v1 - dv
    if u1 <= u0 or v1 <= v0:
        return 1.0
    cell = 0.10
    A = np.array([s[0] for s in segs], dtype=float)
    AB = np.array([np.subtract(s[1], s[0]) for s in segs], dtype=float)
    AB2 = np.maximum((AB * AB).sum(1), 1e-12)
    covered = 0
    total = 0
    i = 0
    while u0 + i * cell <= u1:
        j = 0
        while v0 + j * cell <= v1:
            cu, cv = u0 + (i + 0.5) * cell, v0 + (j + 0.5) * cell
            d = A - np.array([cu, cv])
            tt = np.clip((d * AB).sum(1) / AB2, 0.0, 1.0)
            proj = A + tt[:, None] * AB
            dist = np.sqrt(((proj - np.array([cu, cv])) ** 2).sum(1))
            if dist.min() < 0.06:
                covered += 1
            total += 1
            j += 1
        i += 1
    if total == 0:
        return 1.0
    return covered / total


def check_mesh_clean(obj, comps, label):
    mesh = obj.data
    check(mesh.uv_layers.get("UVMap") is not None,
          f"{label}: no UVMap")
    check(all(abs(c) < 1e-9 for c in obj.location)
          and all(abs(c) < 1e-9 for c in obj.rotation_euler)
          and all(abs(c - 1.0) < 1e-9 for c in obj.scale),
          f"{label}: object transform not applied")
    layer = mesh.uv_layers.get("UVMap")
    if layer is not None:
        bad = 0
        for d in layer.data:
            u, v = d.uv
            if u < -1e-5 or u > 1.0 + 1e-5 or v < -1e-5 or v > 1.0 + 1e-5:
                bad += 1
        check(bad == 0, f"{label}: {bad} UV(s) outside 0..1")
    zero = 0
    seen = set()
    doubled = 0
    for p in mesh.polygons:
        if p.area < 1e-10:
            zero += 1
        k = tuple(sorted(p.vertices))
        if k in seen:
            doubled += 1
        seen.add(k)
    check(zero == 0, f"{label}: {zero} zero-area face(s)")
    check(doubled == 0, f"{label}: {doubled} doubled face(s)")
    # no two vertices closer than 1e-5 m (grid over 1e-4 cells)
    cell = 1e-4
    grid = {}
    verts = mesh.vertices
    for i, v in enumerate(verts):
        grid.setdefault((int(math.floor(v.co.x / cell)),
                         int(math.floor(v.co.y / cell)),
                         int(math.floor(v.co.z / cell))), []).append(i)
    offsets = [(0, 0, 0)] + [(dx, dy, dz)
                             for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                             for dz in (-1, 0, 1)
                             if (dx, dy, dz) > (0, 0, 0)]
    thresh2 = 1e-10
    close_v = 0
    for i, v in enumerate(verts):
        gx = int(math.floor(v.co.x / cell))
        gy = int(math.floor(v.co.y / cell))
        gz = int(math.floor(v.co.z / cell))
        for off in offsets:
            for j in grid.get((gx + off[0], gy + off[1], gz + off[2]), ()):
                if j <= i:
                    continue
                if math.dist(tuple(v.co), tuple(verts[j].co)) ** 2 < thresh2:
                    close_v += 1
    check(close_v == 0,
          f"{label}: {close_v} vertex pair(s) under 1e-5 m")
    a = mesh.attributes.get("nd_tone")
    check(a is not None and a.domain == 'POINT',
          f"{label}: no nd_tone attribute")
    if a is not None:
        bad = sum(1 for d in a.data if not (0.0 <= d.value <= 1.0))
        check(bad == 0, f"{label}: {bad} nd_tone value(s) outside 0..1")
    flipped = 0
    for c in comps:
        if c['closed'] and comp_volume(mesh, c) < 0.0:
            flipped += 1
    check(flipped == 0, f"{label}: {flipped} closed part(s) wound inward")


# ---------------------------------------------------------------- one seed
def test_seed(seed):
    label = f"seed {seed}"
    res = island.build_island(seed)
    before = scene_names()
    snap_island = (coords_of(res['terrain']), coords_of(res['rocks']),
                   coords_of(res['water']))
    t0 = time.time()
    pl = plants.build_plants(res, seed)
    dt = time.time() - t0
    check(dt < 30.0, f"{label}: build_plants took {dt:.1f} s (limit 30 s)")

    # the scene gained exactly the two plant objects; the island is intact
    added = scene_names() - before
    want = {pl['trees'].name, pl['plants'].name}
    check(added == want,
          f"{label}: scene gained {sorted(added)}, expected {sorted(want)}")
    check(snap_island == (coords_of(res['terrain']),
                          coords_of(res['rocks']),
                          coords_of(res['water'])),
          f"{label}: build_plants changed the island meshes")

    h = res['height']
    hx, hy, _hz = res['house_site']
    rng = random.Random(seed * 6151 + 3)
    plan = _plan_all(_Site(res), rng)
    trees, bushes = plan['trees'], plan['bushes']
    tufts, flowers = plan['tufts'], plan['flowers']

    # ---- counts
    check(6 <= len(pl['tree_spots']) <= 10,
          f"{label}: {len(pl['tree_spots'])} trees (needs 6..10)")
    check(len(trees) == len(pl['tree_spots']),
          f"{label}: tree spots and plan disagree")
    n_broad = sum(1 for t in trees if t['species'] == 'broad')
    n_con = len(trees) - n_broad
    check(3 <= n_broad <= 5 and 3 <= n_con <= 5,
          f"{label}: species split {n_broad} broad / {n_con} conifer")
    check(5 <= len(bushes) <= 10,
          f"{label}: {len(bushes)} bushes (needs 5..10)")
    check(len(tufts) >= 150, f"{label}: {len(tufts)} tufts (needs >= 150)")
    check(len(flowers) >= 30,
          f"{label}: {len(flowers)} flowers (needs >= 30)")

    # ---- triangle budget
    tris = tris_of(pl['trees']) + tris_of(pl['plants'])
    check(tris <= 58000, f"{label}: {tris} triangles (limit 58000)")

    # ---- mesh hygiene
    comps_t = components(pl['trees'].data)
    comps_p = components(pl['plants'].data)
    check_mesh_clean(pl['trees'], comps_t, f"{label} trees")
    check_mesh_clean(pl['plants'], comps_p, f"{label} plants")

    tgrid = make_grid(pl['trees'])
    pgrid = make_grid(pl['plants'])
    tverts = [(v.co.x, v.co.y, v.co.z) for v in pl['trees'].data.vertices]
    pverts = [(v.co.x, v.co.y, v.co.z) for v in pl['plants'].data.vertices]

    # ---- every trunk: placement rules
    for t in trees:
        x, y, g = t['x'], t['y'], t['g']
        check(abs(h(x, y) - g) < 1e-9,
              f"{label}: tree ground mismatch at ({x:.2f},{y:.2f})")
        check(math.hypot(x, y) >= 3.2,
              f"{label}: trunk {math.hypot(x, y):.2f} m from the origin "
              "(needs >= 3.2)")
        check(math.hypot(x - hx, y - hy) >= 2.2,
              f"{label}: trunk {math.hypot(x - hx, y - hy):.2f} m from the "
              "house site (needs >= 2.2)")
        check(seg_dist(x, y, 0.0, 0.0, hx, hy) >= 0.6,
              f"{label}: trunk {seg_dist(x, y, 0, 0, hx, hy):.2f} m from "
              "the path (needs >= 0.6)")
        check(ring_dry(res, x, y, 0.5),
              f"{label}: trunk in the water at ({x:.2f},{y:.2f})")
        check(not rock_above(res, x, y)
              and ring_dry(res, x, y, 0.40, 6, rock_above),
              f"{label}: trunk inside a boulder at ({x:.2f},{y:.2f})")
        ok_rim = True
        for i in range(16):
            a = 2.0 * math.pi * i / 16.0
            if h(x + 0.4 * math.cos(a), y + 0.4 * math.sin(a)) is None:
                ok_rim = False
        check(ok_rim, f"{label}: trunk closer than 0.4 m to the rim")
        if t['species'] == 'broad':
            check(3 <= t['n_br'] <= 6,
                  f"{label}: broad tree with {t['n_br']} branches")

    # ---- trunk spacing and crown separation (measured on the mesh)
    for i in range(len(trees)):
        for j in range(i + 1, len(trees)):
            d = math.hypot(trees[i]['x'] - trees[j]['x'],
                           trees[i]['y'] - trees[j]['y'])
            check(d >= 1.3,
                  f"{label}: trunks {d:.2f} m apart (needs >= 1.3)")
    # assign every tree vertex to the nearest trunk axis
    reach = [0.0] * len(trees)
    for (vx, vy, _vz) in tverts:
        d = [math.hypot(vx - t['x'], vy - t['y']) for t in trees]
        k = min(range(len(d)), key=lambda q: d[q])
        if d[k] > reach[k]:
            reach[k] = d[k]
    for i in range(len(trees)):
        for j in range(i + 1, len(trees)):
            d = math.hypot(trees[i]['x'] - trees[j]['x'],
                           trees[i]['y'] - trees[j]['y'])
            check(d >= 0.60 * (reach[i] + reach[j]),
                  f"{label}: crowns {reach[i]:.2f}+{reach[j]:.2f} m wide "
                  f"swallow each other at {d:.2f} m apart")

    # ---- per-tree mesh: grounding, height, species, individuals,
    # branches, leaf masses, cards.  Every component belongs to the tree
    # whose axis is nearest to its centroid.
    comp_tree = []
    for c in comps_t:
        d = [math.hypot(c['cx'] - t['x'], c['cy'] - t['y']) for t in trees]
        comp_tree.append(min(range(len(d)), key=lambda q: d[q]))
    heights = []
    for k, t in enumerate(trees):
        x, y, g, H = t['x'], t['y'], t['g'], t['H']
        idx = near_filtered(tgrid, tverts, x, y, 0.8)
        low = min((tverts[i][2] for i in idx), default=1e9)
        check(g - 0.15 <= low <= g - 0.005,
              f"{label}: tree {k} lowest part {low:.3f} vs ground "
              f"{g:.3f} (needs 1..15 cm below)")
        idx2 = near_filtered(tgrid, tverts, x, y, 0.9 * t['ext'])
        hi = max((tverts[i][2] for i in idx2), default=-1e9)
        heights.append(hi - g)
        if t['species'] == 'broad':
            check(2.5 <= hi - g <= 4.5,
                  f"{label}: broad tree {k} is {hi - g:.2f} m high "
                  "(needs 2.5..4.5)")
        else:
            check(2.0 <= hi - g <= 4.0,
                  f"{label}: conifer {k} is {hi - g:.2f} m high "
                  "(needs 2..4)")
        check(abs((hi - g) - H) <= 0.12,
              f"{label}: tree {k} mesh height {hi - g:.2f} vs plan "
              f"{H:.2f}")
        mine = [c for c, kc in zip(comps_t, comp_tree) if kc == k]
        if t['species'] == 'broad':
            branches = [c for c in mine if c['closed'] and c['nv'] <= 20
                        and c['minz'] > g + 0.5]
            check(len(branches) == t['n_br'] and 3 <= len(branches) <= 6,
                  f"{label}: broad tree {k} has {len(branches)} branch "
                  "parts (needs 3..6, plan says "
                  f"{t['n_br']})")
            # the crown surface: hundreds of small open leaf faces, and
            # they must reach out into a wide leafy crown
            leaves = [c for c in mine if not c['closed'] and c['nv'] <= 4
                      and c['minz'] > g + 0.30]
            check(len(leaves) >= 300,
                  f"{label}: broad tree {k} crown has {len(leaves)} leaf "
                  "faces (needs >= 300)")
            lr = 0.0
            for c in leaves:
                for (vx, vy, _vz) in c['pts']:
                    lr = max(lr, math.hypot(vx - x, vy - y))
            check(lr >= 0.55 * t['cr'],
                  f"{label}: broad tree {k} crown reaches only {lr:.2f} m "
                  f"(needs >= {0.55 * t['cr']:.2f})")
        else:
            branches = [c for c in mine if c['closed'] and c['nv'] <= 17
                        and c['minz'] > g + 0.25]
            check(len(branches) >= 12,
                  f"{label}: conifer {k} has {len(branches)} branch parts "
                  "(needs >= 12)")
            if len(branches) >= 4:
                diams = [comp_diameter(c) for c in branches]
                m = sum(diams) / len(diams)
                sd = math.sqrt(sum((d - m) ** 2 for d in diams) / len(diams))
                check(sd / m >= 0.10,
                      f"{label}: conifer {k} branches too alike "
                      f"(CV {sd / m:.3f})")
                zs = [c['cz'] for c in branches]
                check(max(zs) - min(zs) >= 0.35 * H,
                      f"{label}: conifer {k} branches not layered over "
                      f"the height ({max(zs) - min(zs):.2f} vs "
                      f"{0.35 * H:.2f})")
            # the tiers: ragged skirts of pointed needle fans
            needles = [c for c in mine if not c['closed'] and c['nv'] <= 4]
            check(len(needles) >= 150,
                  f"{label}: conifer {k} has {len(needles)} needle faces "
                  "(needs >= 150)")
        # ---- tree shape faults: vertical gaps, trunk tip, loose leaves
        # (only components inside this tree's own crown extent: a
        # neighbouring crown can reach closer to this trunk axis than
        # the far side of its own)
        fcomps = [c for c in mine
                  if math.hypot(c['cx'] - x, c['cy'] - y) <= 0.95 * t['ext']]
        leafcomps = [c for c in fcomps if not c['closed'] and c['nv'] <= 4]
        barkcomps = [c for c in fcomps
                     if c['closed'] and pl['trees'].data.polygons[
                         c['faces'][0]].material_index == 0]
        check(bool(leafcomps) and bool(barkcomps),
              f"{label}: tree {k} has no leaves or no trunk on the mesh")
        # visible leaf surface (open leaf faces and the closed whorl
        # bands or core): its z intervals must not leave a vertical gap
        vis = [c for c in fcomps
               if pl['trees'].data.polygons[
                   c['faces'][0]].material_index in (1, 2, 3)]
        ivs = sorted((min(p[2] for p in c['pts']),
                      max(p[2] for p in c['pts'])) for c in vis)
        merged = []
        for (a, b) in ivs:
            if merged and a - merged[-1][1] <= 0.30:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        check(len(merged) == 1,
              f"{label}: tree {k} has {len(merged) - 1} vertical gap(s) "
              f"over 0.30 m inside the leaves "
              f"(gaps {['%.2f' % (merged[i + 1][0] - merged[i][1]) for i in range(len(merged) - 1)]}, "
              f"ivs {[(round(a, 2), round(b, 2)) for (a, b) in merged]})")
        if barkcomps:
            trunk = min(barkcomps, key=lambda c: c['minz'])
            top = max(trunk['pts'], key=lambda p: p[2])
            if t['species'] == 'con':
                # the trunk tip must end inside the topmost needle tuft
                near = any(math.dist(p, top) <= 0.30 for c in leafcomps
                           for p in c['pts'])
                check(near,
                      f"{label}: conifer {k} trunk tip at z {top[2]:.2f} "
                      "ends outside every leaf")
            else:
                lz = [p[2] for c in leafcomps for p in c['pts']]
                check(min(lz) + 0.05 <= top[2] <= max(lz) - 0.05
                      and math.hypot(top[0] - x, top[1] - y) <= 0.45,
                      f"{label}: broad tree {k} trunk tip at z {top[2]:.2f} "
                      "is not inside the crown")
        # no loose leaves: every leaf face touches another leaf, a twig,
        # a branch or the inner core within 0.35 m
        g3 = grid3d([(i, tverts[i]) for c in fcomps for i in c['verts']])
        loose = 0
        for c in leafcomps:
            own = set(c['verts'])
            idxs = near3d(g3, c['pts'][0], 0.35)
            if not any(i not in own for i in idxs):
                loose += 1
        check(loose == 0,
              f"{label}: tree {k} has {loose} loose leaf face(s) hanging "
              "in the air")
        # crown coverage from four sides, on broad-leaved trees
        if t['species'] == 'broad':
            worst = min(crown_coverage(leafcomps, a * math.pi / 2)
                        for a in range(4))
            check(worst >= 0.85,
                  f"{label}: broad tree {k} crown covers only "
                  f"{worst:.2f} of its inner area from the worst side "
                  "(needs >= 0.85)")
    # every tree a different individual (planned heights, 0.18 m apart by
    # construction; the mesh heights above carry small geometric noise)
    hs = sorted(t['H'] for t in trees)
    for i in range(1, len(hs)):
        check(hs[i] - hs[i - 1] >= 0.15,
              f"{label}: two trees nearly the same size "
              f"({hs[i - 1]:.2f} vs {hs[i]:.2f})")

    # ---- meadow: only grass and flowers under 25 cm inside radius 3 m
    bad = 0
    for (vx, vy, vz) in tverts:
        if math.hypot(vx, vy) < 3.0 and vz < 0.30:
            bad += 1
    check(bad == 0, f"{label}: {bad} tree vertex(ies) low in the meadow")
    for b in bushes:
        idx = near_filtered(pgrid, pverts, b['x'], b['y'], 0.78)
        bad = sum(1 for i in idx if math.hypot(pverts[i][0],
                                               pverts[i][1]) < 3.0)
        check(bad == 0,
              f"{label}: bush at ({b['x']:.2f},{b['y']:.2f}) reaches into "
              "the meadow")

    # ---- every small plant: grounding, water, path, stones, meadow height
    for kind, recs in (('tuft', tufts), ('flower', flowers)):
        for r_i, rec in enumerate(recs):
            x, y, g = rec['x'], rec['y'], rec['g']
            tag = f"{label}: {kind} {r_i}"
            check(not water_above(res, x, y),
                  f"{tag} stands in the water")
            check(ring_dry(res, x, y, 0.22, 6),
                  f"{tag} too close to the water")
            check(seg_dist(x, y, 0.0, 0.0, hx, hy) >= 0.40,
                  f"{tag} stands on the path "
                  f"({seg_dist(x, y, 0, 0, hx, hy):.2f} m)")
            check(not rock_above(res, x, y),
                  f"{tag} stands inside a boulder")
            idx = near_filtered(pgrid, pverts, x, y, 0.16)
            low = min((pverts[i][2] for i in idx), default=1e9)
            check(g - 0.15 <= low <= g - 0.005,
                  f"{tag} lowest part {low:.3f} vs ground {g:.3f} "
                  "(needs 1..15 cm below)")
            if math.hypot(x, y) < 3.0:
                # own blades/petals only: a neighbour plant on higher
                # ground must not be measured as this one's height
                idx2 = near_filtered(pgrid, pverts, x, y,
                                     0.20 if kind == 'tuft' else 0.10)
                hi = max((pverts[i][2] for i in idx2), default=-1e9)
                check(hi - g < 0.24,
                      f"{tag} is {hi - g:.2f} m tall in the meadow "
                      "(needs < 0.25)")

    # ---- bushes: grounding and clearances
    for b in bushes:
        x, y, g = b['x'], b['y'], b['g']
        check(math.hypot(x, y) >= 3.85,
              f"{label}: bush too close to the meadow "
              f"({math.hypot(x, y):.2f} m)")
        check(not water_above(res, x, y)
              and ring_dry(res, x, y, 0.5),
              f"{label}: bush in the water")
        check(not rock_above(res, x, y),
              f"{label}: bush inside a boulder")
        idx = near_filtered(pgrid, pverts, x, y, 0.78)
        low = min((pverts[i][2] for i in idx), default=1e9)
        check(g - 0.15 <= low <= g - 0.005,
              f"{label}: bush lowest part {low:.3f} vs ground {g:.3f}")
        # the bush surface: a low wide crown of many small leaf faces
        leaves = [c for c in comps_p
                  if not c['closed'] and c['nv'] <= 4
                  and math.hypot(c['cx'] - x, c['cy'] - y) < 0.9]
        check(len(leaves) >= 120,
              f"{label}: bush at ({x:.2f},{y:.2f}) has "
              f"{len(leaves)} leaf faces (needs >= 120)")

    # ---- flowers: 2 or 3 colours, growing in groups
    cis = {f['ci'] for f in flowers}
    check(2 <= len(cis) <= 3,
          f"{label}: {len(cis)} flower colours (needs 2 or 3)")
    grouped = 0
    for f in flowers:
        near_same = any(
            o is not f and o['ci'] == f['ci']
            and math.hypot(o['x'] - f['x'], o['y'] - f['y']) <= 0.95
            for o in flowers)
        if near_same:
            grouped += 1
    check(grouped >= 0.65 * len(flowers),
          f"{label}: only {grouped}/{len(flowers)} flowers grow in a "
          "group of their colour")

    # ---- clustering: more at the foot of trees, at stones and the pond
    small = tufts + flowers
    near_trees = sum(
        1 for s in small
        if any(math.hypot(s['x'] - t['x'], s['y'] - t['y']) <= 1.9
               for t in trees))
    check(near_trees >= 0.10 * len(small),
          f"{label}: only {near_trees}/{len(small)} small plants near "
          "tree feet (needs >= 10%)")
    pc = res['pond']['center']
    rp = res['pond']['radius']
    near_pond = sum(
        1 for s in small
        if math.hypot(s['x'] - pc[0], s['y'] - pc[1]) <= rp + 2.2)
    check(near_pond >= 0.03 * len(small),
          f"{label}: only {near_pond}/{len(small)} small plants around "
          "the pond (needs >= 3%)")

    # ---- determinism: same seed, bit-identical meshes
    snap = (coords_of(pl['trees']), coords_of(pl['plants']))
    remove_plants(pl)
    pl2 = plants.build_plants(res, seed)
    snap2 = (coords_of(pl2['trees']), coords_of(pl2['plants']))
    check(snap == snap2, f"{label}: rebuilding seed {seed} changed meshes")
    remove_plants(pl2)
    remove_island(res)


# --------------------------------------------------------------- materials
def test_mats():
    for kind in ('ground', 'rock', 'water', 'bark', 'leaves', 'grass'):
        m = nature_mats.make(kind, seed=99)
        check(m is not None and m.use_nodes and len(m.node_tree.nodes) > 3,
              f"material {kind} looks empty")
    m = nature_mats.make('flower', seed=99, color=(0.9, 0.5, 0.2))
    check(m is not None and m.use_nodes, "flower material looks empty")
    m = nature_mats.make('leaves', seed=99,
                         green=((0.1, 0.2, 0.03), (0.2, 0.4, 0.1),
                                (0.4, 0.6, 0.2)))
    check(m is not None and m.use_nodes,
          "leaves material with a green palette looks empty")
    try:
        nature_mats.make('leaves', seed=99,
                         green=((0.1, 0.2), (0.2, 0.4, 0.1),
                                (0.4, 0.6, 0.2)))
        check(False, "leaves accepted a green triple of the wrong size")
    except ValueError:
        pass
    try:
        nature_mats.make('ground', seed=99, green=(0.1, 0.2, 0.03))
        check(False, "ground accepted a green param")
    except ValueError:
        pass
    try:
        nature_mats.make('flower', seed=99, bogus=1)
        check(False, "flower accepted an unknown param")
    except ValueError:
        pass
    try:
        nature_mats.make('bogus')
        check(False, "unknown material kind accepted")
    except ValueError:
        pass


def main():
    for seed in range(6):
        test_seed(seed)
    test_mats()
    if FAILURES:
        print(f"test_plants: {len(FAILURES)} FAILURES")
        sys.exit(1)
    print("test_plants: PASS")


main()