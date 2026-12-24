"""Tests for studio/robot.py.  Run with the blender-run wrapper; exit 0 = pass.

For every seed 0..5 the robot must satisfy, with numbers:

* one joined mesh object ``Robot`` with an identity transform, standing on
  z = 0, about 1.8 m tall (antenna up to 2.05), facing -Y;
* ``qa.check_mesh(mesh, max_tris=60000)`` reports no issue at all, at least
  20000 triangles, at least 80 connected parts, at least 6 materials in use,
  smooth shading with hard edges, ``mats.prepare`` attributes stored;
* the 17 segment names as vertex groups, every vertex in exactly one group
  with weight 1, and no connected part split over two groups;
* the joints dict: pivot of every segment, left/right exact mirror images,
  each pivot within or next to both segments it connects, parent and child
  overlapping there; segments that are not parent and child never cut into
  each other;
* arms hang down and slightly outward, elbows and knees bent (the knee in
  front of the hip-ankle line);
* both soles flat on the ground with at least 12 x 6 cm of contact;
* same seed gives bit-identical vertices; a build stays under 60 s;
* no stray objects or meshes; glow strength between 15 and 25;
* a build never touches data it did not create: objects, cameras, lights
  and unlinked meshes that were in the file before stay as they were, next
  to a first robot, while a second robot is built.
"""

import math
import os
import sys
import time
from collections import defaultdict, deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
from mathutils.bvhtree import BVHTree

from studio import qa, robot

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def near(a, b, tol, msg):
    check(abs(a - b) <= tol, f"{msg}: {a} vs {b} (tol {tol})")


SEGMENTS = ["hips", "spine", "chest", "neck", "head",
            "upper_arm.L", "forearm.L", "hand.L",
            "thigh.L", "shin.L", "foot.L",
            "upper_arm.R", "forearm.R", "hand.R",
            "thigh.R", "shin.R", "foot.R"]
PARENT = {"spine": "hips", "chest": "spine", "neck": "chest", "head": "neck",
          "upper_arm.L": "chest", "forearm.L": "upper_arm.L",
          "hand.L": "forearm.L", "thigh.L": "hips", "shin.L": "thigh.L",
          "foot.L": "shin.L",
          "upper_arm.R": "chest", "forearm.R": "upper_arm.R",
          "hand.R": "forearm.R", "thigh.R": "hips", "shin.R": "thigh.R",
          "foot.R": "shin.R"}


def inside(tree, pt):
    """True when pt lies inside the closed mesh (ray parity, four
    directions, as in studio/qa)."""
    dirs = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (0.5773502691896258,) * 3)
    from mathutils import Vector
    odd = 0
    for d in dirs:
        o = Vector(pt)
        hits = 0
        for _ in range(96):
            loc = tree.ray_cast(o, Vector(d))
            if loc[0] is None:
                break
            t = (loc[0] - o).length
            o = o + Vector(d) * (t + 1e-7)
            hits += 1
        if hits % 2 == 1:
            odd += 1
    return odd >= 2


def segment_trees(mesh_obj, seg):
    """(verts, faces, tree, part_trees) of one vertex group, in mesh
    coordinates.  ``part_trees`` holds one tree per connected part of the
    segment: ray parity only decides inside/outside for one solid, so the
    containment test walks the parts one by one."""
    gi = mesh_obj.vertex_groups[seg].index
    vset = set()
    for v in mesh_obj.data.vertices:
        for ge in v.groups:
            if ge.group == gi:
                vset.add(v.index)
    faces = [tuple(p.vertices) for p in mesh_obj.data.polygons
             if p.vertices[0] in vset]
    vs = [(v.co.x, v.co.y, v.co.z) for v in mesh_obj.data.vertices]
    tree = BVHTree.FromPolygons(vs, faces, all_triangles=False)
    # connected parts of the segment: flood the faces over shared vertices
    fof = defaultdict(list)
    for fi, f in enumerate(faces):
        for v in f:
            fof[v].append(fi)
    face_part = [None] * len(faces)
    parts = []
    for start in range(len(faces)):
        if face_part[start] is not None:
            continue
        pid = len(parts)
        q = deque([start])
        face_part[start] = pid
        comp = []
        while q:
            g = q.popleft()
            comp.append(faces[g])
            for v in faces[g]:
                for h in fof[v]:
                    if face_part[h] is None:
                        face_part[h] = pid
                        q.append(h)
        parts.append(comp)
    part_trees = [BVHTree.FromPolygons(vs, c, all_triangles=False)
                  for c in parts]
    return vs, faces, tree, part_trees


def reset():
    """Empty the scene of every object and mesh (test-side cleanup, so each
    seed starts from a clean file)."""
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)


def test_seed(seed):
    tag = f"seed {seed}"
    reset()
    t0 = time.time()
    res = robot.build_robot(seed)
    dt = time.time() - t0
    check(dt < 60.0, f"{tag}: build took {dt:.1f} s (limit 60)")

    objs = [ob for ob in bpy.data.objects]
    check(len(objs) == 1 and objs[0].name == "Robot",
          f"{tag}: expected only the Robot object, got "
          f"{[ob.name for ob in objs]}")
    check(len(bpy.data.meshes) == 1,
          f"{tag}: stray meshes: {[m.name for m in bpy.data.meshes]}")

    mesh_obj = res['mesh']
    mesh = mesh_obj.data
    check(mesh_obj.type == 'MESH' and mesh_obj.name == "Robot",
          f"{tag}: mesh object must be named Robot")
    mw = mesh_obj.matrix_world
    check(all(abs(mw[i][j] - (1.0 if i == j else 0.0)) < 1e-6
              for i in range(4) for j in range(4)),
          f"{tag}: matrix_world is not identity: {mw}")

    # ---- qa: no issue at all, with the triangle budget
    rep = qa.check_mesh(mesh_obj, max_tris=60000)
    check(rep['ok'], f"{tag}: qa issues: "
          + "; ".join(f"{i['code']}({i['count']})" for i in rep['issues']))
    tris = rep['stats']['tris']
    check(20000 <= tris <= 60000, f"{tag}: tris {tris} outside 20000..60000")
    check(rep['stats']['parts'] >= 80,
          f"{tag}: only {rep['stats']['parts']} connected parts (< 80)")

    # ---- materials in use and prepared attributes
    used = {p.material_index for p in mesh.polygons}
    check(len(used) >= 6, f"{tag}: {len(used)} materials in use (< 6)")
    for attr in ("mats_rest", "mats_ok", "mats_curv", "mats_edge"):
        check(attr in mesh.attributes, f"{tag}: mats.prepare left no "
              f"{attr!r}")
    check(15.0 <= robot._GLOW_STRENGTH <= 25.0,
          f"{tag}: glow strength {robot._GLOW_STRENGTH} outside 15..25")

    # ---- smooth shading with hard edges
    check(all(p.use_smooth for p in mesh.polygons),
          f"{tag}: not all faces are smooth shaded")
    sharp = sum(1 for e in mesh.edges if e.use_edge_sharp)
    check(sharp > 0, f"{tag}: no hard (sharp) edges stored")

    # ---- vertex groups: the 17 segments, one group per vertex, weight 1
    names = sorted(g.name for g in mesh_obj.vertex_groups)
    check(names == sorted(SEGMENTS),
          f"{tag}: vertex groups {names} != the 17 segments")
    gi_of = {g.name: g.index for g in mesh_obj.vertex_groups}
    bad_count = 0
    bad_weight = 0
    for v in mesh.vertices:
        if len(v.groups) != 1:
            bad_count += 1
        elif abs(v.groups[0].weight - 1.0) > 1e-6:
            bad_weight += 1
    check(bad_count == 0, f"{tag}: {bad_count} vertex(ies) not in exactly "
          "one group")
    check(bad_weight == 0, f"{tag}: {bad_weight} vertex(ies) with weight "
          "not 1")

    # ---- a connected part is never split over two groups
    comp_of = {}
    ncomp = 0
    adj = defaultdict(set)
    for p in mesh.polygons:
        vs = p.vertices
        for i in range(1, len(vs)):
            adj[vs[0]].add(vs[i])
            adj[vs[i]].add(vs[0])
    for v in range(len(mesh.vertices)):
        if v in comp_of:
            continue
        q = deque([v])
        comp_of[v] = ncomp
        while q:
            g = q.popleft()
            for h in adj[g]:
                if h not in comp_of:
                    comp_of[h] = ncomp
                    q.append(h)
        ncomp += 1
    seg_of_vert = [None] * len(mesh.vertices)
    for v in mesh.vertices:
        seg_of_vert[v.index] = mesh.vertices[v.index].groups[0].group
    split = 0
    comp_segs = defaultdict(set)
    for v in mesh.vertices:
        comp_segs[comp_of[v.index]].add(seg_of_vert[v.index])
    split = sum(1 for s in comp_segs.values() if len(s) > 1)
    check(split == 0, f"{tag}: {split} connected part(s) split over two "
          "groups")

    # ---- joints
    joints = res['joints']
    check(sorted(joints) == sorted(SEGMENTS),
          f"{tag}: joints keys != the 17 segments")
    for name in SEGMENTS:
        if name.endswith(('.L', '.R')):
            other = joints[name[:-2] + ('.R' if name.endswith('.L')
                                        else '.L')]
            j = joints[name]
            check((-j[0], j[1], j[2]) == tuple(other),
                  f"{tag}: {name} joint {j} is not the mirror of "
                  f"{other}")
    # hips joint: centre of the pelvis
    hj = joints['hips']
    near(hj[0], 0.0, 1e-6, f"{tag}: hips joint x")
    near(hj[2], 0.93, 1e-6, f"{tag}: hips joint z (pelvis centre)")

    trees = {}
    parts_of = {}
    for name in SEGMENTS:
        vs, faces, tree, pt = segment_trees(mesh_obj, name)
        trees[name] = (vs, faces, tree)
        parts_of[name] = pt
        check(len(faces) > 0, f"{tag}: segment {name} is empty")

    # every joint within or next to both segments it connects
    for name, parent in PARENT.items():
        j = joints[name]
        for other in (name, parent):
            vs, faces, tree = trees[other]
            hit = tree.find_nearest(j)
            close = hit is not None and hit[3] is not None and hit[3] <= 0.02
            ins = any(inside(t, j) for t in parts_of[other])
            check(close or ins,
                  f"{tag}: joint {j} of {name} neither inside nor next to "
                  f"{other}")
    # parent and child overlap at the joint, so bending opens no gap
    for child, parent in PARENT.items():
        check(bool(trees[child][2].overlap(trees[parent][2])),
              f"{tag}: {child} and {parent} do not overlap at their joint")

    # segments that are not parent and child never cut into each other
    linked = set()
    for child, parent in PARENT.items():
        linked.add(frozenset((child, parent)))
    bad_pairs = []
    names_sorted = sorted(SEGMENTS)
    for i in range(len(names_sorted)):
        for k in range(i + 1, len(names_sorted)):
            a, b = names_sorted[i], names_sorted[k]
            if frozenset((a, b)) in linked:
                continue
            if trees[a][2].overlap(trees[b][2]):
                bad_pairs.append((a, b))
    check(not bad_pairs, f"{tag}: unrelated segments cut into each other: "
          f"{bad_pairs[:6]}")

    # ---- pose: arms hang down and slightly outward, elbows and knees bent
    for s in (".L", ".R"):
        sh = joints['upper_arm' + s]
        el = joints['forearm' + s]
        wr = joints['hand' + s]
        sx = 1.0 if s == '.L' else -1.0
        check(el[2] < sh[2] - 0.15, f"{tag}: {s} upper arm not hanging down")
        check(sx * wr[0] > sx * sh[0],
              f"{tag}: {s} arm not angled outward")
        check(wr[1] < el[1] - 0.01,
              f"{tag}: {s} elbow not bent (wrist behind elbow)")
        hip = joints['thigh' + s]
        kn = joints['shin' + s]
        an = joints['foot' + s]
        check(kn[2] < hip[2] - 0.2 and an[2] < kn[2] - 0.2,
              f"{tag}: {s} leg not hanging down")
        # the knee joint slightly in front of the line from hip to ankle
        t = (hip[2] - kn[2]) / (hip[2] - an[2])
        line_y = hip[1] + t * (an[1] - hip[1])
        check(kn[1] < line_y - 0.015,
              f"{tag}: {s} knee not in front of the hip-ankle line "
              f"({kn[1]} vs {line_y})")

    # ---- both soles flat on the ground, 12 x 6 cm of contact
    for s in (1, -1):
        pts = [(v.co.x, v.co.y) for v in mesh.vertices if abs(v.co.z) < 1e-6
               and (v.co.x > 0) == (s > 0)]
        check(len(pts) >= 4, f"{tag}: side {s} has no flat sole at z = 0")
        if pts:
            ys = [p[1] for p in pts]
            xs = [p[0] for p in pts]
            check(max(ys) - min(ys) >= 0.12,
                  f"{tag}: side {s} sole contact {max(ys)-min(ys):.3f} m "
                  "long (< 0.12)")
            check(max(xs) - min(xs) >= 0.06,
                  f"{tag}: side {s} sole contact {max(xs)-min(xs):.3f} m "
                  "wide (< 0.06)")

    # ---- height and facing
    zs = [v.co.z for v in mesh.vertices]
    check(abs(min(zs)) < 1e-9, f"{tag}: nothing touches z = 0 "
          f"(min {min(zs)})")
    check(1.75 <= max(zs) <= 2.05, f"{tag}: height {max(zs):.3f} outside "
          "1.75..2.05")
    front = [v.co for v in mesh.vertices
             if 1.60 < v.co.z < 1.72 and v.co.y < -0.13]
    check(len(front) > 8, f"{tag}: no visor/eyes in front of the face "
          f"({len(front)} vertices)")

    # ---- determinism: same seed, bit-identical vertices
    vs1 = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    res2 = robot.build_robot(seed)
    vs2 = [(v.co.x, v.co.y, v.co.z) for v in res2['mesh'].data.vertices]
    check(vs1 == vs2, f"{tag}: same seed gave different vertices")


def test_scene_isolation():
    """A build must never touch data it did not create: with an island-like
    object, a camera, a lamp and unlinked meshes already in the file, and a
    first robot built, a second robot must leave all of that untouched and
    itself leave nothing but its own mesh."""
    reset()
    # pre-existing content: a mesh object, a camera, a lamp, an unlinked mesh
    island_mesh = bpy.data.meshes.new("island_mesh")
    island_mesh.from_pydata([(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0),
                            (0, 0, 2)], [],
                           [(0, 1, 2, 3), (4, 0, 3), (4, 1, 0), (4, 2, 1),
                            (4, 3, 2)])
    island_mesh.update()
    island = bpy.data.objects.new("island", island_mesh)
    bpy.context.scene.collection.objects.link(island)
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("camera", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    lamp_data = bpy.data.lights.new("lamp", 'SUN')
    lamp = bpy.data.objects.new("lamp", lamp_data)
    bpy.context.scene.collection.objects.link(lamp)
    orphan = bpy.data.meshes.new("orphan")     # not linked to any object
    orphan.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    orphan.update()

    pre_objs = {ob.name: ob for ob in bpy.data.objects}
    pre_meshes = {m.name: m for m in bpy.data.meshes}
    r1 = robot.build_robot(0)
    n1 = len(r1['mesh'].data.vertices)
    vs1 = [(v.co.x, v.co.y, v.co.z) for v in r1['mesh'].data.vertices]
    r2 = robot.build_robot(1)

    for name, ob in pre_objs.items():
        check(bpy.data.objects.get(name) is ob,
              f"scene: object {name!r} was touched by a build")
    for name, m in pre_meshes.items():
        check(bpy.data.meshes.get(name) is m,
              f"scene: mesh {name!r} was touched by a build")
    check(orphan.users == 0,
          f"scene: unlinked mesh gained {orphan.users} user(s)")
    check(len(bpy.data.objects) == len(pre_objs) + 2,
          f"scene: {len(bpy.data.objects)} objects, expected "
          f"{len(pre_objs) + 2}")
    check(len(bpy.data.meshes) == len(pre_meshes) + 2,
          f"scene: {len(bpy.data.meshes)} meshes, expected "
          f"{len(pre_meshes) + 2}")
    check([(v.co.x, v.co.y, v.co.z) for v in r1['mesh'].data.vertices] == vs1
          and len(r1['mesh'].data.vertices) == n1,
          "scene: the first robot changed while the second was built")
    reset()


for seed in range(6):
    test_seed(seed)
test_scene_isolation()

if FAILURES:
    print(f"{len(FAILURES)} failure(s)")
    sys.exit(1)
print("all robot checks passed")
sys.exit(0)