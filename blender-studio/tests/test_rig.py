"""Tests for studio/rig.py.  Run with the blender-run wrapper; exit 0 = pass.

For every seed 0..2 the rig must satisfy, with numbers on the deformed
mesh:

* structure: the armature object ``Rig`` with root (on the ground, not
  deforming) and hips as its child, one deforming bone per segment with its
  head on the joint and the hierarchy of robot.py, the controls
  ``ctrl_foot.L/R`` and knee poles as children of root, nothing else
  deforming; the mesh parented to the rig with an armature modifier;
  ``qa_rig.check_weights`` reports no issue;
* rest pose: the deformed mesh is where it was (below 0.1 mm) with the leg
  controls active;
* foot controls: for many random reachable targets (within 97 % of the leg
  length of the hip) the ankle lands on the control (below 1 mm on the
  deformed foot vertices), the foot turns exactly with the control, the
  knee always bends forward (-Y) and never flips or wobbles sideways along
  the path to the target;
* moving ``hips`` leaves both feet at their controls;
* the arms, spine, neck and head are posed by rotating their bones: a
  positive X rotation swings the arm tails and leans the spine forward
  (-Y) on both sides, a Y rotation turns the head left or right;
* mirrored poses: (w, x, y, z) on the left and (w, x, -y, -z) on the right
  give a mirror image of the deformed mesh;
* natural bends (shoulder and elbow 90 degrees forward, head turn 35
  degrees, chest twist 25 degrees, crouch with the hips 18 cm lower) open
  no gap between a segment and its parent (the deformed segment surfaces
  still meet);
* a build never touches data it did not create.
"""

import math
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from studio import qa_rig, robot, rig as rigmod

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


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
CONTROLS = ["ctrl_foot.L", "ctrl_foot.R", "ctrl_knee.L", "ctrl_knee.R"]


def reset():
    """Empty the scene of every object and mesh (test-side cleanup)."""
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)
    for a in list(bpy.data.armatures):
        bpy.data.armatures.remove(a)


def build(seed):
    reset()
    res = robot.build_robot(seed)
    arm = rigmod.build_rig(res)
    bpy.context.view_layer.update()
    return res, arm


def deformed(mesh_obj):
    """World positions of every vertex of the evaluated mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    oe = mesh_obj.evaluated_get(dg)
    tem = oe.to_mesh()
    mw = oe.matrix_world
    out = [mw @ v.co for v in tem.vertices]
    oe.to_mesh_clear()
    return out


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def move_bone_world(arm, name, delta):
    """Move a pose bone by ``delta`` in world (armature) space, keeping its
    rest rotation; repeated calls never compound (they are relative to the
    rest matrix)."""
    pb = arm.pose.bones[name]
    pb.matrix = (Matrix.Translation(Vector(delta))
                 @ arm.data.bones[name].matrix_local)
    bpy.context.view_layer.update()


def rotate_bone(arm, name, euler):
    pb = arm.pose.bones[name]
    pb.rotation_mode = 'XYZ'
    pb.rotation_euler = euler
    bpy.context.view_layer.update()


def fidelity_err(mesh_obj, arm, de):
    """Largest difference between the deformed mesh and the rigid motion
    each bone predicts for its segment (the deformed mesh really follows
    the bones)."""
    worst = 0.0
    mw = arm.matrix_world
    for name in SEGMENTS:
        pb = arm.pose.bones[name]
        M = mw @ pb.matrix @ arm.data.bones[name].matrix_local.inverted()
        for i in SEG_V[(name, id(mesh_obj.data))]:
            p = M @ mesh_obj.data.vertices[i].co
            e = (p - de[i]).length
            if e > worst:
                worst = e
    return worst


def seg_vertices(mesh_obj):
    """segment name -> vertex indices (every vertex is in one group)."""
    gi = {g.name: g.index for g in mesh_obj.vertex_groups}
    out = defaultdict(list)
    for v in mesh_obj.data.vertices:
        out[mesh_obj.vertex_groups[v.groups[0].group].name].append(v.index)
    return out


def seg_faces(mesh_obj, seg):
    """Faces of one segment with the vertex indices remapped to the
    segment's own vertex list (0..n-1)."""
    idxs = SEG_V[(seg, id(mesh_obj.data))]
    pos = {v: n for n, v in enumerate(idxs)}
    vset = set(idxs)
    out = []
    for p in mesh_obj.data.polygons:
        if p.vertices[0] in vset:
            out.append(tuple(pos[v] for v in p.vertices))
    return out


def centroid(de, idxs):
    n = len(idxs)
    c = Vector((0.0, 0.0, 0.0))
    for i in idxs:
        c += de[i]
    return c / n


def knee_dev(arm, s, ankle):
    """(knee, deviation of the knee from the hip-ankle line)."""
    thigh = arm.pose.bones['thigh' + s]
    hip = Vector(thigh.head)
    knee = Vector(thigh.tail)
    a = ankle - hip
    t = max(0.0, min(1.0, (knee - hip).dot(a) / a.length_squared))
    return knee, knee - (hip + a * t)


def test_structure(seed, res, arm):
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    joints = res['joints']

    names = sorted(b.name for b in arm.data.bones)
    check(names == sorted(SEGMENTS + ["root"] + CONTROLS),
          f"{tag}: bones {names} != the 17 segments + root + controls")
    deform = sorted(b.name for b in arm.data.bones if b.use_deform)
    check(deform == sorted(SEGMENTS),
          f"{tag}: deform bones {deform} != the 17 segments")

    root = arm.data.bones['root']
    check((root.head_local - Vector((0, 0, 0))).length < 1e-9
          and abs(root.tail_local.z) < 1e-9,
          f"{tag}: root must lie on the ground at the origin")
    check(arm.data.bones['hips'].parent.name == 'root',
          f"{tag}: hips is not a child of root")
    for name, parent in PARENT.items():
        check(arm.data.bones[name].parent.name == parent,
              f"{tag}: {name} parent is "
              f"{arm.data.bones[name].parent.name}, expected {parent}")
    for name in CONTROLS:
        check(arm.data.bones[name].parent.name == 'root',
              f"{tag}: {name} is not a child of root")
    for name in SEGMENTS:
        j = Vector(joints[name])
        check((arm.data.bones[name].head_local - j).length < 1e-6,
              f"{tag}: {name} bone head is not on its joint")

    check(mesh_obj.parent is arm, f"{tag}: the mesh is not parented to Rig")
    mods = [m for m in mesh_obj.modifiers if m.type == 'ARMATURE']
    check(len(mods) == 1 and mods[0].object is arm,
          f"{tag}: the mesh has no armature modifier bound to Rig")

    rep = qa_rig.check_weights(mesh_obj, arm)
    check(rep['ok'], f"{tag}: check_weights issues: "
          + "; ".join(f"{i['code']}({i['count']})" for i in rep['issues']))


def test_rest(seed, res, arm):
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    rest = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    de = deformed(mesh_obj)
    err = max((a - b).length for a, b in zip(rest, de))
    check(err < 1e-4, f"{tag}: rest pose error {err * 1000:.3f} mm "
          "(limit 0.1 mm)")
    fe = fidelity_err(mesh_obj, arm, de)
    check(fe < 2e-4, f"{tag}: rest fidelity error {fe * 1000:.3f} mm")


def test_foot_targets(seed, res, arm):
    """Random reachable foot targets: the ankle lands on the control, the
    knee bends forward and never flips or wobbles along the way."""
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    joints = res['joints']
    rest = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    rng = random.Random(1000 + seed)
    for s in ('.L', '.R'):
        hip = Vector(joints['thigh' + s])
        ankle0 = Vector(joints['foot' + s])
        L = ((Vector(joints['shin' + s]) - hip).length
             + (ankle0 - Vector(joints['shin' + s])).length)
        fidx = SEG_V[('foot' + s, id(mesh_obj.data))]
        frest = [rest[i] for i in fidx]
        for k in range(8):
            # reachable foot-level targets: within 0.96 * L of the hip and
            # with the ankle between the floor and knee height
            for _ in range(60):
                z = rng.uniform(hip.z - 0.955 * L, hip.z - 0.40)
                rmax = math.sqrt(max(0.0, (0.96 * L) ** 2
                                     - (hip.z - z) ** 2))
                az = rng.uniform(0.0, 2.0 * math.pi)
                r = rng.uniform(0.03, rmax)
                tgt = Vector((hip.x + math.cos(az) * r,
                              hip.y + math.sin(az) * r, z))
                if (tgt - hip).length <= 0.96 * L:
                    break
            # walk the control from the rest ankle to the target in six
            # steps; every step must hold the ankle and the knee side
            devs = []
            ok_path = True
            for step in range(1, 7):
                p = ankle0.lerp(tgt, step / 6.0)
                move_bone_world(arm, 'ctrl_foot' + s, p - ankle0)
                de = deformed(mesh_obj)
                delta = p - ankle0
                err = max((de[i] - (frest[j] + delta)).length
                          for j, i in enumerate(fidx))
                if err >= 1e-3:
                    ok_path = False
                    check(False, f"{tag}: {s} target {k} step {step}: ankle "
                          f"error {err * 1000:.2f} mm (limit 1 mm)")
                    break
                ankle = Vector(arm.pose.bones['foot' + s].head)
                _kn, dev = knee_dev(arm, s, ankle)
                if dev.length > 0.005 and dev.y >= 0.0:
                    ok_path = False
                    check(False, f"{tag}: {s} target {k} step {step}: knee "
                          f"not forward (dev {tuple(round(v, 4) for v in dev)})")
                    break
                devs.append(dev)
            # no flip or sideways wobble: the deviation direction turns
            # smoothly along the path
            for a, b in zip(devs, devs[1:]):
                if a.length > 0.01 and b.length > 0.01:
                    cosang = a.normalized().dot(b.normalized())
                    if cosang < 0.5:
                        ok_path = False
                        check(False, f"{tag}: {s} target {k}: knee deviation "
                              f"turned by {math.degrees(math.acos(max(-1, min(1, cosang)))):.0f} "
                              "degrees along the path (flip or wobble)")
                        break
            reset_pose(arm)


def test_foot_rotation(seed, res, arm):
    """The foot turns exactly with the control."""
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    joints = res['joints']
    rest = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    rng = random.Random(2000 + seed)
    for s in ('.L', '.R'):
        ankle0 = Vector(joints['foot' + s])
        fidx = SEG_V[('foot' + s, id(mesh_obj.data))]
        frest = [rest[i] for i in fidx]
        ax = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1),
                     rng.uniform(-1, 1))).normalized()
        q = Matrix.Rotation(rng.uniform(0.3, 0.6), 4, ax).to_quaternion()
        pb = arm.pose.bones['ctrl_foot' + s]
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = q
        bpy.context.view_layer.update()
        # the foot must carry exactly the control's rotation change about
        # the ankle: D = Rot(ctrl posed) * Rot(ctrl rest)^-1
        cm = arm.matrix_world @ pb.matrix
        rm = arm.data.bones['ctrl_foot' + s].matrix_local
        D = (cm.to_3x3() @ rm.to_3x3().inverted()).to_4x4()
        de = deformed(mesh_obj)
        worst = 0.0
        moved = 0.0
        for j, i in enumerate(fidx):
            exp = ankle0 + D @ (frest[j] - ankle0)
            worst = max(worst, (de[i] - exp).length)
            moved = max(moved, (de[i] - rest[i]).length)
        check(worst < 5e-4, f"{tag}: {s} foot rotation error "
              f"{worst * 1000:.2f} mm (limit 0.5 mm)")
        check(moved > 5e-3, f"{tag}: {s} rotating the control did not move "
              "the foot")
        reset_pose(arm)


def test_hips_move(seed, res, arm):
    """Moving hips leaves both feet at their controls."""
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    joints = res['joints']
    rest = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    for delta in ((0.05, -0.03, -0.15), (0.0, 0.0, -0.18)):
        move_bone_world(arm, 'hips', delta)
        de = deformed(mesh_obj)
        hidx = SEG_V[('hips', id(mesh_obj.data))]
        err = 0.0
        for i in hidx:
            err = max(err, (de[i] - (rest[i] + Vector(delta))).length)
        check(err < 5e-4, f"{tag}: hips moved by {delta}: hips segment "
              f"error {err * 1000:.2f} mm (limit 0.5 mm)")
        ferr = 0.0
        for s in ('.L', '.R'):
            for i in SEG_V[('foot' + s, id(mesh_obj.data))]:
                ferr = max(ferr, (de[i] - rest[i]).length)
        check(ferr < 1e-3, f"{tag}: hips moved by {delta}: a foot left its "
              f"control by {ferr * 1000:.2f} mm (limit 1 mm)")
        for s in ('.L', '.R'):
            ankle = Vector(arm.pose.bones['foot' + s].head)
            _kn, dev = knee_dev(arm, s, ankle)
            if dev.length > 0.005:
                check(dev.y < 0.0, f"{tag}: hips moved by {delta}: {s} knee "
                      "not forward")
        reset_pose(arm)


def test_direct_rotations(seed, res, arm):
    """Arms, spine, neck and head are posed by rotating their bones."""
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    rest = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    # a positive X rotation swings the arm tails forward (-Y), both sides
    for name in ('upper_arm.L', 'upper_arm.R', 'forearm.L', 'forearm.R',
                 'hand.L', 'hand.R'):
        idx = SEG_V[(name, id(mesh_obj.data))]
        y0 = centroid(rest, idx).y
        rotate_bone(arm, name, (math.radians(40.0), 0.0, 0.0))
        de = deformed(mesh_obj)
        y1 = centroid(de, idx).y
        check(y1 < y0 - 0.002, f"{tag}: {name} X +40 degrees moved its tail "
              f"backward (centroid y {y0:.4f} -> {y1:.4f})")
        reset_pose(arm)
    # a positive X rotation leans spine, chest, neck and head forward
    for name in ('spine', 'chest', 'neck', 'head'):
        idx = SEG_V[(name, id(mesh_obj.data))]
        y0 = centroid(rest, idx).y
        rotate_bone(arm, name, (math.radians(35.0), 0.0, 0.0))
        de = deformed(mesh_obj)
        y1 = centroid(de, idx).y
        check(y1 < y0 - 0.002, f"{tag}: {name} X +35 degrees did not lean "
              f"forward (centroid y {y0:.4f} -> {y1:.4f})")
        reset_pose(arm)
    # a Y rotation turns the head left or right
    idx = [i for i in SEG_V[('head', id(mesh_obj.data))]
           if rest[i].y < -0.13 and 1.58 < rest[i].z < 1.75]
    check(len(idx) > 8, f"{tag}: no visor vertices found for the turn test")
    x0 = centroid(rest, idx).x
    rotate_bone(arm, 'head', (0.0, math.radians(35.0), 0.0))
    de = deformed(mesh_obj)
    xl = centroid(de, idx).x
    check(xl > x0 + 0.005, f"{tag}: head Y +35 did not turn left "
          f"(visor x {x0:.4f} -> {xl:.4f})")
    reset_pose(arm)
    rotate_bone(arm, 'head', (0.0, math.radians(-35.0), 0.0))
    de = deformed(mesh_obj)
    xr = centroid(de, idx).x
    check(xr < x0 - 0.005, f"{tag}: head Y -35 did not turn right "
          f"(visor x {x0:.4f} -> {xr:.4f})")
    reset_pose(arm)


def test_mirror(seed, res, arm):
    """A mirrored pose gives a mirror image of the deformed mesh."""
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    joints = res['joints']
    rng = random.Random(3000 + seed)
    # both feet step to mirrored, reachable targets first
    hip = Vector(joints['thigh.L'])
    ankle0 = Vector(joints['foot.L'])
    L = ((Vector(joints['shin.L']) - hip).length
         + (ankle0 - Vector(joints['shin.L'])).length)
    for _ in range(60):
        d = rng.uniform(0.5, 0.9) * L
        az = rng.uniform(0.0, 2.0 * math.pi)
        el = rng.uniform(-0.8, 0.8)
        off = Vector((math.cos(az) * math.cos(el) * d,
                      math.sin(az) * math.cos(el) * d,
                      math.sin(el) * d)) - (ankle0 - hip)
        if (ankle0 + off - hip).length <= 0.93 * L and (ankle0 + off).z >= 0.05:
            break
    move_bone_world(arm, 'ctrl_foot.L', off)
    move_bone_world(arm, 'ctrl_foot.R', (-off.x, off.y, off.z))
    qL = {}
    for name in SEGMENTS + ['ctrl_foot.L', 'ctrl_foot.R',
                            'ctrl_knee.L', 'ctrl_knee.R']:
        ax = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1),
                     rng.uniform(-1, 1)))
        if ax.length < 1e-6:
            ax = Vector((0.0, 0.0, 1.0))
        ax.normalize()
        q = Matrix.Rotation(rng.uniform(0.05, 0.6), 4, ax).to_quaternion()
        pb = arm.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        if name.endswith('.L'):
            pb.rotation_quaternion = q
            qL[name[:-2]] = q
        elif name.endswith('.R'):
            w, x, y, z = qL[name[:-2]]
            pb.rotation_quaternion = (w, x, -y, -z)
    bpy.context.view_layer.update()
    de = deformed(mesh_obj)
    for name in SEGMENTS:
        if not name.endswith('.L'):
            continue
        li = SEG_V[(name, id(mesh_obj.data))]
        ri = SEG_V[(name[:-2] + '.R', id(mesh_obj.data))]
        kd = KDTree(len(ri))
        for n, i in enumerate(ri):
            kd.insert(de[i], n)
        kd.balance()
        worst = 0.0
        for i in li:
            p = de[i]
            _loc, _n, dist = kd.find(Vector((-p.x, p.y, p.z)))
            worst = max(worst, dist)
        check(worst < 5e-4, f"{tag}: mirrored pose: {name} mirror error "
              f"{worst * 1000:.2f} mm (limit 0.5 mm)")
    reset_pose(arm)


def test_no_gaps(seed, res, arm):
    """Natural bends open no gap between a segment and its parent."""
    tag = f"seed {seed}"
    mesh_obj = res['mesh']
    rest = [mesh_obj.matrix_world @ v.co for v in mesh_obj.data.vertices]
    faces = {name: seg_faces(mesh_obj, name) for name in SEGMENTS}
    cases = [
        ("shoulder 90 forward",
         lambda: rotate_bone(arm, 'upper_arm.L', (math.radians(90), 0, 0))),
        ("elbow 90 forward",
         lambda: rotate_bone(arm, 'forearm.L', (math.radians(90), 0, 0))),
        ("head turn 35",
         lambda: rotate_bone(arm, 'head', (0, math.radians(35), 0))),
        ("chest twist 25",
         lambda: rotate_bone(arm, 'chest', (0, math.radians(25), 0))),
        ("crouch 18 cm",
         lambda: move_bone_world(arm, 'hips', (0.0, 0.0, -0.18))),
    ]
    for label, pose in cases:
        reset_pose(arm)
        pose()
        de = deformed(mesh_obj)
        moved = max((a - b).length for a, b in zip(rest, de))
        check(moved > 0.01, f"{tag}: {label}: the pose did not move the mesh")
        if label == "crouch 18 cm":
            hidx = SEG_V[('hips', id(mesh_obj.data))]
            err = max((de[i] - (rest[i] + Vector((0, 0, -0.18)))).length
                      for i in hidx)
            check(err < 5e-4, f"{tag}: crouch: hips did not drop 18 cm "
                  f"({err * 1000:.2f} mm off)")
            ferr = 0.0
            for s in ('.L', '.R'):
                for i in SEG_V[('foot' + s, id(mesh_obj.data))]:
                    ferr = max(ferr, (de[i] - rest[i]).length)
            check(ferr < 1e-3, f"{tag}: crouch: a foot left its control by "
                  f"{ferr * 1000:.2f} mm")
        # every segment must still meet its parent: the deformed surfaces
        # of parent and child intersect, so no gap can have opened
        trees = {}
        for name in SEGMENTS:
            trees[name] = BVHTree.FromPolygons(
                [tuple(de[i]) for i in SEG_V[(name, id(mesh_obj.data))]],
                faces[name], all_triangles=False)
        bad = []
        for child, parent in PARENT.items():
            if not trees[child].overlap(trees[parent]):
                bad.append(f"{child}-{parent}")
        check(not bad, f"{tag}: {label}: gap(s) open between {bad}")
    reset_pose(arm)


def test_scene_untouched():
    """build_rig never touches data it did not create."""
    reset()
    cube_mesh = bpy.data.meshes.new("keep_mesh")
    cube_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    cube_mesh.update()
    cube = bpy.data.objects.new("keep", cube_mesh)
    bpy.context.scene.collection.objects.link(cube)
    cam_data = bpy.data.cameras.new("keep_cam")
    cam = bpy.data.objects.new("camera", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    orphan = bpy.data.meshes.new("orphan")
    orphan.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    orphan.update()

    res = robot.build_robot(0)
    pre_objs = {ob.name: ob for ob in bpy.data.objects}
    pre_meshes = {m.name: m for m in bpy.data.meshes}
    arm = rigmod.build_rig(res)

    for name, ob in pre_objs.items():
        check(bpy.data.objects.get(name) is ob,
              f"scene: object {name!r} was touched by build_rig")
    for name, m in pre_meshes.items():
        check(bpy.data.meshes.get(name) is m,
              f"scene: mesh {name!r} was touched by build_rig")
    check(orphan.users == 0, f"scene: the unlinked mesh gained {orphan.users}"
          " user(s)")
    new_objs = [ob.name for ob in bpy.data.objects if ob.name not in pre_objs]
    check(new_objs == ["Rig"], f"scene: build_rig left {new_objs} besides Rig")
    check([a.name for a in bpy.data.armatures] == ["Rig"],
          f"scene: armatures {[a.name for a in bpy.data.armatures]}, "
          "expected only Rig")
    reset()


SEG_V = {}    # (segment, id(mesh data)) -> vertex indices, filled per seed

for seed in range(3):
    res, arm = build(seed)
    mesh_obj = res['mesh']
    SEG_V.clear()
    for name, idxs in seg_vertices(mesh_obj).items():
        SEG_V[(name, id(mesh_obj.data))] = idxs
    test_structure(seed, res, arm)
    test_rest(seed, res, arm)
    test_foot_targets(seed, res, arm)
    test_foot_rotation(seed, res, arm)
    test_hips_move(seed, res, arm)
    test_direct_rotations(seed, res, arm)
    test_mirror(seed, res, arm)
    test_no_gaps(seed, res, arm)
test_scene_untouched()

if FAILURES:
    print(f"{len(FAILURES)} failure(s)")
    sys.exit(1)
print("all rig checks passed")
sys.exit(0)