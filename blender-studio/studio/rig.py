"""The robot skeleton (Blender 4.5: bpy, mathutils only).

``build_rig(robot)`` takes the dict returned by ``robot.build_robot(seed)``
(``{'mesh': obj, 'joints': {...}}``), creates the armature object ``Rig``,
binds the mesh to it (parent + armature modifier) and returns the armature
object.  It works for every seed and touches nothing else in the scene:
pre-existing objects, meshes and data blocks stay exactly as they were.

Bones
-----
``root`` lies on the ground at the world origin and does not deform;
``hips`` is its child.  One deforming bone per segment, named like the
segment, its head exactly on the segment's joint, with the hierarchy of
robot.py (spine-hips, chest-spine, neck-chest, head-neck,
upper_arm-chest, forearm-upper_arm, hand-forearm, thigh-hips, shin-thigh,
foot-shin).  No other bone deforms.

Controls (not deforming, children of ``root``): ``ctrl_foot.L`` and
``ctrl_foot.R`` whose head is the ankle and whose rest frame is the foot
bone's, plus a knee pole ``ctrl_knee.L`` and ``ctrl_knee.R`` ahead of and
above the hip, so the knee plane stays well defined for every foot-level
target.

Behaviour
---------
* In the rest pose the bound mesh stays exactly where it was (the IK chain
  reproduces the rest leg to within a fraction of a millimetre).
* ``shin.L``/``shin.R`` carry an IK constraint (chain length 2) that puts
  the ankle on the head of ``ctrl_foot.X``; ``foot.X`` copies the world
  rotation of ``ctrl_foot.X``, so the foot turns exactly with the control.
  The pole keeps the knee bending forward (-Y), never sideways.
* Moving ``hips`` leaves both feet at their controls.
* Bone frames follow one rule so poses mirror cleanly: every bone's local
  Z axis points to world -Y (the foot bone, which looks along -Y, uses
  world -Z instead), and left/right frames are exact mirror images, so a
  rotation quaternion (w, x, y, z) on the left gives the mirror image of
  (w, x, -y, -z) on the right.  With these frames a positive rotation
  about a bone's own X axis swings its tail towards -Y (arms swing
  forward, the spine leans forward) and the foot pitches toe-down.
"""

import math

import bpy
from mathutils import Vector, Matrix

__all__ = ["build_rig"]

# segment -> parent segment (root parented separately)
_PARENT = {
    'hips': None,
    'spine': 'hips', 'chest': 'spine', 'neck': 'chest', 'head': 'neck',
    'upper_arm.L': 'chest', 'forearm.L': 'upper_arm.L', 'hand.L': 'forearm.L',
    'thigh.L': 'hips', 'shin.L': 'thigh.L', 'foot.L': 'shin.L',
    'upper_arm.R': 'chest', 'forearm.R': 'upper_arm.R', 'hand.R': 'forearm.R',
    'thigh.R': 'hips', 'shin.R': 'thigh.R', 'foot.R': 'shin.R',
}
_SEGMENTS = list(_PARENT)
_POLE_AHEAD = 0.60     # metres the knee pole sits in front of the knee
_POLE_RISE = 0.22      # ... and above the hip: from there the pole
                       # direction stays well away from every direction a
                       # leg can point at a foot-level target, so the knee
                       # plane is always well defined
_POLE_TAIL = 0.15      # length of the pole bone
_ROOT_TAIL = 0.25      # length of the root bone


def _unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def _tails(joints):
    """Tail point of every segment bone (the head is the joint)."""
    t = {}
    t['hips'] = joints['spine']
    t['spine'] = joints['chest']
    t['chest'] = joints['neck']
    t['neck'] = joints['head']
    h = joints['head']
    t['head'] = (h[0], h[1], h[2] + 0.20)
    for s in ('.L', '.R'):
        sx = 1.0 if s == '.L' else -1.0
        sh = joints['upper_arm' + s]
        el = joints['forearm' + s]
        wr = joints['hand' + s]
        t['upper_arm' + s] = el
        t['forearm' + s] = wr
        d = _unit(_sub(wr, el))
        # the hand bone follows the fingers: down and a little forward
        t['hand' + s] = (wr[0] + d[0] * 0.08, wr[1] + d[1] * 0.08 - 0.008,
                         wr[2] + d[2] * 0.08)
        hip = joints['thigh' + s]
        kn = joints['shin' + s]
        an = joints['foot' + s]
        t['thigh' + s] = kn
        t['shin' + s] = an
        t['foot' + s] = (an[0], an[1] - 0.17, an[2])
    return t


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _apply_roll(bone, z_hint):
    """Set ``bone``'s roll so its local Z axis points at ``z_hint``; the
    roll-0 axes must already be readable in ``bone.matrix``."""
    m = bone.matrix
    y = Vector(m.col[1][:3]).normalized()      # along the bone
    z0 = Vector(m.col[2][:3]).normalized()     # roll-0 local Z
    zh = Vector(z_hint)
    zh = zh - y * zh.dot(y)
    if zh.length < 1e-9:
        return
    zh.normalize()
    ang = math.atan2(y.cross(z0).dot(zh), z0.dot(zh))
    bone.roll = bone.roll + ang


def build_rig(robot):
    """Build and bind the skeleton of ``robot`` (the dict from
    ``robot.build_robot``); see the module docstring.  Returns the armature
    object ``Rig``.  Data that was already in the file is never touched."""
    pre_objs = set(bpy.data.objects)
    pre_meshes = set(bpy.data.meshes)
    pre_arms = set(bpy.data.armatures)
    mesh_obj = robot['mesh']
    joints = robot['joints']
    try:
        arm_data = bpy.data.armatures.new("Rig")
        rig = bpy.data.objects.new("Rig", arm_data)
        bpy.context.scene.collection.objects.link(rig)
        rig.show_in_front = True

        tails = _tails(joints)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')

        # root on the ground, pointing +Y; everything hangs from it
        b = arm_data.edit_bones.new("root")
        b.head = (0.0, 0.0, 0.0)
        b.tail = (0.0, _ROOT_TAIL, 0.0)
        b.use_deform = False
        for name in _SEGMENTS:
            b = arm_data.edit_bones.new(name)
            b.head = joints[name]
            b.tail = tails[name]
            parent = _PARENT[name]
            if parent is not None:
                b.parent = arm_data.edit_bones[parent]
                b.use_connect = False
            else:
                b.parent = arm_data.edit_bones['root']
        # controls: the foot control's head is the ankle and its rest
        # frame is exactly the foot bone's (so copying its world rotation
        # turns the foot exactly with the control); the knee pole sits
        # straight in front of the knee
        for s in ('.L', '.R'):
            an = joints['foot' + s]
            b = arm_data.edit_bones.new("ctrl_foot" + s)
            b.head = an
            b.tail = tails['foot' + s]
            b.parent = arm_data.edit_bones['root']
            b.use_deform = False
            kn = joints['shin' + s]
            hp = joints['thigh' + s]
            b = arm_data.edit_bones.new("ctrl_knee" + s)
            b.head = (kn[0], kn[1] - _POLE_AHEAD, hp[2] + _POLE_RISE)
            b.tail = (kn[0], kn[1] - _POLE_AHEAD,
                      hp[2] + _POLE_RISE + _POLE_TAIL)
            b.parent = arm_data.edit_bones['root']
            b.use_deform = False

        # roll pass: read the roll-0 frames (they refresh only after a
        # depsgraph evaluation), then set every roll
        bpy.context.view_layer.update()
        for name in _SEGMENTS + ['ctrl_foot.L', 'ctrl_foot.R']:
            b = arm_data.edit_bones[name]
            if name.startswith(('foot', 'ctrl_foot')):
                _apply_roll(b, (0.0, 0.0, -1.0))   # looks along -Y
            else:
                _apply_roll(b, (0.0, -1.0, 0.0))
        bpy.context.view_layer.update()

        bpy.ops.object.mode_set(mode='OBJECT')

        # leg IK: the ankle (tail of the shin chain) follows the foot
        # control, the knee pole keeps the knee bending forward (-Y)
        for s in ('.L', '.R'):
            pb = rig.pose.bones['shin' + s]
            ik = pb.constraints.new('IK')
            ik.target = rig
            ik.subtarget = 'ctrl_foot' + s
            ik.pole_target = rig
            ik.pole_subtarget = 'ctrl_knee' + s
            ik.chain_count = 2
            ik.use_stretch = False
            _calibrate_pole(rig, joints, ik, s)
            fb = rig.pose.bones['foot' + s]
            cr = fb.constraints.new('COPY_ROTATION')
            cr.target = rig
            cr.subtarget = 'ctrl_foot' + s
            cr.owner_space = 'WORLD'
            cr.target_space = 'WORLD'

        # bind the mesh: parent (keeping its world placement) and an
        # armature modifier; the vertex groups already name the bones
        mesh_obj.parent = rig
        mesh_obj.matrix_parent_inverse = Matrix.Identity(4)
        mod = mesh_obj.modifiers.new("Armature", 'ARMATURE')
        mod.object = rig
        mod.use_vertex_groups = True
        bpy.context.view_layer.update()
    except BaseException:
        for ob in list(bpy.data.objects):
            if ob not in pre_objs:
                bpy.data.objects.remove(ob, do_unlink=True)
        for m in list(bpy.data.meshes):
            if m not in pre_meshes:
                bpy.data.meshes.remove(m)
        for a in list(bpy.data.armatures):
            if a not in pre_arms:
                bpy.data.armatures.remove(a)
        raise
    return rig


def _calibrate_pole(rig, joints, ik, s):
    """Set the IK ``pole_angle`` so the solver reproduces the rest leg.

    The pole angle rotates the knee about the hip-ankle axis, but its zero
    depends on the bone frames, so it is measured instead of assumed: with
    the angle at zero the posed knee is read from the evaluated rig and
    the signed angle from it back to the rest knee (projected onto the
    plane perpendicular to the hip-ankle axis) becomes the pole angle."""
    hip = Vector(joints['thigh' + s])
    knee = Vector(joints['shin' + s])
    ankle = Vector(joints['foot' + s])
    ik.pole_angle = 0.0
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    re_val = rig.evaluated_get(dg)
    k0 = Vector(re_val.pose.bones['thigh' + s].tail)
    axis = (ankle - hip).normalized()
    vk = k0 - hip
    vk = vk - axis * vk.dot(axis)
    vr = knee - hip
    vr = vr - axis * vr.dot(axis)
    if vk.length < 1e-9:
        ik.pole_angle = 0.0
        return
    ik.pole_angle = math.atan2(axis.cross(vk).dot(vr), vk.dot(vr))