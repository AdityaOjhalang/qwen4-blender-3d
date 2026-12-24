"""Tests for studio/qa_rig.py.  Run with the blender-run wrapper; exit 0 = pass.

Builds small rigs and actions with one planted fault per code, good actions
for every kind (walk, idle with a moving body and still feet, a wave), and
checks the exact set of codes.  Also checked: the stats, the read-only
behaviour (frame and subframe, pose, the assigned action, selection, mode
and data blocks are the same afterwards), error handling, an unassigned
action on a moved and keyed rig, frame ranges that do not start at 1, and
the speed limit for a 15,000-vertex mesh over 60 frames.
"""

import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
from studio.qa_rig import check_weights, check_action
from studio.qa_rig import _snap_channels

FAILURES = []
PREFIX = "t_qr_"


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def codes_of(res):
    return {i['code']: i['count'] for i in res['issues']}


def expect(res, expected, label, obj=None):
    """Exact set of codes and counts, plus the issue structure."""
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
        check(iss['code'] not in seen, f"{label}: code repeated {iss['code']}")
        seen.add(iss['code'])
        check(isinstance(iss['count'], int) and iss['count'] > 0,
              f"{label}: bad count {iss['count']!r} for {iss['code']}")


STAT_KEYS = {'frames', 'duration', 'max_slide', 'min_height', 'loop_gap'}


def expect_stats(res, label, frames=None, duration=None, max_slide=None,
                 min_height=None, loop_gap_max=None):
    st = res['stats']
    check(set(st) == STAT_KEYS, f"{label}: stats keys {sorted(st)}")
    if frames is not None:
        check(st['frames'] == frames, f"{label}: frames {st['frames']}")
    if duration is not None:
        check(abs(st['duration'] - duration) < 1e-9,
              f"{label}: duration {st['duration']!r} != {duration!r}")
    if max_slide is not None:
        check(abs(st['max_slide'] - max_slide) < 1e-6,
              f"{label}: max_slide {st['max_slide']!r}")
    if min_height is not None:
        check(abs(st['min_height'] - min_height) < 1e-6,
              f"{label}: min_height {st['min_height']!r}")
    if loop_gap_max is not None:
        check(st['loop_gap'] <= loop_gap_max,
              f"{label}: loop_gap {st['loop_gap']!r} > {loop_gap_max!r}")


# ---------------------------------------------------------------- builders
def build_rig(name, bones):
    """bones: [(name, head, tail, deform)].  Returns the rig object."""
    arm = bpy.data.armatures.new(name + "_arm")
    rig = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(rig)
    vl = bpy.context.view_layer
    for o in vl.objects:
        o.select_set(False)
    rig.select_set(True)
    vl.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for (bn, head, tail, deform) in bones:
        eb = arm.edit_bones.new(bn)
        eb.head = head
        eb.tail = tail
        eb.use_deform = deform
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def build_mesh(name, verts, weights, rig=None):
    """verts: [(x,y,z)]; weights: per vertex a list of (group, weight).
    With a rig: an armature modifier and the vertex groups."""
    me = bpy.data.meshes.new(name + "_m")
    me.from_pydata(verts, [], [])
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    if rig is not None:
        mod = obj.modifiers.new("Armature", 'ARMATURE')
        mod.object = rig
        names = []
        for w in weights:
            for (g, _wt) in w:
                if g not in names:
                    names.append(g)
        for g in names:
            obj.vertex_groups.new(name=g)
        for i, w in enumerate(weights):
            for (g, wt) in w:
                obj.vertex_groups[g].add([i], wt, 'REPLACE')
    return obj


def build_action(name, channels):
    """channels: [(data_path, index, [(frame, value), ...], interpolation)].
    Returns a new action that is not assigned to anything."""
    act = bpy.data.actions.new(name)
    for (path, index, keys, interp) in channels:
        fc = act.fcurves.new(data_path=path, index=index)
        fcp = fc.keyframe_points
        fcp.add(len(keys))
        for k, (f, v) in enumerate(keys):
            fcp[k].co = (float(f), float(v))
            fcp[k].interpolation = interp
        fc.update()
    return act


def ploc(bone, axis):
    return (f'pose.bones["{bone}"].location', axis)


def prot(bone, axis):
    return (f'pose.bones["{bone}"].rotation_euler', axis)


def remove_obj(obj):
    bpy.data.objects.remove(obj, do_unlink=True)


def purge():
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.actions):
        for item in list(coll):
            if item.users == 0:
                coll.remove(item)


def clean_prefix():
    for o in list(bpy.data.objects):
        if o.name.startswith(PREFIX):
            bpy.data.objects.remove(o, do_unlink=True)
    purge()


# ================================================================ weights
print("== check_weights ==")
rig = build_rig("t_qr_w_rig", [
    ("bone", (0, 0, 0), (0, 0.2, 0), True),
    ("bone2", (0.3, 0, 0), (0.3, 0.2, 0), True),
    ("helper", (0.6, 0, 0), (0.6, 0.2, 0), False),
])

# clean: plain, split over two bones, extra non-deform weights alongside
obj = build_mesh("t_qr_w_clean", [
    (0.0, 0.0, 0.5), (0.1, 0.0, 0.6), (0.2, 0.0, 0.7), (0.3, 0.0, 0.8)],
    [[("bone", 1.0)],
     [("bone", 0.5), ("bone2", 0.5)],
     [("bone", 1.0), ("helper", 0.5)],
     [("bone", 0.5), ("bone2", 0.5), ("helper", 0.25)]],
    rig)
res = check_weights(obj, rig)
expect(res, {}, "weights clean", obj)
check(res['stats'] == {'vertices': 4, 'groups': 3, 'deform_groups': 2},
      f"weights clean stats {res['stats']}")
remove_obj(obj)

# unweighted: no weights, a group without a bone, an explicit zero, a
# non-deform bone group
obj = build_mesh("t_qr_w_unw", [
    (0.0, 0.0, 0.5), (0.1, 0.0, 0.6), (0.2, 0.0, 0.7),
    (0.3, 0.0, 0.8), (0.4, 0.0, 0.9), (0.5, 0.0, 1.0)],
    [[("bone", 1.0)],
     [],
     [("ctrl", 1.0)],
     [("bone", 0.0)],
     [("helper", 1.0)],
     [("bone", 1.0), ("ctrl", 0.5)]],
    rig)
res = check_weights(obj, rig)
expect(res, {'unweighted_vertex': 4}, "unweighted", obj)
remove_obj(obj)

# not normalised: 0.5, 0.6+0.6, 0.998 are bad; 1.0005 and 0.9995 are fine
obj = build_mesh("t_qr_w_norm", [
    (0.0, 0.0, 0.5), (0.1, 0.0, 0.6), (0.2, 0.0, 0.7),
    (0.3, 0.0, 0.8), (0.4, 0.0, 0.9), (0.5, 0.0, 1.0)],
    [[("bone", 1.0)],
     [("bone", 0.5)],
     [("bone", 0.6), ("bone2", 0.6)],
     [("bone", 1.0005)],
     [("bone", 0.9995)],
     [("bone", 0.998)]],
    rig)
res = check_weights(obj, rig)
expect(res, {'weights_not_normalised': 3}, "not normalised", obj)
remove_obj(obj)

# too many influences: 5 and 5 groups; 4 clean, 4 + a microweight clean
rig6 = build_rig("t_qr_w6_rig",
                 [(f"b{i}", (i * 0.3, 0, 0), (i * 0.3, 0.2, 0), True)
                  for i in range(6)])
obj = build_mesh("t_qr_w_inf", [
    (0.0, 0.0, 0.5), (0.1, 0.0, 0.6), (0.2, 0.0, 0.7), (0.3, 0.0, 0.8)],
    [[("b0", 0.25), ("b1", 0.25), ("b2", 0.25), ("b3", 0.25)],
     [("b0", 0.2)] * 1 + [("b1", 0.2), ("b2", 0.2), ("b3", 0.2), ("b4", 0.2)],
     [("b0", 0.25), ("b1", 0.25), ("b2", 0.25), ("b3", 0.25),
      ("b4", 1e-9)],
     [("b0", 0.5), ("b1", 0.3), ("b2", 0.1), ("b3", 0.05), ("b4", 0.05)]],
    rig6)
res = check_weights(obj, rig6)
expect(res, {'too_many_influences': 2}, "too many influences", obj)
check(res['stats']['deform_groups'] == 5, "inf: deform_groups")
remove_obj(obj)
remove_obj(rig6)

# no vertex groups at all
obj = build_mesh("t_qr_w_nog", [(0, 0, 0), (1, 0, 0), (2, 0, 0)], [], rig)
res = check_weights(obj, rig)
expect(res, {'unweighted_vertex': 3}, "no groups", obj)
remove_obj(obj)
remove_obj(rig)

# ================================================================ actions
WALK_BONES = [("root", (0, 0, 0), (0, 0.2, 0), True),
              ("foot.L", (0.1, 0, 0), (0.1, 0.2, 0), True),
              ("foot.R", (-0.1, 0, 0), (-0.1, 0.2, 0), True)]
WALK_VERTS = [(-0.15, -0.05, 0.8), (0.15, -0.05, 0.8),
              (0.15, 0.15, 1.2), (-0.15, 0.15, 1.2),
              (0.06, 0.0, 0.0), (0.14, 0.0, 0.0),
              (0.06, 0.12, 0.0), (0.14, 0.12, 0.05),
              (-0.06, 0.0, 0.0), (-0.14, 0.0, 0.0),
              (-0.06, 0.12, 0.0), (-0.14, 0.12, 0.05)]
WALK_WEIGHTS = ([[("root", 1.0)] for _ in range(4)]
                + [[("foot.L", 1.0)] for _ in range(4)]
                + [[("foot.R", 1.0)] for _ in range(4)])
STEP = 0.48 / 24.0          # 0.02 m per frame at 24 fps


def walk_action(name):
    keys_Ly = ([(f, STEP * (f - 1)) for f in range(1, 14)]
               + [(f, STEP * 12 - STEP * (f - 13)) for f in range(14, 26)])
    keys_Lz = ([(f, 0.0) for f in range(1, 14)]
               + [(f, 0.08 * math.sin(math.pi * (f - 13) / 12))
                  for f in range(14, 26)])
    keys_Ry = ([(f, STEP * 12 - STEP * (f - 1)) for f in range(1, 14)]
               + [(f, STEP * (f - 13)) for f in range(14, 26)])
    keys_Rz = ([(f, 0.06 * math.sin(math.pi * (f - 1) / 12))
                for f in range(1, 14)]
               + [(f, 0.0) for f in range(14, 26)])
    return build_action(name, [
        ploc("foot.L", 1) + (keys_Ly, 'LINEAR'),
        ploc("foot.L", 2) + (keys_Lz, 'LINEAR'),
        ploc("foot.R", 1) + (keys_Ry, 'LINEAR'),
        ploc("foot.R", 2) + (keys_Rz, 'LINEAR')])


print("== good action: walk ==")
rig = build_rig("t_qr_walk_rig", WALK_BONES)
obj = build_mesh("t_qr_walk_obj", WALK_VERTS, WALK_WEIGHTS, rig)
act = walk_action("t_qr_walk_act")
res = check_action(rig, obj, act, feet=["foot.L", "foot.R"], speed=0.48)
expect(res, {}, "walk", obj)
expect_stats(res, "walk", frames=25, duration=1.0, max_slide=0.0,
             min_height=0.0, loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

print("== good action: idle (moving body, still feet) ==")
rig = build_rig("t_qr_idle_rig", WALK_BONES)
obj = build_mesh("t_qr_idle_obj", WALK_VERTS, WALK_WEIGHTS, rig)
bob = [(f, 0.04 * math.sin(2 * math.pi * (f - 1) / 24))
       for f in range(1, 26)]
act = build_action("t_qr_idle_act", [ploc("root", 2) + (bob, 'LINEAR')])
res = check_action(rig, obj, act, feet=["foot.L", "foot.R"], speed=0.0)
expect(res, {}, "idle", obj)
expect_stats(res, "idle", frames=25, duration=1.0, max_slide=0.0,
             min_height=0.0, loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

print("== good action: wave (offset frame range) ==")
rig = build_rig("t_qr_wave_rig", [
    ("root", (0, 0, 0), (0, 0.2, 0), True),
    ("arm.L", (0.15, 0, 1.3), (0.4, 0, 1.3), True),
    ("foot.L", (0.1, 0, 0), (0.1, 0.2, 0), True),
    ("foot.R", (-0.1, 0, 0), (-0.1, 0.2, 0), True)])
rig.pose.bones["arm.L"].rotation_mode = 'XYZ'
verts = [(-0.1, 0, 1.0), (0.0, 0, 1.1), (0.1, 0, 1.0),
         (0.2, 0, 1.3), (0.3, 0, 1.3), (0.38, 0, 1.3),
         (0.06, 0, 0), (0.14, 0.12, 0),
         (-0.06, 0, 0), (-0.14, 0.12, 0)]
weights = ([[("root", 1.0)] for _ in range(3)]
           + [[("arm.L", 1.0)] for _ in range(3)]
           + [[("foot.L", 1.0)] for _ in range(2)]
           + [[("foot.R", 1.0)] for _ in range(2)])
obj = build_mesh("t_qr_wave_obj", verts, weights, rig)
wave = [(f, 0.35 * math.sin(2 * math.pi * (f - 10) / 24))
        for f in range(10, 35)]
act = build_action("t_qr_wave_act", [prot("arm.L", 0) + (wave, 'LINEAR')])
res = check_action(rig, obj, act, feet=["foot.L", "foot.R"], speed=0.0)
expect(res, {}, "wave", obj)
expect_stats(res, "wave", frames=25, duration=1.0, max_slide=0.0,
             min_height=0.0, loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

# ---------------------------------------------------------------- faults
print("== planted faults ==")

# no_motion: constant keys
rig = build_rig("t_qr_nm_rig", [("bone", (0, 0, 0), (0, 0.2, 0), True)])
obj = build_mesh("t_qr_nm_obj", [(0, 0, 0.2), (0.1, 0, 0.5), (0.2, 0, 0.9),
                                 (0, 0.1, 1.2), (0.1, 0.1, 0.3)],
                 [[("bone", 1.0)] for _ in range(5)], rig)
act = build_action("t_qr_nm_act",
                   [ploc("bone", 0) + ([(1, 0.0), (10, 0.0)], 'LINEAR')])
res = check_action(rig, obj, act)
expect(res, {'no_motion': 5}, "no motion", obj)
expect_stats(res, "no motion", frames=10, duration=9 / 24,
             min_height=0.2, loop_gap_max=0.0)

# empty action: a single frame, nothing moves
act_empty = bpy.data.actions.new("t_qr_empty_act")
res = check_action(rig, obj, act_empty)
expect(res, {'no_motion': 5}, "empty action", obj)
expect_stats(res, "empty action", frames=1, duration=0.0,
             loop_gap_max=0.0)
remove_obj(obj)
remove_obj(rig)

# loop_pop: the last frame is not the first (range does not start at 1)
rig = build_rig("t_qr_lp_rig", [("bone", (0, 0, 0), (0, 0.2, 0), True)])
obj = build_mesh("t_qr_lp_obj", [(0, 0, 0), (0.1, 0, 0.3), (0.2, 0, 0.6),
                                 (0, 0.1, 0.9), (0.1, 0.1, 0.2),
                                 (0.2, 0.1, 0.5)],
                 [[("bone", 1.0)] for _ in range(6)], rig)
act = build_action("t_qr_lp_act",
                   [ploc("bone", 1) + ([(10, 0.0), (22, 0.3)], 'LINEAR')])
res = check_action(rig, obj, act)
expect(res, {'loop_pop': 6}, "loop pop", obj)
check(abs(res['stats']['loop_gap'] - 0.3) < 1e-6,
      f"loop pop: gap {res['stats']['loop_gap']!r}")
expect_stats(res, "loop pop", frames=13, duration=0.5, loop_gap_max=1.0)
remove_obj(obj)
remove_obj(rig)

# loop_speed_jump: a parabola whose velocity ramps across the loop point
rig = build_rig("t_qr_lj_rig", [("bone", (0, 0, 0), (0, 0.2, 0), True)])
obj = build_mesh("t_qr_lj_obj",
                 [(0.0, 0.0, 0.1), (0.1, 0.0, 0.3), (0.2, 0.0, 0.5),
                  (0.0, 0.1, 0.7), (0.1, 0.1, 0.9), (0.2, 0.1, 0.2),
                  (0.0, 0.2, 0.4), (0.1, 0.2, 0.6)],
                 [[("bone", 1.0)] for _ in range(8)], rig)
A = 0.01
RAMP = 0.02 / 23.0
parab = [(f, A * (f - 1) - RAMP * (f - 1) * (f - 2) / 2.0)
         for f in range(1, 26)]
act = build_action("t_qr_lj_act", [ploc("bone", 2) + (parab, 'LINEAR')])
res = check_action(rig, obj, act)
expect(res, {'loop_speed_jump': 8}, "loop speed jump", obj)
expect_stats(res, "loop speed jump", frames=25, duration=1.0,
             loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

# foot_sink: two vertices 5 mm below ground, three within the 2 mm slack
rig = build_rig("t_qr_fs_rig", WALK_BONES)
verts = [(-0.15, 0, 1.0), (0.0, 0, 1.1), (0.15, 0, 1.0),
         (0.06, 0, -0.005), (0.14, 0.1, -0.005),
         (-0.06, 0, -0.001), (-0.14, 0, -0.0019), (-0.06, 0.1, -0.0015)]
weights = ([[("root", 1.0)] for _ in range(3)]
           + [[("foot.L", 1.0)] for _ in range(2)]
           + [[("foot.R", 1.0)] for _ in range(3)])
obj = build_mesh("t_qr_fs_obj", verts, weights, rig)
bob = [(f, 0.03 * math.sin(2 * math.pi * (f - 1) / 24))
       for f in range(1, 26)]
act = build_action("t_qr_fs_act", [ploc("root", 2) + (bob, 'LINEAR')])
res = check_action(rig, obj, act, feet=["foot.L", "foot.R"], speed=0.0)
expect(res, {'foot_sink': 2}, "foot sink", obj)
check(abs(res['stats']['min_height'] - (-0.005)) < 1e-9,
      f"foot sink: min_height {res['stats']['min_height']!r}")
expect_stats(res, "foot sink", frames=25, duration=1.0, loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

# foot_slide: the planted foot moves at half the walk speed
rig = build_rig("t_qr_fsl_rig", [
    ("root", (0, 0, 0), (0, 0.2, 0), True),
    ("foot.L", (0.1, 0, 0), (0.1, 0.2, 0), True)])
verts = [(-0.15, 0, 1.0), (0.0, 0, 1.1), (0.15, 0, 1.0),
         (0.06, 0, 0), (0.14, 0, 0), (0.06, 0.12, 0), (0.14, 0.12, 0.05)]
weights = ([[("root", 1.0)] for _ in range(3)]
           + [[("foot.L", 1.0)] for _ in range(4)])
obj = build_mesh("t_qr_fsl_rig_obj", verts, weights, rig)
keys_Y = ([(f, 0.01 * (f - 1)) for f in range(1, 14)]
          + [(f, 0.12 - 0.01 * (f - 13)) for f in range(14, 26)])
keys_Z = ([(f, 0.0) for f in range(1, 14)]
          + [(f, 0.06 * math.sin(math.pi * (f - 13) / 12))
             for f in range(14, 26)])
act = build_action("t_qr_fsl_act", [
    ploc("foot.L", 1) + (keys_Y, 'LINEAR'),
    ploc("foot.L", 2) + (keys_Z, 'LINEAR')])
res = check_action(rig, obj, act, feet=["foot.L"], speed=0.48)
expect(res, {'foot_slide': 12}, "foot slide", obj)
check(abs(res['stats']['max_slide'] - 0.01) < 1e-6,
      f"foot slide: max_slide {res['stats']['max_slide']!r}")
expect_stats(res, "foot slide", frames=25, duration=1.0, min_height=0.0,
             loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

# a mesh without an armature modifier never deforms: no_motion
rig = build_rig("t_qr_nom_rig", [("bone", (0, 0, 0), (0, 0.2, 0), True)])
obj = build_mesh("t_qr_nom_obj", [(0, 0, 0), (0.1, 0, 0), (0.2, 0, 0)],
                 [], None)
act = build_action("t_qr_nom_act",
                   [ploc("bone", 0) + ([(1, 0.0), (10, 0.3)], 'LINEAR')])
res = check_action(rig, obj, act)
expect(res, {'no_motion': 3}, "no modifier", obj)
remove_obj(obj)
remove_obj(rig)

# ============================================================ read-only
print("== read-only ==")
rig = build_rig("t_qr_ro_rig", [
    ("root", (0, 0, 0), (0, 0.2, 0), True),
    ("foot.L", (0.1, 0, 0), (0.1, 0.2, 0), True)])
obj = build_mesh("t_qr_ro_obj", [(-0.1, 0, 0.8), (0.1, 0, 0.9),
                                 (0.06, 0, 0), (0.14, 0.1, 0)],
                 [[("root", 1.0)] for _ in range(2)]
                 + [[("foot.L", 1.0)] for _ in range(2)], rig)
assigned = build_action("t_qr_ro_assigned", [
    ploc("root", 2) + ([(1, 0.0), (10, 0.1), (20, 0.0)], 'BEZIER')])
rig.animation_data_create().action = assigned
rig.location = (2.0, 3.0, 0.5)          # the rig object is moved
rig.pose.bones["foot.L"].location = (0.01, 0.02, 0.03)   # manual pose
other = build_action("t_qr_ro_other", [
    ploc("root", 0) + ([(1, 0.0), (12, 0.2), (24, 0.0)], 'LINEAR')])

scene = bpy.context.scene
vl = bpy.context.view_layer
scene.frame_set(7)
scene.frame_subframe = 0.25
for o in vl.objects:
    o.select_set(False)
rig.select_set(True)
obj.select_set(True)
vl.objects.active = rig
bpy.ops.object.mode_set(mode='POSE')


def snapshot():
    ad = rig.animation_data
    return (scene.frame_current, scene.frame_subframe,
            tuple(sorted(o.name for o in vl.objects if o.select_get())),
            vl.objects.active.name if vl.objects.active else None,
            bpy.context.mode,
            ad.action.name if ad and ad.action else None,
            ad.action_slot.identifier if ad and ad.action_slot else None,
            _snap_channels(rig),
            tuple((pb.name, _snap_channels(pb)) for pb in rig.pose.bones),
            tuple((v.co.x, v.co.y, v.co.z) for v in obj.data.vertices),
            len(bpy.data.objects), len(bpy.data.meshes),
            len(bpy.data.armatures), len(bpy.data.actions))


before = snapshot()
res1 = check_action(rig, obj, other, feet=["foot.L"], speed=0.0)
res2 = check_weights(obj, rig)
after = snapshot()
check(before == after, f"read-only changed state:\n  {before}\n  {after}")
check(res1['ok'] and not res1['issues'],
      f"read-only run should be clean, got {codes_of(res1)}")
check(res2['ok'], f"read-only weights should be clean, got {codes_of(res2)}")
bpy.ops.object.mode_set(mode='OBJECT')

# a rig without any animation data stays without any
rig2 = build_rig("t_qr_ro2_rig", WALK_BONES)
obj2 = build_mesh("t_qr_ro2_obj", WALK_VERTS, WALK_WEIGHTS, rig2)
rig2.pose.bones["foot.L"].location = (0.5, 0.0, 0.0)
check(rig2.animation_data is None, "rig2 should start without animation data")
act = walk_action("t_qr_ro2_act")
res = check_action(rig2, obj2, act, feet=["foot.L", "foot.R"], speed=0.48)
check(res['ok'], f"rig2 run should be clean, got {codes_of(res)}")
check(rig2.animation_data is None,
      "animation_data must be None again afterwards")
check(tuple(rig2.pose.bones["foot.L"].location) == (0.5, 0.0, 0.0),
      "manual pose must survive")
remove_obj(obj2)
remove_obj(rig2)
remove_obj(rig)
remove_obj(obj)
clean_prefix()

# ---------------------------------------------------------------- errors
print("== errors ==")
rig = build_rig("t_qr_err_rig", [
    ("bone", (0, 0, 0), (0, 0.2, 0), True),
    ("helper", (0.6, 0, 0), (0.6, 0.2, 0), False)])
obj = build_mesh("t_qr_err_obj", [(0, 0, 0), (0.1, 0, 0)],
                 [[("bone", 1.0)] for _ in range(2)], rig)
empty = build_mesh("t_qr_err_empty", [], [], rig)
nonmesh = bpy.data.objects.new("t_qr_err_nonmesh", None)
bpy.context.scene.collection.objects.link(nonmesh)
act = build_action("t_qr_err_act",
                   [ploc("bone", 0) + ([(1, 0.0), (10, 0.0)], 'LINEAR')])


def want_value_error(fn, label):
    try:
        fn()
        check(False, f"{label}: no ValueError")
    except ValueError:
        pass
    except Exception as exc:  # noqa: BLE001
        check(False, f"{label}: {type(exc).__name__}, want ValueError")


want_value_error(lambda: check_weights(nonmesh, rig), "weights non-mesh")
want_value_error(lambda: check_weights(obj, nonmesh), "weights non-armature")
want_value_error(lambda: check_weights(obj, None), "weights rig None")
want_value_error(lambda: check_action(rig, nonmesh, act), "action non-mesh")
want_value_error(lambda: check_action(nonmesh, obj, act), "action non-arm")
want_value_error(lambda: check_action(rig, obj, None), "action None")
want_value_error(lambda: check_action(rig, obj, "nope"), "action str")
want_value_error(lambda: check_action(rig, empty, act), "empty mesh")
want_value_error(lambda: check_action(rig, obj, act, feet=["nope"]),
                 "unknown foot bone")
want_value_error(lambda: check_action(rig, obj, act, feet=["helper"]),
                 "non-deform foot bone")
remove_obj(obj)
remove_obj(empty)
remove_obj(nonmesh)
remove_obj(rig)
clean_prefix()

# ---------------------------------------------------------------- speed
print("== speed: 15,000 vertices, 60 frames ==")
N = 15000
verts = [(((i * 37) % 1000) / 100.0 - 5.0,
          ((i * 53) % 1000) / 100.0 - 5.0,
          (i * 17) % 300 / 100.0) for i in range(N)]
rig = build_rig("t_qr_sp_rig", [("bone", (0, 0, 0), (0, 0.2, 0), True)])
me = bpy.data.meshes.new("t_qr_sp_m")
me.from_pydata(verts, [], [])
obj = bpy.data.objects.new("t_qr_sp_obj", me)
bpy.context.scene.collection.objects.link(obj)
mod = obj.modifiers.new("Armature", 'ARMATURE')
mod.object = rig
vg = obj.vertex_groups.new(name="bone")
vg.add(range(N), 1.0, 'REPLACE')
keys_x = [(f, 0.3 * math.cos(2 * math.pi * (f - 1) / 60))
          for f in range(1, 62)]
keys_y = [(f, 0.3 * math.sin(2 * math.pi * (f - 1) / 60))
          for f in range(1, 62)]
act = build_action("t_qr_sp_act", [ploc("bone", 0) + (keys_x, 'LINEAR'),
                                   ploc("bone", 1) + (keys_y, 'LINEAR')])
t0 = time.time()
res = check_action(rig, obj, act)
dt = time.time() - t0
check(dt < 20.0, f"check_action took {dt:.2f}s, want < 20s")
print(f"  15,000 verts x 61 frames: {dt:.2f}s")
expect(res, {}, "speed mesh", obj)
expect_stats(res, "speed", frames=61, duration=2.5, max_slide=0.0,
             loop_gap_max=1e-9)
remove_obj(obj)
remove_obj(rig)

# ---------------------------------------------------------------- verdict
clean_prefix()
print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES")
    for m in FAILURES:
        print(" -", m)
    sys.exit(1)
print("all tests passed")
sys.exit(0)