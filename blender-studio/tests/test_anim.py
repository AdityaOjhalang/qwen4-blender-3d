"""Tests for studio/anim.py.  Run with the blender-run wrapper; exit 0 = pass.

For every seed 0..5: builds the robot and the rig, makes the three actions
and checks every rule of the task on the deformed mesh -- the action
properties (name, fake user, loop range, speed, keys on every bone), the
rest pose afterwards, ``qa_rig.check_action`` for all three, the walk
numbers (every vertex that touches the ground moves exactly with the
ground, the heel-first landing and the toe-off, the swing clearance, one
foot always down, double support in every step, the knee bend, the hip
rise and fall, the arm swing against the legs, the chest against the
hips, a calm head), the real surface intersections between segments that
are not parent and child at every frame, the idle numbers (subtle motion,
feet still), the wave numbers (ends in the first pose of Idle, hand above
the shoulder, wave width, at least two waves, feet still), that nothing
sinks into the ground and that the unrelated parts keep a distance where
the vertex sampling can see it.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
from mathutils.bvhtree import BVHTree

from studio import robot, rig as rigmod, anim
from studio.qa_rig import check_action

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def check_range(value, lo, hi, msg):
    check(lo <= value <= hi, f"{msg}: {value:.5f} not in [{lo}, {hi}]")


GROUP_NAMES = ['hips', 'spine', 'chest', 'neck', 'head',
               'upper_arm.L', 'forearm.L', 'hand.L',
               'upper_arm.R', 'forearm.R', 'hand.R',
               'thigh.L', 'shin.L', 'foot.L',
               'thigh.R', 'shin.R', 'foot.R']

# segment pairs whose joint volume is shared by design (a bone and its
# child); every other pair of segments must not intersect at all
_PARENT_CHILD = {('hips', 'spine'), ('spine', 'chest'), ('chest', 'neck'),
                 ('neck', 'head'),
                 ('chest', 'upper_arm.L'), ('upper_arm.L', 'forearm.L'),
                 ('forearm.L', 'hand.L'),
                 ('chest', 'upper_arm.R'), ('upper_arm.R', 'forearm.R'),
                 ('forearm.R', 'hand.R'),
                 ('hips', 'thigh.L'), ('thigh.L', 'shin.L'),
                 ('shin.L', 'foot.L'),
                 ('hips', 'thigh.R'), ('thigh.R', 'shin.R'),
                 ('shin.R', 'foot.R')}

# part pairs that must not come closer than this (parent/child pairs are
# excluded: the rig joins the segments by design)
_CLEAR_PAIRS = [
    (('hand.L', 'hand.R'), ('hips', 'spine', 'chest', 'neck', 'head',
                            'thigh.L', 'thigh.R', 'shin.L', 'shin.R')),
    (('forearm.L', 'forearm.R'), ('chest', 'neck', 'head',
                                  'thigh.L', 'thigh.R')),
    (('upper_arm.L', 'upper_arm.R'), ('hips', 'thigh.L', 'thigh.R',
                                      'shin.L', 'shin.R')),
    (('foot.L',), ('foot.R',)),
]
_CLEAR_STEP = 8           # sample every 8th vertex of a group
_CLEAR_MIN = 0.004        # metres

_TOUCH = 0.0015           # a vertex below this height touches the ground
_SLIDE_LIM = 0.001        # a touching vertex may slip more than this (m)
_KNEE_MIN = 10.0          # the knee bends at least this much (degrees)


def group_lists(mesh):
    """{group name: [vertex indices]}."""
    idx = {}
    for g in mesh.vertex_groups:
        if g.name in GROUP_NAMES:
            idx[g.name] = [v.index for v in mesh.data.vertices
                           if any(el.group == g.index and el.weight > 0.5
                                  for el in v.groups)]
    return idx


def polygon_groups(mesh):
    """{group name: [polygon indices]}: a polygon belongs to the segment
    that holds the majority of its vertex weights (above 0.5)."""
    gset = {g.index: g.name for g in mesh.vertex_groups
            if g.name in GROUP_NAMES}
    polys = {nm: [] for nm in GROUP_NAMES}
    for p in mesh.data.polygons:
        tally = {}
        for vi in p.vertices:
            for el in mesh.data.vertices[vi].groups:
                nm = gset.get(el.group)
                if nm is not None and el.weight > 0.5:
                    tally[nm] = tally.get(nm, 0.0) + el.weight
        if tally:
            polys[max(tally, key=tally.get)].append(p.index)
    return polys


def knee_bend(rig, side):
    """The bend of the knee (0 = straight) from the posed bones."""
    th = rig.pose.bones['thigh' + side]
    sh = rig.pose.bones['shin' + side]
    v1 = th.tail - th.head
    v2 = sh.tail - th.tail
    c = v1.normalized().dot(-v2.normalized())
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def measure(rig, mesh, action, f0, n_frames, groups, polys, ht_frames=(),
            bvh_all=False):
    """Play ``action`` over its whole range and collect, on the deformed
    mesh: the largest motion from the first frame, the sinking, the foot
    travel, the per-frame foot lows and the positions of the vertices
    that touch the ground (below ``_TOUCH``), the hips and hand
    centroids, the yaw of hips and chest, the head rotation, the closest
    approach of unrelated parts, the knee bend, the heel/toe heights at
    ``ht_frames`` and, with ``bvh_all``, the real surface intersections
    (BVHTree overlap) between the segments that are not parent and child
    at every frame."""
    scene = bpy.context.scene
    ad = rig.animation_data_create()
    ad.action = action
    if ad.action_slot is None and len(action.slots) == 1:
        ad.action_slot = action.slots[0]
    n = len(mesh.data.vertices)
    m = {'disp': 0.0, 'foot_move': 0.0, 'sink': 0.0, 'foot_low': [],
         'foot_pts': [], 'foot_cy': [], 'hips_z': [], 'hips_x': [], 'hand_cy': [],
         'hand_cx': [], 'hand_maxz': [], 'head_rot': 0.0, 'hips_yaw': [],
         'chest_yaw': [], 'heel_toe': {}, 'clear': [], 'knee': 180.0,
         'hits': []}
    ref = None
    sub = {nm: groups[nm][::_CLEAR_STEP] for nm in GROUP_NAMES
           if nm in groups}
    ankle_y = {s: rig.data.bones['foot' + s].matrix_local.translation.y
               for s in ('.L', '.R')}
    heel = {s: [i for i in groups['foot' + s]
                if mesh.data.vertices[i].co.y - ankle_y[s] > 0.03]
            for s in ('.L', '.R')}
    toe = {s: [i for i in groups['foot' + s]
               if mesh.data.vertices[i].co.y - ankle_y[s] < -0.10]
           for s in ('.L', '.R')}
    clear_frames = set(range(0, n_frames + 1,
                             max(1, n_frames // 6)))
    foot_idx = {s: groups['foot' + s] for s in ('.L', '.R')}
    for k in range(n_frames + 1):
        f = f0 + k
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        oe = mesh.evaluated_get(dg)
        tem = oe.to_mesh()
        try:
            verts = [tuple(v.co) for v in tem.vertices]
            if ref is None:
                ref = verts
            disp = 0.0
            sink = 0.0
            for i in range(n):
                p = verts[i]
                r = ref[i]
                d2 = ((p[0] - r[0]) ** 2 + (p[1] - r[1]) ** 2
                      + (p[2] - r[2]) ** 2)
                if d2 > disp:
                    disp = d2
                if p[2] < -0.002 and -0.002 - p[2] > sink:
                    sink = -0.002 - p[2]
            if disp > m['disp']:
                m['disp'] = disp
            if sink > m['sink']:
                m['sink'] = sink
            lows = {}
            fpts = {}
            cys = {}
            for side in ('.L', '.R'):
                idx = foot_idx[side]
                lz = math.inf
                fm = 0.0
                cy = 0.0
                fp = {}
                for i in idx:
                    p = verts[i]
                    r = ref[i]
                    if p[2] < lz:
                        lz = p[2]
                    cy += p[1]
                    d2 = ((p[0] - r[0]) ** 2 + (p[1] - r[1]) ** 2
                          + (p[2] - r[2]) ** 2)
                    if d2 > fm:
                        fm = d2
                    if p[2] < _TOUCH:
                        fp[i] = p
                if fm > m['foot_move']:
                    m['foot_move'] = fm
                lows[side] = lz
                fpts[side] = fp
                cys[side] = cy / len(idx)
            m['foot_low'].append(lows)
            m['foot_pts'].append(fpts)
            m['foot_cy'].append(cys)
            hz = [verts[i][2] for i in groups['hips']]
            hx = [verts[i][0] for i in groups['hips']]
            m['hips_z'].append(sum(hz) / len(hz))
            m['hips_x'].append(sum(hx) / len(hx))
            for side in ('.L', '.R'):
                idx = groups['hand' + side]
                m['hand_cy'].append(sum(verts[i][1] for i in idx) / len(idx))
                m['hand_cx'].append(sum(verts[i][0] for i in idx) / len(idx))
                m['hand_maxz'].append(max(verts[i][2] for i in idx))
            m['hips_yaw'].append(rig.pose.bones['hips'].rotation_euler[1])
            m['chest_yaw'].append(rig.pose.bones['chest'].rotation_euler[1])
            m['head_rot'] = max(
                m['head_rot'],
                max(abs(a) for a in rig.pose.bones['head'].rotation_euler))
            m['knee'] = min(m['knee'], knee_bend(rig, '.L'),
                            knee_bend(rig, '.R'))
            if k in ht_frames:
                for side in ('.L', '.R'):
                    hz2 = min(verts[i][2] for i in heel[side])
                    tz = min(verts[i][2] for i in toe[side])
                    m['heel_toe'][(k, side)] = (hz2, tz)
            if k in clear_frames:
                worst = math.inf
                for (ga, gb) in _CLEAR_PAIRS:
                    for sa in ga:
                        ia = sub.get(sa)
                        if not ia:
                            continue
                        for sb in gb:
                            ib = sub.get(sb)
                            if not ib:
                                continue
                            for i in ia:
                                pi = verts[i]
                                for j in ib:
                                    pj = verts[j]
                                    d = math.sqrt((pi[0] - pj[0]) ** 2
                                                  + (pi[1] - pj[1]) ** 2
                                                  + (pi[2] - pj[2]) ** 2)
                                    if d < worst:
                                        worst = d
                m['clear'].append(worst)
            if bvh_all:
                trees = {}
                for nm in GROUP_NAMES:
                    if polys[nm]:
                        trees[nm] = BVHTree.FromPolygons(
                            verts, [tuple(tem.polygons[i].vertices)
                                    for i in polys[nm]])
                names = list(trees)
                for a in range(len(names)):
                    for b in range(a + 1, len(names)):
                        na, nb = names[a], names[b]
                        if ((na, nb) in _PARENT_CHILD
                                or (nb, na) in _PARENT_CHILD):
                            continue
                        ov = trees[na].overlap(trees[nb])
                        if ov:
                            m['hits'].append((k, na, nb, len(ov)))
        finally:
            oe.to_mesh_clear()
    ad.action = None
    return m


def mesh_at(rig, mesh, action, frame):
    """The deformed mesh vertices at one whole frame."""
    scene = bpy.context.scene
    ad = rig.animation_data_create()
    ad.action = action
    if ad.action_slot is None and len(action.slots) == 1:
        ad.action_slot = action.slots[0]
    scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    oe = mesh.evaluated_get(dg)
    tem = oe.to_mesh()
    out = [tuple(v.co) for v in tem.vertices]
    oe.to_mesh_clear()
    ad.action = None
    return out


def main():
    for seed in range(6):
        print(f"== seed {seed} ==")
        # the demo owns its scene: clear it first
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        for me in list(bpy.data.meshes):
            bpy.data.meshes.remove(me)
        res = robot.build_robot(seed)
        rig = rigmod.build_rig(res)
        mesh = res['mesh']

        pose0 = [(pb.name, tuple(pb.location), tuple(pb.rotation_euler),
                  tuple(pb.scale)) for pb in rig.pose.bones]
        acts = anim.make_actions(rig, mesh)
        check(set(acts) == {'Idle', 'Walk', 'Wave'},
              f"seed {seed}: action keys {sorted(acts)}")
        check(bpy.context.scene.render.fps == 30,
              f"seed {seed}: fps {bpy.context.scene.render.fps}")
        pose1 = [(pb.name, tuple(pb.location), tuple(pb.rotation_euler),
                  tuple(pb.scale)) for pb in rig.pose.bones]
        check(pose0 == pose1, f"seed {seed}: pose not restored")
        check(rig.animation_data is None
              or rig.animation_data.action is None,
              f"seed {seed}: an action is still assigned")
        groups = group_lists(mesh)
        polys = polygon_groups(mesh)

        idle_first = None
        for name in ('Idle', 'Walk', 'Wave'):
            act = acts[name]
            check(act.name == name, f"seed {seed}: action name {act.name}")
            check(act.use_fake_user, f"seed {seed}: {name} no fake user")
            check('speed' in act.keys(), f"seed {seed}: {name} no speed")
            fs, fe = act.frame_range
            check(float(fs) == 1.0, f"seed {seed}: {name} starts at {fs}")
            n = int(fe - fs)
            dur = n / 30.0
            if name == 'Idle':
                check_range(dur, 3.0, 6.0, f"seed {seed}: idle {dur}s")
                check(float(act['speed']) == 0.0,
                      f"seed {seed}: idle speed {act['speed']}")
            elif name == 'Walk':
                check_range(dur, 0.8, 1.3, f"seed {seed}: walk {dur}s")
                check_range(float(act['speed']), 0.7, 1.4,
                            f"seed {seed}: walk speed {act['speed']}")
            else:
                check_range(dur, 2.0, 4.5, f"seed {seed}: wave {dur}s")
                check(float(act['speed']) == 0.0,
                      f"seed {seed}: wave speed {act['speed']}")
            # every bone it needs is keyed in every action, so the pose is
            # the same whatever was played before
            for bone in anim._KEY_BONES:
                for suffix in ('.location', '.rotation_euler'):
                    path = f'pose.bones["{bone}"]{suffix}'
                    ok = all(act.fcurves.find(path, index=i) is not None
                             for i in range(3))
                    check(ok, f"seed {seed}: {name} missing keys {path}")

            # the hard rule
            r = check_action(rig, mesh, act, feet=['foot.L', 'foot.R'],
                             speed=act['speed'])
            codes = {i['code']: i['count'] for i in r['issues']}
            check(r['ok'], f"seed {seed}: {name} check_action {codes}")

            tag = f"seed {seed}: {name}"
            ht = (0, int(anim._STANCE * n)) if name == 'Walk' else ()
            m = measure(rig, mesh, act, int(fs), n, groups, polys, ht,
                        bvh_all=(name == 'Walk'))

            check(m['sink'] <= 1e-9, f"{tag}: sinks {m['sink']*1000:.1f}mm")
            check(m['disp'] > 1e-9, f"{tag}: no motion")
            if m['clear']:
                check(min(m['clear']) >= _CLEAR_MIN,
                      f"{tag}: parts closer than "
                      f"{min(m['clear'])*1000:.1f}mm")
            # no segment surface cuts into another at any frame
            if m['hits']:
                k, na, nb, cnt = m['hits'][0]
                check(False, f"{tag}: {na} intersects {nb} at frame "
                             f"{k} ({cnt} polygon pairs, "
                             f"{len(m['hits'])} frames affected)")

            if name == 'Idle':
                check(m['disp'] ** 0.5 <= 0.10,
                      f"{tag}: moves {m['disp']**0.5:.3f}m")
                check(m['foot_move'] ** 0.5 <= 0.0005,
                      f"{tag}: feet move "
                      f"{m['foot_move']**0.5*1000:.2f}mm")
                idle_first = mesh_at(rig, mesh, act, 1)
            if name == 'Walk':
                speed = float(act['speed'])
                lows = m['foot_low']
                fpts = m['foot_pts']
                # every vertex that touches the ground (below _TOUCH at
                # this frame and the next) moves exactly with the ground:
                # (0, +speed / fps) per frame, within _SLIDE_LIM
                step_y = speed / 30.0
                err = 0.0
                err_at = None
                for k in range(n):
                    for side in ('.L', '.R'):
                        a = fpts[k][side]
                        b = fpts[k + 1][side]
                        for i in a:
                            if i not in b:
                                continue
                            dy = b[i][1] - a[i][1]
                            e = abs(dy - step_y)
                            if e > err:
                                err = e
                                err_at = (k, side, i)
                check(err <= _SLIDE_LIM,
                      f"{tag}: touching vertex slips {err*1000:.2f}mm per "
                      f"frame at frame {err_at} (limit "
                      f"{_SLIDE_LIM*1000:.1f}mm)")
                # one foot always down; double support in every step
                check(all(min(lows[k]['.L'], lows[k]['.R']) <= 0.005
                          for k in range(n + 1)),
                      f"{tag}: a foot leaves the ground")
                both = [k for k in range(n + 1)
                        if lows[k]['.L'] <= 0.005 and lows[k]['.R']
                        <= 0.005]
                half = (n + 1) // 2
                check(any(k < half for k in both)
                      and any(k >= half for k in both),
                      f"{tag}: no double support in a step")
                # the swing foot rises at least 3 cm in the middle
                for side in ('.L', '.R'):
                    check(max(lows[k][side] for k in range(n + 1)) >= 0.03,
                          f"{tag}: {side} swing rise")
                # the knee never snaps straight
                check(m['knee'] >= _KNEE_MIN,
                      f"{tag}: knee bends only {m['knee']:.1f} deg")
                # heel first, then leave over the toe
                h0, t0 = m['heel_toe'][(0, '.L')]
                check(t0 - h0 >= 0.005,
                      f"{tag}: lands not heel first (toe {t0:.3f} vs "
                      f"heel {h0:.3f})")
                h1, t1 = m['heel_toe'][(ht[1], '.L')]
                check(h1 - t1 >= 0.005,
                      f"{tag}: leaves not over the toe (heel {h1:.3f} vs "
                      f"toe {t1:.3f})")
                # hips rise and fall 1..6 cm and shift a little
                rz = max(m['hips_z']) - min(m['hips_z'])
                check_range(rz, 0.01, 0.06, f"{tag}: hip rise {rz}")
                rx = max(m['hips_x']) - min(m['hips_x'])
                check(rx >= 0.015, f"{tag}: hip shift {rx}")
                # the arms swing against the legs: this hand reaches far
                # forward exactly when the far foot is far forward
                cys = m['foot_cy']
                for si, side in enumerate(('.L', '.R')):
                    other = '.R' if side == '.L' else '.L'
                    hy = [m['hand_cy'][k * 2 + si] for k in range(n + 1)]
                    fy = [cys[k][other] for k in range(n + 1)]
                    lo = min(range(n + 1), key=lambda k: hy[k])
                    fo = min(range(n + 1), key=lambda k: fy[k])
                    d = min(abs(lo - fo), (n + 1) - abs(lo - fo))
                    check(d <= 4, f"{tag}: arm {side} not against leg "
                                  f"{other} ({d} frames)")
                    span = max(hy) - min(hy)
                    check(span >= 0.12,
                          f"{tag}: arm {side} swings {span:.3f}m")
                # the chest turns against the hips; the head stays calm
                check(all(m['hips_yaw'][k] * m['chest_yaw'][k] <= 1e-9
                          for k in range(n + 1)),
                      f"{tag}: chest does not turn against hips")
                check(m['head_rot'] <= 1e-6, f"{tag}: head not calm")
            if name == 'Wave':
                check(m['foot_move'] ** 0.5 <= 0.0005,
                      f"{tag}: feet move "
                      f"{m['foot_move']**0.5*1000:.2f}mm")
                check(max(m['hand_maxz']) >= 1.55,
                      f"{tag}: hand not above the shoulder "
                      f"({max(m['hand_maxz']):.3f})")
                hx = m['hand_cx']
                span = max(hx[10:-10]) - min(hx[10:-10])
                check(span >= 0.12, f"{tag}: wave span {span:.3f}m")
                flips = sum(1 for k in range(11, n - 11)
                            if (hx[k + 1] - hx[k]) * (hx[k] - hx[k - 1])
                            < 0)
                check(flips >= 3, f"{tag}: only {flips} wave turns")
                check(m['head_rot'] >= 0.01, f"{tag}: head does not tilt")
                w1 = mesh_at(rig, mesh, act, 1)
                w2 = mesh_at(rig, mesh, act, int(fe))
                for w, tag2 in ((w1, 1), (w2, int(fe))):
                    d = max(math.dist(a, b) for a, b in zip(idle_first, w))
                    check(d <= 0.0001,
                          f"{tag}: frame {tag2} differs from the idle "
                          f"first pose by {d*1000:.3f}mm")

        # clean up the data this seed created
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        for me in list(bpy.data.meshes):
            bpy.data.meshes.remove(me)
        for a in list(bpy.data.actions):
            bpy.data.actions.remove(a)


main()
print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES")
    for msg in FAILURES:
        print(" -", msg)
    sys.exit(1)
print("all tests passed")
sys.exit(0)