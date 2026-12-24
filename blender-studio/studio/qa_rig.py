"""Skin weight and animation checks for Blender 4.5 (bpy, mathutils only).

``check_weights(obj, rig)`` and ``check_action(rig, obj, action, feet=None,
speed=0.0, ground=0.0)`` inspect a rigged mesh and return the same kind of
dict as ``studio.qa.check_mesh``::

    {'ok': bool,
     'issues': [{'code': str, 'object': str, 'count': int, 'detail': str},
                ...],
     'stats': {...}}

``ok`` is True exactly when ``issues`` is empty, there is at most one issue
per code and ``count`` is the number of affected elements.  Both checks are
read-only: afterwards the current frame and subframe, the pose, the rig's
assigned action (which may be None), the selection, the mode and the data
blocks are exactly as before, and no data block is left behind.  The rig
and the mesh must be linked into the current scene.

``check_weights`` reads the weights from the mesh data; a vertex group
counts only when its name is the name of a deform bone of ``rig`` (groups
without a matching bone, and groups of bones that do not deform, are
ignored):

* ``unweighted_vertex``      vertices with no weight above 1e-6 on any
  such group (weights at or below that microweight count as no influence)
* ``weights_not_normalised`` vertices whose weights on deform bones do not
  sum to 1 within 0.001; vertices already counted as unweighted are not
  counted here
* ``too_many_influences``    vertices with more than 4 deform groups above
  the microweight

``check_action`` plays ``action`` on ``rig`` at every whole frame of the
action's frame range (at the scene's fps) and measures the really deformed
mesh ``obj`` in world space.  The last frame of the range is taken as the
same moment as the first (a loop).  Walks are in place: the rig stays and a
planted foot moves backwards towards +Y with ``speed`` metres per second
(the robot faces -Y).  Reported codes:

* ``no_motion``              nothing moves at all: the total displacement
  of every vertex stays within 1e-9 m over the whole range
* ``loop_pop``               the mesh at the last frame differs from the
  first frame by more than 1 mm at some vertex
* ``loop_speed_jump``        the change of velocity across the loop point
  is larger than 0.1 m/s and more than 3 times the largest change of
  velocity between neighbouring frames elsewhere in the action (of any
  vertex); never reported together with ``loop_pop``
* ``foot_sink``              (only with ``feet``) a vertex that belongs
  mainly (largest weight) to one of these bones is more than 2 mm below
  ``ground`` at some frame
* ``foot_slide``             (only with ``feet``) a foot counts as planted
  from one frame to the next when its lowest point is at or below
  ``ground + 5 mm`` at both frames; while planted its sole (the centroid
  of its vertices, which for a rigid foot equals the sole's motion) must
  move by exactly (0, +speed / fps) per frame, and an error above 3 mm in
  one frame is reported

``stats`` holds ``frames`` (samples), ``duration`` (seconds, last minus
first frame over fps), ``max_slide`` (largest sole error per frame in
metres, 0 without ``feet``), ``min_height`` (lowest world z ever measured)
and ``loop_gap`` (metres between the first and the last frame).

The action need not be assigned to the rig; it is assigned only for the
duration of the check and everything is restored afterwards.  Any
interpolation works (Blender itself evaluates the frames), frame ranges may
start anywhere, and the rig object may be moved or keyed.  The evaluated
mesh topology must not change across the action (weights cannot be mapped
onto a remeshed mesh).  Bad input raises ValueError.
"""

import math
from array import array

import bpy

__all__ = ["check_weights", "check_action"]

_W_EPS = 1e-6          # a weight above this counts as an influence
_NORM_TOL = 1e-3       # slack on the weight sum around 1
_MAX_INF = 4           # deform influences above this are too many
_STILL = 1e-9          # total displacement at or below this: no motion (m)
_LOOP_POP = 1e-3       # first/last frame difference above this: a pop (m)
_JUMP_MS = 0.1         # velocity change across the loop point (m/s)
_JUMP_RATIO = 3.0      # ... and above this factor of the interior maximum
_SINK = 2e-3           # foot vertex below ground - this is sunk (m)
_PLANT = 5e-3          # sole at or below ground + this: planted (m)
_SLIDE = 3e-3          # sole error above this in one frame: a slide (m)


def check_weights(obj, rig):
    """Inspect the skin weights of mesh ``obj`` against armature ``rig``;
    see the module docstring."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    if getattr(rig, "type", None) != 'ARMATURE':
        raise ValueError("rig must be an armature object")
    deform = {b.name for b in rig.data.bones if b.use_deform}
    groups = obj.vertex_groups
    deform_idx = {g.index for g in groups if g.name in deform}
    n_unweighted = n_bad_sum = n_many = 0
    nv = len(obj.data.vertices)
    for v in obj.data.vertices:
        total = 0.0
        n_inf = 0
        for el in v.groups:
            if el.group in deform_idx:
                total += el.weight
                if el.weight > _W_EPS:
                    n_inf += 1
        if n_inf == 0:
            n_unweighted += 1
        elif abs(total - 1.0) > _NORM_TOL:
            n_bad_sum += 1
        if n_inf > _MAX_INF:
            n_many += 1
    issues = []
    name = obj.name
    if n_unweighted:
        issues.append({'code': 'unweighted_vertex', 'object': name,
                       'count': n_unweighted,
                       'detail': f"{n_unweighted} vertex(ies) with no weight "
                                 f"above {_W_EPS:g} on a deform bone group"})
    if n_bad_sum:
        issues.append({'code': 'weights_not_normalised', 'object': name,
                       'count': n_bad_sum,
                       'detail': f"{n_bad_sum} vertex(ies) whose deform bone "
                                 f"weights do not sum to 1 within "
                                 f"{_NORM_TOL:g}"})
    if n_many:
        issues.append({'code': 'too_many_influences', 'object': name,
                       'count': n_many,
                       'detail': f"{n_many} vertex(ies) with more than "
                                 f"{_MAX_INF} deform bone influences"})
    return {'ok': not issues,
            'issues': issues,
            'stats': {'vertices': nv, 'groups': len(groups),
                      'deform_groups': len(deform_idx)}}


_CHANNEL_PROPS = ("location", "rotation_euler", "rotation_quaternion",
                  "scale", "delta_location", "delta_rotation_euler",
                  "delta_rotation_quaternion", "delta_scale")


def _snap_channels(o):
    """All transform channels of an object or pose bone as plain tuples
    (channels a pose bone does not have snap to an empty tuple)."""
    return tuple(tuple(getattr(o, p, ())) for p in _CHANNEL_PROPS)


def _restore_channels(o, snap):
    for p, v in zip(_CHANNEL_PROPS, snap):
        if v:
            setattr(o, p, v)


def check_action(rig, obj, action, feet=None, speed=0.0, ground=0.0):
    """Play ``action`` on ``rig`` and measure the deformed mesh ``obj`` in
    world space; see the module docstring."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    if getattr(rig, "type", None) != 'ARMATURE':
        raise ValueError("rig must be an armature object")
    if not isinstance(action, bpy.types.Action):
        raise ValueError("action must be a bpy.types.Action")
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    if not fps > 0.0:
        raise ValueError("the scene fps must be positive")
    speed = float(speed)
    ground = float(ground)
    n = len(obj.data.vertices)
    if n == 0:
        raise ValueError("obj mesh has no vertices")

    # whole frames of the action's range; the range may start anywhere
    fs, fe = action.frame_range
    f0 = int(math.ceil(fs - 1e-4))
    f1 = int(math.floor(fe + 1e-4))
    if f1 < f0:
        f1 = f0
    n_frames = f1 - f0 + 1

    # foot vertices: the largest weight is on one of the foot bones
    foot_order = []                    # [(bone name, [vertex indices])]
    if feet is not None:
        bones = rig.data.bones
        foot_names = []
        for nm in feet:
            b = bones.get(nm)
            if b is None:
                raise ValueError(f"foot bone {nm!r} is not a bone of the rig")
            if not b.use_deform:
                raise ValueError(f"foot bone {nm!r} does not deform")
            if nm not in foot_names:
                foot_names.append(nm)
        deform_idx = {g.index for g in obj.vertex_groups
                      if g.name in {b.name for b in bones if b.use_deform}}
        foot_groups = {g.index: g.name for g in obj.vertex_groups
                       if g.index in deform_idx and g.name in foot_names}
        buckets = {nm: [] for nm in foot_names}
        for v in obj.data.vertices:
            best_w = _W_EPS
            best_g = -1
            for el in v.groups:
                if el.group in deform_idx and el.weight > best_w:
                    best_w = el.weight
                    best_g = el.group
            nm = foot_groups.get(best_g)
            if nm is not None:
                buckets[nm].append(v.index)
        foot_order = [(nm, buckets[nm]) for nm in foot_names]

    # ---- state that must be exactly the same afterwards
    saved_frame = scene.frame_current
    saved_sub = scene.frame_subframe
    ad = rig.animation_data
    had_ad = ad is not None
    saved_action = ad.action if had_ad else None
    saved_slot = ad.action_slot if had_ad else None
    saved_rig = _snap_channels(rig)
    saved_pose = [(pb.name, _snap_channels(pb)) for pb in rig.pose.bones]

    # ---- measurement buffers (world space, flat x,y,z)
    buf_loc = array('f', [0.0]) * (3 * n)
    cur = array('d', [0.0]) * (3 * n)
    ref = array('d', [0.0]) * (3 * n)     # world positions at the first frame
    pp = array('d', [0.0]) * (3 * n)      # ... at the previous frame
    pp2 = array('d', [0.0]) * (3 * n)     # ... two frames back
    step_out = array('d', [0.0]) * (3 * n) if n_frames >= 2 else None
    step_in = None
    max_disp2 = 0.0       # largest squared displacement from the first frame
    max_last2 = 0.0       # ... at the last frame only (the loop gap)
    max_accel2 = 0.0      # largest squared interior velocity change
    min_height = math.inf
    n_pop = 0
    worst_sink = 0.0
    sink_set = set()
    foot_lowest = {nm: [] for nm, _ in foot_order}
    foot_cent = {nm: [] for nm, _ in foot_order}
    pop2 = _LOOP_POP * _LOOP_POP
    sink_z = ground - _SINK
    loc = buf_loc
    cw = cur
    rf = ref
    pv = pp
    p2 = pp2

    try:
        if not had_ad:
            ad = rig.animation_data_create()
        ad.action = action
        if ad.action_slot is None and len(action.slots) == 1:
            ad.action_slot = action.slots[0]
        for k in range(n_frames):
            scene.frame_set(f0 + k)
            dg = bpy.context.evaluated_depsgraph_get()
            oe = obj.evaluated_get(dg)
            tem = oe.to_mesh()
            try:
                if len(tem.vertices) != n:
                    raise ValueError(
                        "the evaluated mesh topology changes across the "
                        "action; the weights cannot be mapped onto it")
                tem.vertices.foreach_get("co", buf_loc)
                r0 = tuple(oe.matrix_world[0])
                r1 = tuple(oe.matrix_world[1])
                r2 = tuple(oe.matrix_world[2])
                m00, m01, m02, m03 = r0
                m10, m11, m12, m13 = r1
                m20, m21, m22, m23 = r2
                last = (k == n_frames - 1)
                have_prev = (k >= 1)
                have_acc = (k >= 2)
                for i in range(n):
                    j = 3 * i
                    x = loc[j]
                    y = loc[j + 1]
                    z = loc[j + 2]
                    wx = m00 * x + m01 * y + m02 * z + m03
                    wy = m10 * x + m11 * y + m12 * z + m13
                    wz = m20 * x + m21 * y + m22 * z + m23
                    cw[j] = wx
                    cw[j + 1] = wy
                    cw[j + 2] = wz
                    if wz < min_height:
                        min_height = wz
                    if have_prev:
                        dx = wx - rf[j]
                        dy = wy - rf[j + 1]
                        dz = wz - rf[j + 2]
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 > max_disp2:
                            max_disp2 = d2
                        if last:
                            if d2 > max_last2:
                                max_last2 = d2
                            if d2 > pop2:
                                n_pop += 1
                        if have_acc:
                            ax = wx - 2.0 * pv[j] + p2[j]
                            ay = wy - 2.0 * pv[j + 1] + p2[j + 1]
                            az = wz - 2.0 * pv[j + 2] + p2[j + 2]
                            a2 = ax * ax + ay * ay + az * az
                            if a2 > max_accel2:
                                max_accel2 = a2
                if k == 0:
                    rf[:] = cw
                elif k == 1:
                    for j in range(3 * n):
                        step_out[j] = cw[j] - rf[j]
                if last and n_frames >= 2:
                    step_in = array('d', [0.0]) * (3 * n)
                    for j in range(3 * n):
                        step_in[j] = cw[j] - pv[j]
                for nm, idxs in foot_order:
                    if not idxs:
                        foot_lowest[nm].append(math.inf)
                        foot_cent[nm].append((0.0, 0.0))
                        continue
                    lz = math.inf
                    sx = 0.0
                    sy = 0.0
                    for i in idxs:
                        j = 3 * i
                        z = cw[j + 2]
                        if z < lz:
                            lz = z
                        sx += cw[j]
                        sy += cw[j + 1]
                        if z < sink_z:
                            sink_set.add(i)
                            d = sink_z - z
                            if d > worst_sink:
                                worst_sink = d
                    m = len(idxs)
                    foot_lowest[nm].append(lz)
                    foot_cent[nm].append((sx / m, sy / m))
            finally:
                oe.to_mesh_clear()
            if k == 0:
                pv[:] = cw
            else:
                p2[:] = pv
                pv[:] = cw
    finally:
        if had_ad:
            ad.action = saved_action
            if (saved_action is not None and ad.action_slot is None
                    and saved_slot is not None):
                ad.action_slot = saved_slot
        else:
            rig.animation_data_clear()
        scene.frame_set(saved_frame)
        scene.frame_subframe = saved_sub
        _restore_channels(rig, saved_rig)
        for nm, snap in saved_pose:
            _restore_channels(rig.pose.bones[nm], snap)

    # ---- issues
    issues = []
    name = obj.name

    def issue(code, count, detail):
        issues.append({'code': code, 'object': name,
                       'count': int(count), 'detail': detail})

    if max_disp2 <= _STILL * _STILL:
        issue('no_motion', n,
              f"the deformed mesh does not move at all over {n_frames} "
              f"frame(s)")
    loop_gap = math.sqrt(max_last2)
    if n_pop:
        issue('loop_pop', n_pop,
              f"the mesh at the last frame differs from the first frame by "
              f"up to {loop_gap * 1000.0:.2f} mm at {n_pop} vertex(ies) "
              f"(limit {_LOOP_POP * 1000.0:g} mm)")
    elif step_out is not None:
        interior = math.sqrt(max_accel2)
        jump_n = 0
        max_jump = 0.0
        for i in range(n):
            j = 3 * i
            dx = step_out[j] - step_in[j]
            dy = step_out[j + 1] - step_in[j + 1]
            dz = step_out[j + 2] - step_in[j + 2]
            kink = math.sqrt(dx * dx + dy * dy + dz * dz)
            if kink > max_jump:
                max_jump = kink
            if kink * fps > _JUMP_MS and kink > _JUMP_RATIO * interior:
                jump_n += 1
        if jump_n:
            issue('loop_speed_jump', jump_n,
                  f"the change of velocity across the loop point reaches "
                  f"{max_jump * fps:.3f} m/s at {jump_n} vertex(ies) (limit "
                  f"{_JUMP_MS:g} m/s and {_JUMP_RATIO:g}x the largest "
                  f"interior change of {interior * fps:.3f} m/s)")
    max_slide = 0.0
    if foot_order:
        if sink_set:
            issue('foot_sink', len(sink_set),
                  f"{len(sink_set)} vertex(ies) of the foot bone(s) more "
                  f"than {_SINK * 1000.0:g} mm below ground at some frame "
                  f"(worst {worst_sink * 1000.0:.2f} mm)")
        step_y = speed / fps
        slide_n = 0
        for nm, _idxs in foot_order:
            lows = foot_lowest[nm]
            cents = foot_cent[nm]
            for k in range(n_frames - 1):
                if (lows[k] <= ground + _PLANT
                        and lows[k + 1] <= ground + _PLANT):
                    dx = cents[k + 1][0] - cents[k][0]
                    dy = cents[k + 1][1] - cents[k][1]
                    err = math.hypot(dx, dy - step_y)
                    if err > max_slide:
                        max_slide = err
                    if err > _SLIDE:
                        slide_n += 1
        if slide_n:
            issue('foot_slide', slide_n,
                  f"{slide_n} planted frame step(s) with a sole error above "
                  f"{_SLIDE * 1000.0:g} mm (worst {max_slide * 1000.0:.2f} "
                  f"mm per frame)")

    return {'ok': not issues,
            'issues': issues,
            'stats': {'frames': n_frames,
                      'duration': (f1 - f0) / fps,
                      'max_slide': max_slide,
                      'min_height': min_height,
                      'loop_gap': loop_gap}}