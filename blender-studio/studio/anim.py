"""The robot's animations (Blender 4.5: bpy, mathutils only).

``make_actions(rig, mesh)`` takes the armature from ``rig.build_rig`` and its
bound mesh and creates three looping actions::

    {'Idle': action, 'Walk': action, 'Wave': action}

The scene runs at 30 fps (``make_actions`` sets it and leaves it).  Every
action has its name, a fake user, a frame range whose last frame is the same
moment as its first, a custom property ``speed`` in m/s (0.0 for Idle and
Wave) and keys for every bone it needs at every frame of the range, so it
plays the same whatever was played before.  Afterwards the rig is back in
its rest pose with no action assigned (the keyed bones keep XYZ rotation
mode, because their rotation keys are euler fcurves), and nothing else in
the file is touched.

The motion (``studio.rig`` frame rules: a positive rotation about a bone's
own X axis swings its tail towards -Y, the foot pitches toe-down; the feet
are driven by the ``ctrl_foot`` controls through the leg IK):

* ``Idle`` (4 s): a relaxed standing pose -- soft knees and elbows, slow
  breathing in the chest, a small weight shift, the head looks around.
  Subtle (no point travels more than 10 cm) and the feet never move.
* ``Walk`` (1 s, one cycle of two steps, in place, ``speed`` 1.0 m/s):
  the feet alternate half a cycle apart; a planted foot lands heel first
  and rolls over a flat sole to leave over the toe, turning about the
  point that touches, so every point that touches the ground moves
  exactly with it (+Y at ``speed``) and nothing slides; the swing foot
  clears the ground by about 5 cm in the middle of the swing; both feet
  are down for a short part of every step and one is always down.  The
  hips ride low with soft knees, rise and fall about 2.4 cm twice per
  cycle, shift and turn a little, the chest turns against the hips, the
  arms swing against the legs with bent elbows that follow and a little
  abduction so the hands never cut into the thighs, the head stays calm.
* ``Wave`` (3.5 s): starts and ends in exactly the first pose of Idle,
  raises the left arm so the hand is well above the shoulder, waves side
  to side more than 12 cm wide with a following wrist and a friendly tilt
  of head and body, and returns.  The feet never move.

Every frame the foot pitch is compensated against the real mesh: the heel
and toe contact points are measured from the sole, the ankle keeps the
turning point exactly on its target height (the ground while planted, the
swing clearance in the air -- never sinking, never floating) and turns
the ankle so the contact point travels exactly with the ground (the swing
follows a Hermite that leaves and arrives at the ground speed, so the
loop point has no velocity kink).  Works for every seed, because the foot
shape is measured from the mesh instead of assumed.
"""

import math

import bpy
from mathutils import Vector

__all__ = ["make_actions"]

FPS = 30

# ---- walk numbers (metres, seconds, frames) ------------------------------
_WALK_T = 30              # frames per cycle: two steps in 1 s
_WALK_SPEED = 1.0         # m/s the planted sole moves with
_STANCE = 0.58            # fraction of the cycle the foot is planted
    # (> 0.5 so both feet are down for a short part of every step)
_Y0 = _WALK_SPEED * _STANCE * _WALK_T / FPS / 2.0   # 0.29 m: the ankle
    # travels v * stance time per step, so it swings +/- about this
_HIP_BASE = -0.055        # hips ride low (soft knees, the stride needs it)
_HIP_BOB = 0.012          # hips rise and fall +- this: 2.4 cm per cycle,
    # twice per cycle, low at touchdown and push-off, high at mid-stance
_HIP_SHIFT = 0.012        # lateral weight shift amplitude
_HIP_YAW = math.radians(4.0)
_CHEST_YAW = math.radians(6.0)
_SPINE_LEAN = math.radians(3.0)
_ARM_SWING = math.radians(22.0)
_ARM_FRONT = 0.5          # step phase where this side's hand reaches
    # far forward: then this leg is at the back and the far one forward,
    # so the arms swing against the legs
_ARM_LEAD = 0.12          # the elbow bend peaks a little after the swing
_ABDUCT = math.radians(2.5)     # arms hang a little away from the body so
    # the hands never cut into the thighs
_ELBOW_BEND = math.radians(12.0)
# foot pitch over the planted phase s in [0, 1): heel first, roll over a
# flat sole, leave over the toe, turning about the point that touches
_HEEL_ANGLE = math.radians(-4.0)     # toe up at touchdown
_HEEL_END = 0.34                   # s where the sole is flat again
_TOE_START = 0.55                  # s where the toe-off begins
_TOE_ANGLE = math.radians(8.0)      # toe down at push-off
_SWING_LIFT = 0.050                  # sole clearance mid-swing (m)

# ---- idle numbers ---------------------------------------------------------
_IDLE_T = 120             # frames: 4 s, one relaxed cycle
_KNEE_SOFT = -0.014       # hips a little below rest: soft knees
_SHIFT_X = 0.010          # weight shift side to side
_HIPS_YAW = math.radians(1.5)
_SPINE_C = math.radians(-1.0)
_BREATH = 0.020           # chest scale breathing amplitude
_CHEST_PITCH = math.radians(0.6)
_NECK_YAW = math.radians(2.0)
_HEAD_YAW = math.radians(7.0)
_HEAD_NOD = math.radians(2.5)
_ELBOW_SOFT = math.radians(9.0)

# ---- wave numbers ----------------------------------------------------------
_WAVE_T = 105             # frames: 3.5 s
_WAVE_RAMP = 0.20         # in and out take the first and last 20 %
_RAISE_UPPER = math.radians(95.0)    # upper arm out and up
_RAISE_FORE = math.radians(60.0)     # elbow bent, forearm to the sky
_WAVE_SPAN = math.radians(26.0)      # forearm sweep, side to side
_WAVE_CYCLES = 3.0                    # waves inside the action
_WRIST_SWING = math.radians(16.0)    # the wrist follows the sweep
_WRIST_LAG = 0.9                      # ... a little late
_TILT = {'head': -8.0, 'neck': -3.0, 'chest': -4.0, 'spine': -2.0}

# every bone keyed in every action (the legs are posed through the IK and
# the root never moves, but the keys keep every pose deterministic
# whatever was played before)
_DEFORM_BONES = ['hips', 'spine', 'chest', 'neck', 'head',
                 'upper_arm.L', 'forearm.L', 'hand.L',
                 'thigh.L', 'shin.L', 'foot.L',
                 'upper_arm.R', 'forearm.R', 'hand.R',
                 'thigh.R', 'shin.R', 'foot.R']
_KEY_BONES = ['root'] + _DEFORM_BONES + ['ctrl_foot.L', 'ctrl_foot.R']


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _smooth(u):
    """Smoothstep 0..1 (clamped): zero slope at both ends."""
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _foot_data(mesh, side):
    """Measure one foot from the real mesh: the rest positions of every
    vertex whose largest weight is on ``foot<side>``, relative to the
    ankle, plus the ankle position.  Returns ``(rels, ankle)``."""
    rig = mesh.parent
    if rig is None or rig.type != 'ARMATURE':
        raise ValueError("the mesh must be bound to an armature")
    vg = mesh.vertex_groups.get('foot' + side)
    if vg is None:
        raise ValueError(f"mesh has no vertex group 'foot{side}'")
    gi = vg.index
    deform_names = {b.name for b in rig.data.bones if b.use_deform}
    deform = {g.index for g in mesh.vertex_groups if g.name in deform_names}
    rels = []
    for v in mesh.data.vertices:
        best_w = 1e-6
        best_g = -1
        for el in v.groups:
            if el.group in deform and el.weight > best_w:
                best_w = el.weight
                best_g = el.group
        if best_g == gi:
            rels.append(tuple(v.co))
    if not rels:
        raise ValueError(f"no vertex has its largest weight on foot{side}")
    a = rig.data.bones['foot' + side].matrix_local.translation
    ankle = (a.x, a.y, a.z)
    return ([(x - ankle[0], y - ankle[1], z - ankle[2])
             for (x, y, z) in rels], ankle)


def _rot_yz(q, th):
    """One foot point rotated by ``th`` about the X axis (positive
    toe-down): (y', z') = (y c - z s, y s + z c)."""
    c = math.cos(th)
    s = math.sin(th)
    return q[1] * c - q[2] * s, q[1] * s + q[2] * c


def _lowest_at(rels, th, rear):
    """The foot point with the lowest z when the foot is pitched by
    ``th``; of the ties the rearmost (``rear``) one wins.  This is the
    point the foot turns about at the start of the heel roll and at the
    start of the toe roll."""
    best = None
    for r in rels:
        z = _rot_yz(r, th)[1]
        if (best is None or z < best[0] - 1e-9
                or (abs(z - best[0]) < 1e-9
                    and ((rear and r[1] > best[1][1])
                         or (not rear and r[1] < best[1][1])))):
            best = (z, r)
    return best[1]


def _lowest_z(rels, th):
    """The lowest z of the foot when it is pitched by ``th`` about the
    ankle (rotation about world X, positive toe-down)."""
    lz = math.inf
    for r in rels:
        z = _rot_yz(r, th)[1]
        if z < lz:
            lz = z
    return lz


# --------------------------------------------------------------------------
# walking foot trajectories
# --------------------------------------------------------------------------
def _pitch(s):
    """Foot pitch over the planted phase s in [0, 1): heel first, flat
    sole, then leave over the toe."""
    if s < _HEEL_END:
        return _HEEL_ANGLE * (1.0 - _smooth(s / _HEEL_END))
    if s < _TOE_START:
        return 0.0
    return _TOE_ANGLE * _smooth((s - _TOE_START) / (1.0 - _TOE_START))


def _walk_data(rels, ankle):
    """The per-side numbers the foot trajectory needs: the heel and toe
    contact points, the ankle y at touchdown and at toe-off, and the heel
    anchor y at touchdown.  The planted foot turns about its contact
    point, and that point travels exactly with the ground (+Y at
    ``speed``), so no point that touches ever slides."""
    h = _lowest_at(rels, _HEEL_ANGLE, True)
    t = _lowest_at(rels, _TOE_ANGLE, False)
    ay_td = -_Y0 + 0.005                       # ankle y at touchdown
    a0 = ay_td + _rot_yz(h, _HEEL_ANGLE)[0]    # heel anchor y at touchdown
    ay_to = (a0 + 2.0 * _Y0 - h[1] + t[1]
             - _rot_yz(t, _TOE_ANGLE)[0])      # ankle y at toe-off
    return (rels, ankle, h, t, a0, ay_td, ay_to)


def _walk_foot(phase, data):
    """Ankle position (x, y, z) and pitch of one foot at step ``phase``
    in [0, 1) (0 = touchdown).  Planted, the foot turns about the point
    that touches and that point moves exactly with the ground; in the
    air the sole follows a Hermite that leaves and arrives at the ground
    speed, so the loop point has no velocity kink."""
    rels, ankle, h, t, a0, ay_td, ay_to = data
    if phase < _STANCE:
        s = phase / _STANCE
        th = _pitch(s)
        if s < _HEEL_END:
            # turning about the heel: the heel stays on the ground and
            # travels with it
            ay = a0 + 2.0 * _Y0 * s - _rot_yz(h, th)[0]
            az = -_rot_yz(h, th)[1]
        elif s < _TOE_START:
            # flat sole: the whole foot travels with the ground
            ay = a0 + 2.0 * _Y0 * s - h[1]
            az = -h[2]
            th = 0.0
        else:
            # turning about the toe: the toe stays on the ground and
            # travels with it
            ay = (a0 + 2.0 * _Y0 * _TOE_START - h[1] + t[1]
                  + 2.0 * _Y0 * (s - _TOE_START) - _rot_yz(t, th)[0])
            az = -_rot_yz(t, th)[1]
        # never let any point of the sole sink into the ground
        lz = _lowest_z(rels, th) + az
        if lz < -0.0004:
            az += -0.0004 - lz
        return (ankle[0], ay, az), th
    u = (phase - _STANCE) / (1.0 - _STANCE)
    # the pitch eases from the toe-off angle to the heel-up touchdown
    th = _TOE_ANGLE + (_HEEL_ANGLE - _TOE_ANGLE) * _smooth(u)
    # the ankle y follows a Hermite from the toe-off to the touchdown
    # position that leaves and arrives at the ground speed
    m = (_WALK_SPEED / FPS) * ((1.0 - _STANCE) * _WALK_T)
    ay = ((2.0 * u ** 3 - 3.0 * u ** 2 + 1.0) * ay_to
          + (u ** 3 - 2.0 * u ** 2 + u) * m
          + (-2.0 * u ** 3 + 3.0 * u ** 2) * ay_td
          + (u ** 3 - u ** 2) * m)
    # the sole rises fast off the toe and clears ~5 cm mid-swing; the small
    # floor keeps the boundary frames out of the planted frames, where the
    # sole has to move exactly with the ground
    lift = max(_SWING_LIFT * math.sin(math.pi * u ** 0.7) ** 1.5, 0.006)
    az = lift - _lowest_z(rels, th)
    return (ankle[0], ay, az), th


def _walk_pose(frame, f0, data):
    """All pose channels of the walk at whole frame ``frame`` (``f0`` is
    the first frame of the action).  Locations are world deltas from the
    rest pose, rotations are local XYZ euler angles.  Returns
    {bone: (loc3, rot3)}."""
    t = (frame - f0) / FPS
    tau = (t % (_WALK_T / FPS)) / (_WALK_T / FPS)
    pose = {}

    # ---- the feet drive the IK legs through their controls; each foot
    #      steps once per cycle, the two feet half a cycle apart
    for side, off in (('.L', 0.0), ('.R', 0.5)):
        (ax, ay, az), th = _walk_foot((tau + off) % 1.0, data[side])
        ank = data[side][1]
        pose['ctrl_foot' + side] = ((0.0, ay - ank[1], az - ank[2]),
                                    (th, 0.0, 0.0))

    # ---- hips: soft knees; the bounce peaks at mid-stance of each leg
    #      (tau 0.31 and 0.81), the shift leans over the planted side and
    #      the turn follows the stride
    hip_z = _HIP_BASE - _HIP_BOB * math.cos(4.0 * math.pi * tau)
    hip_x = _HIP_SHIFT * math.cos(2.0 * math.pi * tau)
    yaw = _HIP_YAW * math.cos(2.0 * math.pi * tau - 0.55 * math.pi)
    pose['hips'] = ((hip_x, 0.0, hip_z), (0.0, yaw, 0.0))
    # the spine follows the hips a little and leans forward
    pose['spine'] = ((0.0, 0.0, 0.0),
                     (_SPINE_LEAN, 0.0, 0.5 * yaw))
    # the chest turns against the hips
    pose['chest'] = ((0.0, 0.0, 0.0),
                     (0.0, -_CHEST_YAW * math.cos(2.0 * math.pi * tau
                                                 - 0.55 * math.pi), 0.0))
    # the head stays calm
    pose['neck'] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    pose['head'] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    # ---- the arms swing against the legs; each arm reaches forward when
    #      its own leg is at the back, the elbow bend follows late
    for side, off in (('.L', 0.0), ('.R', 0.5)):
        p = (tau + off) % 1.0
        arm = _ARM_SWING * math.cos(2.0 * math.pi * (p - _ARM_FRONT))
        bend = _ELBOW_BEND * (0.5 + 0.5 * math.cos(
            2.0 * math.pi * (p - _ARM_FRONT - _ARM_LEAD)))
        follow = _ELBOW_BEND * 0.4 * (0.5 + 0.5 * math.cos(
            2.0 * math.pi * (p - _ARM_FRONT - 2.0 * _ARM_LEAD)))
        # a little abduction keeps the hands away from the thighs
        abd = _ABDUCT if side == '.L' else -_ABDUCT
        pose['upper_arm' + side] = ((0.0, 0.0, 0.0), (arm, 0.0, abd))
        pose['forearm' + side] = ((0.0, 0.0, 0.0), (bend, 0.0, 0.0))
        pose['hand' + side] = ((0.0, 0.0, 0.0), (follow, 0.0, 0.0))
    return pose


# --------------------------------------------------------------------------
# the relaxed standing pose shared by Idle and Wave
# --------------------------------------------------------------------------
def _idle_pose(frame, f0):
    """The Idle pose at whole frame ``frame``; locations are world deltas,
    rotations local XYZ.  At ``frame == f0`` this is the pose Wave starts
    and ends in."""
    w = 2.0 * math.pi * (frame - f0) / _IDLE_T     # one cycle per idle
    sw = math.sin(w)
    br = math.sin(w)                               # one breath per cycle
    pose = {}
    pose['hips'] = ((_SHIFT_X * sw, 0.0, _KNEE_SOFT),
                    (0.0, _HIPS_YAW * sw, 0.0))
    pose['spine'] = ((0.0, 0.0, 0.0), (0.0, _SPINE_C * sw, 0.0))
    pose['chest'] = ((0.0, 0.0, 0.0), (_CHEST_PITCH * br, 0.0, 0.0))
    pose['neck'] = ((0.0, 0.0, 0.0), (0.0, _NECK_YAW * math.sin(2.0 * w),
                                      0.0))
    pose['head'] = ((0.0, 0.0, 0.0),
                    (_HEAD_NOD * math.sin(2.0 * w + 0.7),
                     _HEAD_YAW * math.sin(2.0 * w), 0.0))
    for side in ('.L', '.R'):
        pose['upper_arm' + side] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        pose['forearm' + side] = ((0.0, 0.0, 0.0), (_ELBOW_SOFT, 0.0, 0.0))
        pose['hand' + side] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return pose


def _idle_scale(frame, f0):
    """Chest scale for the breathing: a slow swell in width and depth."""
    br = math.sin(2.0 * math.pi * (frame - f0) / _IDLE_T)
    return (1.0 + 0.6 * _BREATH * br, 1.0, 1.0 + _BREATH * br)


def _neutral_scale(_frame, _f0):
    return (1.0, 1.0, 1.0)


# --------------------------------------------------------------------------
# wave
# --------------------------------------------------------------------------
def _wave_envelope(tw):
    """0 at the ends of the action, 1 in the middle, smooth in and out."""
    if tw <= 0.0 or tw >= 1.0:
        return 0.0
    if tw < _WAVE_RAMP:
        return _smooth(tw / _WAVE_RAMP)
    if tw > 1.0 - _WAVE_RAMP:
        return _smooth((1.0 - tw) / _WAVE_RAMP)
    return 1.0


def _wave_pose(frame, f0, base):
    """The Wave pose at whole frame ``frame``: the first pose of Idle plus
    the raised, waving left arm and the friendly tilt, all wrapped in an
    envelope that is exactly zero at the two ends."""
    tw = (frame - f0) / _WAVE_T
    e = _wave_envelope(tw)
    sweep = (math.sin(2.0 * math.pi * _WAVE_CYCLES * tw)
             * math.sin(math.pi * tw) ** 0.5)
    wrist = (math.sin(2.0 * math.pi * _WAVE_CYCLES * tw - _WRIST_LAG)
             * math.sin(math.pi * tw) ** 0.5)
    pose = {nm: (tuple(loc), tuple(rot)) for nm, (loc, rot) in base.items()}
    if e == 0.0:
        return pose
    wave_rot = {
        'upper_arm.L': (0.0, 0.0, _RAISE_UPPER * e),
        'forearm.L': (0.0, 0.0, (_RAISE_FORE + _WAVE_SPAN * sweep) * e),
        'hand.L': (0.0, 0.0, _WRIST_SWING * wrist * e),
    }
    for nm, deg in _TILT.items():
        wave_rot[nm] = (0.0, 0.0, math.radians(deg) * e)
    for nm, drot in wave_rot.items():
        loc, rot = pose[nm]
        pose[nm] = (loc, (rot[0] + drot[0], rot[1] + drot[1],
                          rot[2] + drot[2]))
    return pose


# --------------------------------------------------------------------------
# authoring
# --------------------------------------------------------------------------
def _key_action(name, n_frames, f0, tracks):
    """Create the action ``name``: one LINEAR fcurve per (bone, channel,
    axis) from ``tracks`` {(bone, channel): [per-frame tuple]}; the last
    frame is the same moment as the first, so every curve loops."""
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    act.frame_start = f0
    act.frame_end = f0 + n_frames
    for (bone, ch), values in sorted(tracks.items()):
        path = f'pose.bones["{bone}"]'
        suffix = {'loc': '.location', 'rot': '.rotation_euler',
                  'scale': '.scale'}[ch]
        for i in range(3):
            fc = act.fcurves.new(data_path=f'{path}{suffix}', index=i)
            fc.keyframe_points.add(n_frames + 1)
            for k in range(n_frames + 1):
                fc.keyframe_points[k].co = (float(f0 + k),
                                            float(values[k][i]))
                fc.keyframe_points[k].interpolation = 'LINEAR'
            fc.update()
    return act


def _pose_frames(rig, pose_fn, scale_fn, n_frames, f0):
    """Run ``pose_fn(frame)`` for every frame f0..f0+n_frames, convert the
    world location deltas into each bone's local axes and collect the
    per-frame channel values."""
    inv = {nm: rig.data.bones[nm].matrix_local.to_3x3().inverted()
           for nm in _KEY_BONES}
    per_frame = [pose_fn(f0 + k) for k in range(n_frames + 1)]
    tracks = {}
    for bone in _KEY_BONES:
        zero = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        locs = []
        rots = []
        for p in per_frame:
            loc_w, rot = p.get(bone, zero)
            d = inv[bone] @ Vector(loc_w)
            locs.append((d.x, d.y, d.z))
            rots.append(tuple(rot))
        tracks[(bone, 'loc')] = locs
        tracks[(bone, 'rot')] = rots
    tracks[('chest', 'scale')] = [scale_fn(f0 + k, f0)
                                  for k in range(n_frames + 1)]
    return tracks


def make_actions(rig, mesh):
    """Create the three looping actions of the robot; see the module
    docstring.  Returns ``{'Idle': ..., 'Walk': ..., 'Wave': ...}``."""
    if getattr(rig, "type", None) != 'ARMATURE':
        raise ValueError("rig must be an armature object")
    if getattr(mesh, "type", None) != 'MESH':
        raise ValueError("mesh must be a mesh object")
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.fps_base = 1.0

    # measure both feet from the real mesh (works for every seed)
    data = {}
    for side in ('.L', '.R'):
        rels, ankle = _foot_data(mesh, side)
        data[side] = _walk_data(rels, ankle)

    # every keyed bone poses with XYZ euler while the actions are built
    saved_modes = {}
    for pb in rig.pose.bones:
        saved_modes[pb.name] = pb.rotation_mode
        if pb.name in _KEY_BONES:
            pb.rotation_mode = 'XYZ'

    try:
        actions = {}

        # ---- Idle: frames 1..121, one relaxed 4 s cycle
        base = _idle_pose(1, 1)
        tracks = _pose_frames(rig, lambda f: _idle_pose(f, 1),
                              _idle_scale, _IDLE_T, 1)
        actions['Idle'] = _key_action('Idle', _IDLE_T, 1, tracks)
        actions['Idle']['speed'] = 0.0

        # ---- Walk: frames 1..31, two steps in place
        tracks = _pose_frames(rig, lambda f: _walk_pose(f, 1, data),
                              _neutral_scale, _WALK_T, 1)
        actions['Walk'] = _key_action('Walk', _WALK_T, 1, tracks)
        actions['Walk']['speed'] = _WALK_SPEED

        # ---- Wave: frames 1..106, ends in the first pose of Idle
        tracks = _pose_frames(rig, lambda f: _wave_pose(f, 1, base),
                              _neutral_scale, _WAVE_T, 1)
        actions['Wave'] = _key_action('Wave', _WAVE_T, 1, tracks)
        actions['Wave']['speed'] = 0.0
    finally:
        # back to the rest pose, no action assigned.  The keyed bones keep
        # XYZ mode: their rotation keys are euler fcurves, and a pose bone
        # in quaternion mode would not evaluate them.  Zero rotation in
        # XYZ is the rest pose either way.
        for pb in rig.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
            if pb.name not in _KEY_BONES:
                pb.rotation_mode = saved_modes[pb.name]
        if rig.animation_data is not None:
            rig.animation_data.action = None
        bpy.context.view_layer.update()

    return actions