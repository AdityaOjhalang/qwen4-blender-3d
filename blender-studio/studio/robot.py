"""The seeded sci-fi explorer robot (Blender 4.5: bpy, bmesh, mathutils only).

``build_robot(seed=0)`` builds the whole robot as ONE joined mesh object
``Robot`` with an identity transform: about 1.8 m tall (the antenna may reach
2.05), standing on z = 0, facing -Y, left side +X.  It returns::

    {'mesh': obj,        # the joined, prepared, rig-ready mesh object
     'joints': {name: (x, y, z)}}   # pivot of every segment against its parent

Segments (also vertex groups; every vertex is in exactly one group with
weight 1 and no connected part is split over two groups):
``hips, spine, chest, neck, head, upper_arm.L, forearm.L, hand.L,
thigh.L, shin.L, foot.L`` and the same six limbs with ``.R``.
Parents: spine-hips, chest-spine, neck-chest, head-neck, upper_arm-chest,
forearm-upper_arm, hand-forearm, thigh-hips, shin-thigh, foot-shin.
Left and right joints are exact mirror images.

The seed changes the colour scheme, the proportions a little and the choice
of details (head shape, antenna, backpack, shoulder plates), always with a
good looking result.  Same seed gives bit-identical vertices; the function
leaves no stray objects or meshes behind.
"""

import math
import random

import bpy
from mathutils import Vector, Matrix

from . import geo, mats, qa, uv

__all__ = ["build_robot"]

# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------
# The robot is designed around these rest-pose numbers (metres).  The seed
# perturbs a few of them within the ranges kept safe by the design; every
# derived point is computed from them so the joints always sit inside both
# segments they connect.

_GLOW_STRENGTH = 18.0

# paint schemes: (main, accent); the seed picks one and jitters it a little
_SCHEMES = [
    ((0.80, 0.78, 0.72), (0.82, 0.33, 0.07)),   # cream + rescue orange
    ((0.86, 0.87, 0.88), (0.05, 0.42, 0.42)),   # white + deep teal
    ((0.72, 0.74, 0.60), (0.78, 0.55, 0.10)),   # sage + mustard
    ((0.55, 0.62, 0.72), (0.85, 0.45, 0.10)),   # steel blue + orange
    ((0.80, 0.72, 0.62), (0.30, 0.34, 0.40)),   # sand + graphite blue
    ((0.88, 0.86, 0.80), (0.62, 0.16, 0.10)),   # ivory + brick red
]
_GLOWS = [(0.15, 0.85, 1.0), (1.0, 0.55, 0.12), (0.35, 1.0, 0.45),
          (0.65, 0.45, 1.0), (1.0, 0.30, 0.55), (0.2, 0.75, 1.0)]


def _jit(rng, c, amt=0.05):
    return tuple(min(1.0, max(0.0, x + rng.uniform(-amt, amt))) for x in c)


def _params(seed):
    """Seeded proportions, colours and detail choices."""
    rng = random.Random(seed)
    scheme = _SCHEMES[seed % len(_SCHEMES)]
    p = {
        'main': _jit(rng, scheme[0], 0.04),
        'accent': _jit(rng, scheme[1], 0.05),
        'glow': _GLOWS[seed % len(_GLOWS)],
        'visor': _jit(rng, (0.05, 0.10, 0.20), 0.04),
        # proportions (safe ranges; see module docstring)
        'head_s': 1.06 + rng.uniform(0.0, 0.05),
        'arm_tilt': math.radians(9.0 + rng.uniform(-2.0, 2.0)),
        'elbow_bend': math.radians(11.0 + rng.uniform(-2.5, 2.5)),
        'shoulder_x': 0.205,
        'elbow_drop': 0.27 + rng.uniform(-0.012, 0.012),
        'fore_len': 0.235 + rng.uniform(-0.010, 0.010),
        'boot_len': 0.245 + rng.uniform(-0.008, 0.008),
        # detail choices
        'head_shape': rng.randrange(3),      # 0 round, 1 wide, 2 tall
        'antenna': rng.randrange(3),         # whip, double, ball-tipped
        'backpack': rng.randrange(3),        # twin tanks, wide box, round pot
        'plates': rng.randrange(2),          # flat or angled shoulder plates
    }
    return p


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dist(a, b):
    return math.dist(a, b)


def _normv(a):
    n = math.sqrt(sum(c * c for c in a))
    return (a[0] / n, a[1] / n, a[2] / n)


def _align_z(d):
    """Euler rotation that maps the local +Z axis onto the direction d."""
    return Vector(d).to_track_quat('Z', 'Y').to_euler()


def _quat_z(d):
    return Vector(d).to_track_quat('Z', 'Y')


class _B:
    """Part builder: every call makes one geo object, tags it with its
    segment and material, places it and appends it to the part list."""

    def __init__(self, parts, mat_of):
        self.parts = parts          # list of (obj, segment)
        self.mat_of = mat_of        # segment -> material

    def add(self, obj, seg, mat, loc=(0, 0, 0), rot=None, scale=None):
        obj.location = loc
        if rot is not None:
            obj.rotation_euler = rot
        if scale is not None:
            obj.scale = scale
        obj.data.materials.append(self.mat_of[mat])
        self.parts.append((obj, seg))
        return obj


# --------------------------------------------------------------------------
# body
# --------------------------------------------------------------------------

def _build_body(B, p, joints, mirror):
    """Hips, spine, chest, neck and head; ``mirror`` maps (x, y, z) to the
    mirrored side (identity for the left side, x -> -x for the right)."""
    glow = p['glow']

    # ---- hips: pelvis, belt, hip balls, hazard panel, cables to the thighs
    pelvis_outline = [(-0.135, 0.10), (0.135, 0.10), (0.15, 0.03),
                      (0.15, -0.055), (0.10, -0.10), (-0.10, -0.10),
                      (-0.15, -0.055), (-0.15, 0.03)]
    pelvis = geo.extrude_polygon("pelvis", pelvis_outline, 0.17, bevel=0.02)
    B.add(pelvis, 'hips', 'main', loc=(0, 0, 0.93))
    belt = geo.torus("belt", 0.155, 0.026, major_segments=40,
                     minor_segments=12)
    B.add(belt, 'hips', 'dark', loc=(0, 0.005, 1.005))
    for s in (-1, 1):
        ball = geo.capsule("hip_ball", 0.058, 0.116, segments=16, rings=6)
        B.add(ball, 'hips', 'dark', loc=mirror((s * 0.095, 0.0, 0.865)))
    panel = geo.rounded_box("hip_panel", (0.10, 0.03, 0.075), 0.012)
    B.add(panel, 'hips', 'hazard', loc=(0, -0.095, 0.935))
    for s in (-1, 1):
        pts = [mirror((s * 0.09, -0.075, 0.93)),
               mirror((s * 0.105, -0.085, 0.855)),
               mirror((s * 0.10, -0.065, 0.79))]
        cable = geo.tube("hip_cable", pts, 0.011, sides=8)
        B.add(cable, 'hips', 'rubber')
    # bolts on the pelvis front corners
    for s in (-1, 1):
        bolt = geo.cylinder("pelvis_bolt", 0.008, 0.010, segments=6)
        B.add(bolt, 'hips', 'bare', loc=mirror((s * 0.115, -0.093, 0.965)),
              rot=(math.radians(90), 0, 0))

    # ---- spine: narrow waist column and two small pistons
    waist = geo.lathe("waist", [(0.0, 0.985), (0.075, 0.985), (0.083, 1.03),
                                (0.079, 1.09), (0.093, 1.155),
                                (0.093, 1.185), (0.0, 1.185)],
                      segments=24)
    B.add(waist, 'spine', 'dark')
    for s in (-1, 1):
        a = mirror((s * 0.055, 0.062, 0.99))
        b = mirror((s * 0.062, 0.075, 1.19))
        d = _normv(_sub(b, a))
        piston = geo.cylinder("spine_piston", 0.011, _dist(a, b),
                              segments=10)
        B.add(piston, 'spine', 'bare',
              loc=_scale(_add(a, b), 0.5), rot=_align_z(d))

    # ---- chest: tapered torso, inset panel, chest light, shoulders,
    #      backpack, vents and cables to the upper arms
    chest_outline = [(-0.185, 0.055), (-0.125, -0.125), (0.125, -0.125),
                     (0.185, 0.055), (0.135, 0.11), (-0.135, 0.11)]
    chest = geo.extrude_polygon("chest", chest_outline, 0.32, bevel=0.028)
    geo.inset_panel(chest, (0, -1, 0), 0.045, 0.014)
    B.add(chest, 'chest', 'main', loc=(0, 0, 1.32))
    # glowing chest light, seated in the inset panel
    light = geo.cylinder("chest_light", 0.032, 0.024, segments=20, bevel=0.006)
    B.add(light, 'chest', 'glow', loc=(0, -0.117, 1.32),
          rot=(math.radians(90), 0, 0))
    ring = geo.torus("light_ring", 0.040, 0.009, major_segments=24,
                     minor_segments=8)
    B.add(ring, 'chest', 'dark', loc=(0, -0.118, 1.32),
          rot=(math.radians(90), 0, 0))
    # panel bolts, seated in the recessed panel (the inset leaves sloped
    # border strips, not a flat border, around the panel)
    for sx in (-1, 1):
        for sz in (-1, 1):
            bolt = geo.cylinder("chest_bolt", 0.008, 0.010, segments=6)
            B.add(bolt, 'chest', 'bare',
                  loc=(sx * 0.060, -0.113, 1.32 + sz * 0.062),
                  rot=(math.radians(90), 0, 0))
    # shoulder joints: balls on the chest, plates above them
    for s in (-1, 1):
        ball = geo.capsule("shoulder_ball", 0.062, 0.124, segments=20,
                           rings=7)
        B.add(ball, 'chest', 'dark', loc=mirror((s * 0.20, 0.0, 1.40)))
        if p['plates'] == 0:
            plate = geo.rounded_box("shoulder_plate", (0.105, 0.15, 0.065),
                                    0.022)
            B.add(plate, 'chest', 'accent',
                  loc=mirror((s * 0.225, 0.0, 1.462)))
        else:
            plate = geo.rounded_box("shoulder_plate", (0.10, 0.145, 0.06),
                                    0.02)
            B.add(plate, 'chest', 'accent',
                  loc=mirror((s * 0.228, 0.0, 1.458)),
                  rot=(0, math.radians(-12 * s), 0))
        bolt = geo.cylinder("plate_bolt", 0.008, 0.010, segments=6)
        B.add(bolt, 'chest', 'bare', loc=mirror((s * 0.225, -0.045, 1.492)))
        # chest side vents
        for i in range(2):
            vent = geo.rounded_box("chest_vent", (0.022, 0.055, 0.016), 0.005)
            B.add(vent, 'chest', 'dark',
                  loc=mirror((s * 0.168, -0.01, 1.235 + i * 0.035)),
                  rot=(0, math.radians(12 * s), 0))
        # cable from the chest side to the upper arm
        pts = [mirror((s * 0.145, -0.03, 1.21)),
               mirror((s * 0.185, -0.06, 1.255)),
               mirror((s * 0.225, -0.035, 1.30))]
        cable = geo.tube("arm_cable", pts, 0.010, sides=8)
        B.add(cable, 'chest', 'rubber')

    # ---- backpack (seeded choice)
    if p['backpack'] == 0:            # twin tanks
        pack = geo.rounded_box("backpack", (0.24, 0.09, 0.22), 0.028)
        B.add(pack, 'chest', 'dark', loc=(0, 0.145, 1.34))
        for s in (-1, 1):
            tank = geo.capsule("tank", 0.043, 0.22, segments=16, rings=6)
            B.add(tank, 'chest', 'bare', loc=(s * 0.072, 0.185, 1.38))
            cap = geo.cylinder("tank_cap", 0.02, 0.016, segments=12,
                               bevel=0.004)
            B.add(cap, 'chest', 'dark', loc=(s * 0.072, 0.185, 1.492))
    elif p['backpack'] == 1:          # wide box with vents and a fin
        pack = geo.rounded_box("backpack", (0.30, 0.085, 0.19), 0.024)
        B.add(pack, 'chest', 'dark', loc=(0, 0.142, 1.34))
        for s in (-1, 1):
            vent = geo.rounded_box("pack_vent", (0.09, 0.02, 0.035), 0.006)
            B.add(vent, 'chest', 'bare', loc=(s * 0.085, 0.19, 1.40))
        fin = geo.rounded_box("pack_fin", (0.06, 0.07, 0.13), 0.018)
        B.add(fin, 'chest', 'accent', loc=(0, 0.175, 1.47))
    else:                             # round pot with pipes
        pack = geo.lathe("backpack", [(0.0, 0.0), (0.085, 0.0), (0.105, 0.03),
                                      (0.105, 0.15), (0.08, 0.185),
                                      (0.0, 0.185)], segments=24)
        B.add(pack, 'chest', 'dark', loc=(0, 0.15, 1.26))
        band = geo.torus("pack_band", 0.107, 0.012, major_segments=28,
                         minor_segments=8)
        B.add(band, 'chest', 'accent', loc=(0, 0.15, 1.36))
        for s in (-1, 1):
            pipe = geo.tube("pack_pipe",
                            [(s * 0.06, 0.16, 1.43), (s * 0.10, 0.17, 1.50),
                             (s * 0.13, 0.13, 1.50)], 0.014, sides=10)
            B.add(pipe, 'chest', 'bare')
            tip = geo.capsule("pipe_tip", 0.016, 0.032, segments=12, rings=5)
            B.add(tip, 'chest', 'glow', loc=(s * 0.13, 0.13, 1.512))

    # ---- neck: column and seal ring
    neck = geo.cylinder("neck", 0.045, 0.13, segments=20, bevel=0.008)
    B.add(neck, 'neck', 'dark', loc=(0, 0, 1.505))
    seal = geo.torus("neck_seal", 0.055, 0.014, major_segments=24,
                     minor_segments=8)
    B.add(seal, 'neck', 'rubber', loc=(0, 0, 1.475))

    # ---- head: skull, visor, eyes, lamp, ear pods, antenna
    # The skull is a smooth ellipse profile sampled finely: band-to-band
    # turns stay under 15 degrees so the paint wear stays on the edges.
    hs = p['head_s']
    hshapes = {
        0: (0.152, 0.134, 0.004),
        1: (0.170, 0.128, 0.006),
        2: (0.140, 0.140, 0.008),
    }
    hr, hb, hzc = hshapes[p['head_shape']]
    prof = []
    for i in range(17):
        a = -math.pi / 2.0 + math.pi * i / 16.0
        r = hr * math.cos(a)
        # cos(-pi/2) is not exactly 0 in floating point; the poles must be
        # single vertices, not hair-thin rings
        if abs(r) < 1e-12:
            r = 0.0
        prof.append((r * hs, (hzc + hb * math.sin(a)) * hs))
    skull = geo.lathe("skull", prof, segments=40)
    B.add(skull, 'head', 'main', loc=(0, 0, 1.655), scale=(1.0, 0.85, 1.0))
    Rs = hr * hs
    # wide curved visor: an arc band around the face
    ro, ri = Rs * 0.98, Rs * 0.72
    arc = []
    for i in range(17):
        a = math.radians(197.0 + 146.0 * i / 16.0)
        arc.append((ro * math.cos(a), 0.004 + ro * math.sin(a)))
    for i in range(16, -1, -1):
        a = math.radians(197.0 + 146.0 * i / 16.0)
        arc.append((ri * math.cos(a), 0.004 + ri * math.sin(a)))
    visor = geo.extrude_polygon("visor", arc, 0.115 * hs, bevel=0.008)
    B.add(visor, 'head', 'visor', loc=(0, 0.002, 1.655 + 0.010 * hs))
    # glowing eyes on the visor
    re = ro * 0.93
    for s in (-1, 1):
        ea = math.radians(290.0 if s > 0 else 250.0)
        eye = geo.capsule("eye", 0.023, 0.046, segments=12, rings=5)
        B.add(eye, 'head', 'glow',
              loc=(re * math.cos(ea), 0.004 + re * math.sin(ea), 1.668))
    # head lamp: housing plus glowing lens, tilted down-forward
    lamp_dir = _normv((0, -0.55, 0.835))
    lamp_q = _quat_z(lamp_dir)
    housing = geo.cylinder("lamp_housing", 0.030, 0.05, segments=14,
                           bevel=0.006)
    B.add(housing, 'head', 'dark', loc=(0, -0.078, 1.762), rot=lamp_q.to_euler())
    lens = geo.cylinder("lamp_lens", 0.022, 0.014, segments=14, bevel=0.004)
    lens_loc = _add((0, -0.078, 1.762), _scale(lamp_dir, 0.026))
    B.add(lens, 'head', 'glow', loc=lens_loc, rot=lamp_q.to_euler())
    # ear pods
    for s in (-1, 1):
        pod = geo.cylinder("ear_pod", 0.034, 0.03, segments=18, bevel=0.006)
        B.add(pod, 'head', 'dark', loc=mirror((s * Rs * 0.96, 0.02, 1.66)),
              rot=(0, math.radians(90), 0))
    # antenna (seeded choice), reaching up to about 2.05
    if p['antenna'] == 0:             # single whip with a glowing tip
        pts = [(0.055, 0.075, 1.735), (0.075, 0.095, 1.88),
               (0.085, 0.105, 1.99)]
        rod = geo.tube("antenna", pts, 0.007, sides=8)
        B.add(rod, 'head', 'dark')
        tip = geo.capsule("antenna_tip", 0.016, 0.032, segments=12, rings=5)
        B.add(tip, 'head', 'glow', loc=(0.085, 0.105, 2.005))
    elif p['antenna'] == 1:           # twin stubs
        for s in (-1, 1):
            rod = geo.tube("antenna",
                           [(s * 0.06, 0.06, 1.74), (s * 0.09, 0.08, 1.86)],
                           0.008, sides=8)
            B.add(rod, 'head', 'dark')
            tip = geo.capsule("antenna_tip", 0.014, 0.028, segments=12,
                              rings=5)
            B.add(tip, 'head', 'glow', loc=(s * 0.09, 0.08, 1.875))
    else:                             # ball-tipped mast
        mast = geo.cylinder("antenna", 0.010, 0.20, segments=10, bevel=0.004)
        B.add(mast, 'head', 'dark', loc=(-0.06, 0.07, 1.86))
        tip = geo.capsule("antenna_tip", 0.026, 0.052, segments=14, rings=6)
        B.add(tip, 'head', 'glow', loc=(-0.06, 0.07, 1.985))

    joints['hips'] = (0.0, 0.0, 0.93)
    joints['spine'] = (0.0, 0.0, 1.00)
    joints['chest'] = (0.0, 0.0, 1.17)
    joints['neck'] = (0.0, 0.0, 1.46)
    joints['head'] = (0.0, 0.0, 1.545)


# --------------------------------------------------------------------------
# limbs
# --------------------------------------------------------------------------

def _build_limb(B, p, joints, side):
    """One arm and leg; ``side`` is +1 for the left (.L) side and -1 for the
    right, and ``mirror`` keeps the joints exact mirror images."""
    if side > 0:
        mirror = lambda v: v                      # noqa: E731
        sfx = '.L'
    else:
        mirror = lambda v: (-v[0], v[1], v[2])    # noqa: E731
        sfx = '.R'

    # ---- upper arm: hangs down and slightly outward, elbow slightly bent
    sx = p['shoulder_x']
    shoulder = mirror((sx, 0.0, 1.40))
    elbow = _add(shoulder,
                 mirror((math.sin(p['arm_tilt']) * p['elbow_drop'],
                         -0.012, -math.cos(p['arm_tilt']) * p['elbow_drop'])))
    wrist = _add(elbow,
                 mirror((0.022,
                         -math.sin(p['elbow_bend']) * p['fore_len'],
                         -math.cos(p['elbow_bend']) * p['fore_len'])))
    joints['upper_arm' + sfx] = shoulder
    joints['forearm' + sfx] = elbow
    joints['hand' + sfx] = wrist

    d_up = _normv(_sub(elbow, shoulder))
    upper = geo.capsule("upper_arm", 0.055, _dist(shoulder, elbow),
                        segments=32, rings=8)
    B.add(upper, 'upper_arm' + sfx, 'main',
          loc=_scale(_add(shoulder, elbow), 0.5), rot=_align_z(d_up))
    # elbow hinge: a cylinder across the joint
    hinge = geo.cylinder("elbow_hinge", 0.038, 0.105, segments=18,
                         bevel=0.006)
    B.add(hinge, 'upper_arm' + sfx, 'dark', loc=elbow,
          rot=(0, math.radians(90), 0))
    # small piston along the back of the elbow
    a = _add(shoulder, mirror((0.03, -0.045, -0.16)))
    b = _add(elbow, mirror((0.02, -0.055, 0.05)))
    d = _normv(_sub(b, a))
    piston = geo.cylinder("elbow_piston", 0.012, _dist(a, b), segments=10)
    B.add(piston, 'upper_arm' + sfx, 'bare', loc=_scale(_add(a, b), 0.5),
          rot=_align_z(d))

    # ---- forearm: strong taper, cuff near the wrist, plate at the elbow
    d_fore = _normv(_sub(wrist, elbow))
    fore = geo.cylinder("forearm", 0.054, p['fore_len'], segments=32,
                        bevel=0.012, radius_top=0.043)
    # the taper runs from the wrist (bottom) to the elbow (top)
    B.add(fore, 'forearm' + sfx, 'accent',
          loc=_scale(_add(elbow, wrist), 0.5), rot=_align_z(d_fore))
    cuff_c = _add(wrist, _scale(d_fore, -0.045))
    cuff = geo.cylinder("fore_cuff", 0.049, 0.038, segments=20, bevel=0.006)
    B.add(cuff, 'forearm' + sfx, 'dark', loc=cuff_c, rot=_align_z(d_fore))
    plate = geo.rounded_box("fore_plate", (0.045, 0.06, 0.075), 0.014)
    B.add(plate, 'forearm' + sfx, 'main',
          loc=_add(elbow, mirror((0.052, -0.012, -0.015))))
    bolt = geo.cylinder("fore_bolt", 0.007, 0.009, segments=6)
    B.add(bolt, 'forearm' + sfx, 'bare',
          loc=_add(elbow, mirror((0.072, -0.012, -0.015))),
          rot=(0, math.radians(90 * side), 0))

    # ---- hand: palm, wrist ball, three two-part fingers and a thumb
    palm_c = _add(wrist, (0.0, -0.008, -0.052))
    palm = geo.rounded_box("palm", (0.072, 0.046, 0.082), 0.016)
    B.add(palm, 'hand' + sfx, 'dark', loc=palm_c)
    wball = geo.capsule("wrist_ball", 0.031, 0.062, segments=12, rings=5)
    B.add(wball, 'hand' + sfx, 'dark', loc=wrist)

    def finger(base, d0, curl, r1, l1, l2):
        """Two curled phalanx capsules from ``base`` along ``d0``."""
        q1 = _quat_z(d0)
        m1 = _add(base, _scale(d0, l1 * 0.5))
        seg1 = geo.capsule("phalanx", r1, l1 + 2.0 * r1, segments=10, rings=4)
        B.add(seg1, 'hand' + sfx, 'dark', loc=m1, rot=q1.to_euler())
        d1 = _normv((d0[0],
                     d0[1] - math.sin(curl) * 0.9,
                     d0[2] - (1.0 - math.cos(curl)) * 0.4))
        m2 = _add(_add(base, _scale(d0, l1)), _scale(d1, l2 * 0.5))
        seg2 = geo.capsule("phalanx", r1 * 0.85, l2 + 2.0 * r1 * 0.85,
                           segments=10, rings=4)
        B.add(seg2, 'hand' + sfx, 'dark', loc=m2,
              rot=_align_z(d1))

    y_f = palm_c[1] - 0.012
    for dx in (-0.023, 0.0, 0.023):
        base = _add(palm_c, (dx, -0.012, -0.048))
        finger(base, _normv((0.0, -0.18, -1.0)), math.radians(28.0),
               0.0125, 0.05, 0.042)
    # thumb: from the inner side of the palm, angled in and forward
    t_base = _add(palm_c, mirror((-0.030, -0.010, -0.018)))
    finger(t_base, _normv(mirror((-0.55, -0.45, -0.70))), math.radians(20.0),
           0.013, 0.042, 0.036)

    # ---- thigh, shin, foot
    hip = mirror((0.09, 0.0, 0.90))
    knee = mirror((0.095, -0.035, 0.50))
    ankle = mirror((0.10, 0.01, 0.14))
    joints['thigh' + sfx] = hip
    joints['shin' + sfx] = knee
    joints['foot' + sfx] = ankle

    d_thigh = _normv(_sub(hip, knee))
    thigh = geo.cylinder("thigh", 0.060, _dist(knee, hip), segments=32,
                         bevel=0.014, radius_top=0.074)
    B.add(thigh, 'thigh' + sfx, 'main', loc=_scale(_add(hip, knee), 0.5),
          rot=_align_z(d_thigh))
    plate = geo.rounded_box("thigh_plate", (0.045, 0.085, 0.15), 0.016)
    B.add(plate, 'thigh' + sfx, 'accent',
          loc=_add(hip, mirror((0.062, -0.028, -0.19))))
    a = _add(hip, mirror((0.055, -0.045, -0.02)))
    b = _add(knee, mirror((0.045, -0.055, 0.09)))
    d = _normv(_sub(b, a))
    piston = geo.cylinder("thigh_piston", 0.012, _dist(a, b), segments=10)
    B.add(piston, 'thigh' + sfx, 'bare', loc=_scale(_add(a, b), 0.5),
          rot=_align_z(d))

    # a visible ball joint at the knee
    kball = geo.capsule("knee_ball", 0.050, 0.100, segments=20, rings=7)
    B.add(kball, 'thigh' + sfx, 'dark', loc=knee)
    d_shin = _normv(_sub(knee, ankle))
    # the shin reaches 4 mm past the knee plane: thigh and shin then share
    # real volume at the joint (no gap when it bends) while their cap
    # centres stay 4 mm apart
    shin_top = _add(knee, _scale(d_shin, 0.004))
    shin = geo.cylinder("shin", 0.048, _dist(ankle, shin_top), segments=32,
                        bevel=0.012, radius_top=0.062)
    B.add(shin, 'shin' + sfx, 'accent',
          loc=_scale(_add(shin_top, ankle), 0.5), rot=_align_z(d_shin))
    pad = geo.rounded_box("knee_pad", (0.075, 0.045, 0.09), 0.016)
    B.add(pad, 'shin' + sfx, 'main', loc=_add(knee, mirror((0.0, -0.052, 0.0))))
    for sz in (-1, 1):
        bolt = geo.cylinder("knee_bolt", 0.007, 0.009, segments=6)
        B.add(bolt, 'shin' + sfx, 'bare',
              loc=_add(knee, mirror((0.0, -0.072, sz * 0.026))),
              rot=(math.radians(90), 0, 0))
    for i in range(2):
        vent = geo.rounded_box("shin_vent", (0.018, 0.05, 0.026), 0.005)
        B.add(vent, 'shin' + sfx, 'dark',
              loc=_add(ankle, mirror((0.052, 0.005, 0.16 + i * 0.045))),
              rot=(0, math.radians(-10 * side), 0))

    # boot: chunky, flat sole on z = 0, tread blocks and a toe cap
    bl = p['boot_len']
    y_toe, y_heel = -0.165 * bl / 0.245, 0.082
    boot_outline = [(-0.055, y_heel), (-0.055, y_toe + 0.06),
                    (-0.038, y_toe + 0.015), (0.0, y_toe),
                    (0.038, y_toe + 0.015), (0.055, y_toe + 0.06),
                    (0.055, y_heel), (0.0, y_heel + 0.012)]
    boot = geo.extrude_polygon("boot", boot_outline, 0.115, bevel=0.012)
    B.add(boot, 'foot' + sfx, 'dark', loc=(ankle[0], ankle[1], 0.0675))
    sole_outline = [(x * 0.94, (y - 0.005) * 0.96) for (x, y) in boot_outline]
    sole = geo.extrude_polygon("sole", sole_outline, 0.028)
    B.add(sole, 'foot' + sfx, 'rubber', loc=(ankle[0], ankle[1], 0.014))
    toe = geo.rounded_box("toe_cap", (0.088, 0.05, 0.05), 0.016)
    B.add(toe, 'foot' + sfx, 'accent',
          loc=(ankle[0], ankle[1] + y_toe + 0.022, 0.072))
    aball = geo.capsule("ankle_ball", 0.041, 0.082, segments=16, rings=6)
    B.add(aball, 'foot' + sfx, 'dark', loc=ankle)
    for sy in (-1, 1):
        for i in range(2):
            tread = geo.rounded_box("tread", (0.016, 0.042, 0.024), 0.005)
            B.add(tread, 'foot' + sfx, 'rubber',
                  loc=(ankle[0] + sy * 0.052,
                       ankle[1] + y_toe + 0.05 + i * 0.07, 0.026))


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def build_robot(seed=0):
    """Build the robot for ``seed``; see the module docstring.  Leaves
    exactly one object in the scene: the joined, prepared ``Robot`` mesh."""
    # start from a clean scene so no stray objects or meshes remain
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)

    seed = int(seed)
    p = _params(seed)
    mat_of = {
        'main': mats.make('painted_metal', name=f"robot_{seed}_main",
                          seed=seed, color=p['main']),
        'accent': mats.make('painted_metal', name=f"robot_{seed}_accent",
                            seed=seed + 1, color=p['accent']),
        'dark': mats.make('dark_metal', name=f"robot_{seed}_dark", seed=seed),
        'bare': mats.make('bare_metal', name=f"robot_{seed}_bare", seed=seed),
        'rubber': mats.make('rubber', name=f"robot_{seed}_rubber", seed=seed),
        'visor': mats.make('visor', name=f"robot_{seed}_visor", seed=seed,
                           color=p['visor']),
        'glow': mats.make('glow', name=f"robot_{seed}_glow", seed=seed,
                          color=p['glow'], strength=_GLOW_STRENGTH),
        'hazard': mats.make('hazard', name=f"robot_{seed}_hazard", seed=seed,
                            colors=[(0.80, 0.62, 0.04), (0.035, 0.035, 0.04)]),
    }

    parts = []
    B = _B(parts, mat_of)
    joints = {}
    _build_body(B, p, joints, lambda v: v)
    _build_limb(B, p, joints, +1)
    # the right side is the exact mirror of the left: mirror the joint
    # numbers too
    for name in [n for n in joints if n.endswith('.L')]:
        j = joints[name]
        joints[name[:-2] + '.R'] = (-j[0], j[1], j[2])

    # mirror the .L limb objects to build the .R side (exact mirror images);
    # mirror_x reads matrix_world, so the placements must be evaluated first
    bpy.context.view_layer.update()
    left = [(ob, seg) for (ob, seg) in parts if seg.endswith('.L')]
    right_objs = []
    for ob, seg in left:
        rob = geo.mirror_x(ob.name + '_R', ob)
        right_objs.append((rob, seg[:-2] + '.R'))
    all_parts = parts + right_objs

    # place everything, then join into one mesh.  Vertex counts are read
    # before the join because it removes the source objects; join keeps the
    # vertex order of the source objects, so the counts map each vertex
    # range to its part's segment.
    bpy.context.view_layer.update()
    spans = [(seg, len(ob.data.vertices)) for (ob, seg) in all_parts]
    mesh_obj = geo.join("Robot", [ob for (ob, _seg) in all_parts])

    # vertex groups: each connected part lives entirely in one segment,
    # weight 1
    seg_groups = {}
    offset = 0
    for (seg, n) in spans:
        vg = seg_groups.get(seg)
        if vg is None:
            vg = mesh_obj.vertex_groups.new(name=seg)
            seg_groups[seg] = vg
        vg.add(list(range(offset, offset + n)), 1.0, 'REPLACE')
        offset += n

    geo.shade_smooth(mesh_obj, 35.0)
    uv.unwrap(mesh_obj, margin=0.004)
    mats.prepare(mesh_obj)
    return {'mesh': mesh_obj, 'joints': joints}