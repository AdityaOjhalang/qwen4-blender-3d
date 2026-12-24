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
good looking result.  Same seed gives bit-identical vertices.

``build_robot`` never touches data it did not create: whatever objects and
meshes the open file already holds (another robot, an island, a camera,
lamps, unlinked meshes) stay exactly as they were, and the call leaves
nothing behind but the finished robot.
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
        'fore_len': 0.225 + rng.uniform(-0.010, 0.010),
        'boot_len': 0.255 + rng.uniform(-0.008, 0.008),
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

    # ---- hips: pelvis block, a narrower crotch piece under it, belt, hip
    #      balls, hazard panel and a cable per side that starts inside the
    #      pelvis and ends inside the hip ball (both ends attached)
    pelvis_outline = [(-0.135, 0.10), (0.135, 0.10), (0.15, 0.03),
                      (0.15, -0.055), (0.10, -0.10), (-0.10, -0.10),
                      (-0.15, -0.055), (-0.15, 0.03)]
    pelvis = geo.extrude_polygon("pelvis", pelvis_outline, 0.15, bevel=0.012)
    B.add(pelvis, 'hips', 'main', loc=(0, 0, 0.94))
    crotch_outline = [(-0.095, 0.085), (0.095, 0.085), (0.105, 0.02),
                      (0.075, -0.075), (-0.075, -0.075), (-0.105, 0.02)]
    crotch = geo.extrude_polygon("crotch", crotch_outline, 0.075, bevel=0.012)
    B.add(crotch, 'hips', 'dark', loc=(0, 0, 0.875))
    belt = geo.torus("belt", 0.150, 0.024, major_segments=40,
                     minor_segments=12)
    B.add(belt, 'hips', 'dark', loc=(0, 0.005, 1.005))
    for s in (-1, 1):
        ball = geo.capsule("hip_ball", 0.058, 0.116, segments=16, rings=6)
        B.add(ball, 'hips', 'dark', loc=mirror((s * 0.095, 0.0, 0.865)))
    panel = geo.rounded_box("hip_panel", (0.10, 0.03, 0.075), 0.012)
    B.add(panel, 'hips', 'hazard', loc=(0, -0.098, 0.94))
    # hip cable: a socket boss on the pelvis side and one on the front of
    # the hip ball; the cable curves between the two boss centres
    for s in (-1, 1):
        p1 = mirror((s * 0.140, -0.050, 0.940))
        p2 = mirror((s * 0.140, -0.075, 0.910))
        p3 = mirror((s * 0.100, -0.055, 0.870))
        boss1 = geo.cylinder("cable_socket", 0.014, 0.030, segments=12)
        B.add(boss1, 'hips', 'dark', loc=p1,
              rot=_align_z(_normv(_sub(p2, p1))))
        boss2 = geo.cylinder("cable_socket", 0.012, 0.025, segments=12)
        B.add(boss2, 'hips', 'dark', loc=p3, rot=(math.radians(90), 0, 0))
        cable = geo.tube("hip_cable", [p1, p2, p3], 0.009, sides=8)
        B.add(cable, 'hips', 'rubber')
    # bolts on the pelvis front corners
    for s in (-1, 1):
        bolt = geo.cylinder("pelvis_bolt", 0.008, 0.010, segments=6)
        B.add(bolt, 'hips', 'bare', loc=mirror((s * 0.115, -0.093, 0.965)),
              rot=(math.radians(90), 0, 0))

    # ---- spine: narrow waist column
    waist = geo.lathe("waist", [(0.0, 0.985), (0.075, 0.985), (0.083, 1.03),
                                (0.079, 1.09), (0.093, 1.155),
                                (0.093, 1.185), (0.0, 1.185)],
                      segments=24)
    B.add(waist, 'spine', 'dark')

    # ---- chest: tapered core, a wider shoulder yoke over it, a collar ring
    #      at the neck, separate sloped front plates with gaps around the
    #      chest light, shoulders, backpack, vents and one arm cable per
    #      side running between two sockets on the chest
    # two stacked sections: the lower one narrower, so the torso tapers
    # wider towards the shoulders
    chest_outline = [(-0.16, 0.095), (0.16, 0.095), (0.185, 0.02),
                     (0.125, -0.115), (-0.125, -0.115), (-0.185, 0.02)]
    chest = geo.extrude_polygon("chest", chest_outline, 0.13, bevel=0.012)
    B.add(chest, 'chest', 'main', loc=(0, 0, 1.365))
    waist_outline = [(x * 0.88, y * 0.94) for (x, y) in chest_outline]
    chest_low = geo.extrude_polygon("chest_low", waist_outline, 0.14,
                                    bevel=0.012)
    B.add(chest_low, 'chest', 'main', loc=(0, 0, 1.24))
    yoke_outline = [(-0.215, 0.045), (0.215, 0.045), (0.15, -0.115),
                    (-0.15, -0.115)]
    yoke = geo.extrude_polygon("yoke", yoke_outline, 0.085, bevel=0.015)
    B.add(yoke, 'chest', 'dark', loc=(0, 0, 1.4425))
    collar = geo.torus("collar", 0.058, 0.014, major_segments=24,
                       minor_segments=8)
    B.add(collar, 'chest', 'dark', loc=(0, 0, 1.487))
    # glowing chest light in its ring, seated between the two front plates
    light = geo.cylinder("chest_light", 0.032, 0.028, segments=20,
                         bevel=0.006)
    B.add(light, 'chest', 'glow', loc=(0, -0.118, 1.33),
          rot=(math.radians(90), 0, 0))
    ring = geo.torus("light_ring", 0.040, 0.009, major_segments=24,
                     minor_segments=8)
    B.add(ring, 'chest', 'dark', loc=(0, -0.122, 1.33),
          rot=(math.radians(90), 0, 0))
    # separate front plates, angled a little in plan, stacked with a gap
    # between them and clear of the light ring
    for s in (-1, 1):
        for pz, py in ((1.365, -0.128), (1.2625, -0.122)):
            plate = geo.rounded_box("chest_plate", (0.105, 0.032, 0.085),
                                    0.012)
            B.add(plate, 'chest', 'main', loc=(s * 0.108, py, pz),
                  rot=(math.radians(5), 0, math.radians(-6 * s)))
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
        # arm cable: socket boss on the chest side, socket boss on the
        # shoulder ball, cable bowing between them, both ends inside the
        # bosses
        boss1 = geo.cylinder("cable_socket", 0.016, 0.034, segments=12)
        B.add(boss1, 'chest', 'dark', loc=mirror((s * 0.142, -0.045, 1.245)),
              rot=(0, math.radians(90), 0))
        boss2 = geo.cylinder("cable_socket", 0.014, 0.030, segments=12)
        B.add(boss2, 'chest', 'dark', loc=mirror((s * 0.190, -0.040, 1.365)),
              rot=(0, math.radians(90), 0))
        pts = [mirror((s * 0.142, -0.045, 1.245)),
               mirror((s * 0.178, -0.080, 1.295)),
               mirror((s * 0.190, -0.040, 1.365))]
        cable = geo.tube("arm_cable", pts, 0.010, sides=8)
        B.add(cable, 'chest', 'rubber')

    # ---- backpack (seeded choice)
    if p['backpack'] == 0:            # twin tanks
        pack = geo.rounded_box("backpack", (0.24, 0.09, 0.22), 0.028)
        B.add(pack, 'chest', 'dark', loc=(0, 0.135, 1.34))
        for s in (-1, 1):
            tank = geo.capsule("tank", 0.043, 0.22, segments=16, rings=6)
            B.add(tank, 'chest', 'bare', loc=(s * 0.072, 0.175, 1.38))
            cap = geo.cylinder("tank_cap", 0.02, 0.016, segments=12,
                               bevel=0.004)
            B.add(cap, 'chest', 'dark', loc=(s * 0.072, 0.175, 1.492))
    elif p['backpack'] == 1:          # wide box with vents and a fin
        pack = geo.rounded_box("backpack", (0.30, 0.085, 0.19), 0.024)
        B.add(pack, 'chest', 'dark', loc=(0, 0.132, 1.34))
        for s in (-1, 1):
            vent = geo.rounded_box("pack_vent", (0.09, 0.02, 0.035), 0.006)
            B.add(vent, 'chest', 'bare', loc=(s * 0.085, 0.180, 1.40))
        fin = geo.rounded_box("pack_fin", (0.06, 0.07, 0.13), 0.018)
        B.add(fin, 'chest', 'accent', loc=(0, 0.165, 1.47))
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

    # ---- head: skull, a visor band that follows the skull curve with a
    #      frame ring above and below it, eyes seated on the band, lamp,
    #      ear pods, antenna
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
    zc = 1.655 + hzc * hs
    hbz = hb * hs

    def skull_r(z):
        t = (z - zc) / hbz
        return Rs * math.sqrt(max(0.0, 1.0 - t * t))

    # visor band: a closed ring profile hugging the skull from z0 to z1,
    # scaled in y exactly like the skull so it wraps the curved face
    z0, z1 = 1.635, 1.715
    band = []
    for k in range(6):
        z = z0 + (z1 - z0) * k / 5.0
        band.append((skull_r(z) + 0.006, z - 1.655))
    for k in range(5, -1, -1):
        z = z0 + (z1 - z0) * k / 5.0
        band.append((skull_r(z) - 0.012, z - 1.655))
    band.append(band[0])
    visor = geo.lathe("visor", band, segments=40)
    B.add(visor, 'head', 'visor', loc=(0, 0, 1.655), scale=(1.0, 0.85, 1.0))
    # frame rings above and below the band
    for zf in (z0 + 0.004, z1 - 0.004):
        fr = geo.torus("visor_frame", skull_r(zf) + 0.004, 0.005,
                       major_segments=40, minor_segments=8)
        B.add(fr, 'head', 'dark', loc=(0, 0, zf), scale=(1.0, 0.85, 1.0))
    # glowing eyes seated on the band, pointing out of the face
    z_eye = 1.675
    rc = skull_r(z_eye) + 0.002
    for s in (-1, 1):
        ea = math.radians(270.0 + s * 26.0)
        d = (math.cos(ea), 0.85 * math.sin(ea), 0.0)
        eye = geo.capsule("eye", 0.019, 0.040, segments=12, rings=5)
        B.add(eye, 'head', 'glow',
              loc=(rc * math.cos(ea), 0.85 * rc * math.sin(ea), z_eye),
              rot=_align_z(_normv(d)))
    # head lamp: housing plus glowing lens, tilted down-forward
    lamp_dir = _normv((0, -0.55, 0.835))
    lamp_q = _quat_z(lamp_dir)
    housing = geo.cylinder("lamp_housing", 0.030, 0.05, segments=14,
                           bevel=0.006)
    B.add(housing, 'head', 'dark', loc=(0, -0.078, 1.762), rot=lamp_q.to_euler())
    lens = geo.cylinder("lamp_lens", 0.022, 0.014, segments=14, bevel=0.004)
    lens_loc = _add((0, -0.078, 1.762), _scale(lamp_dir, 0.026))
    B.add(lens, 'head', 'glow', loc=lens_loc, rot=lamp_q.to_euler())
    # ear pods, below the visor band, at the back side of the head
    for s in (-1, 1):
        pod = geo.cylinder("ear_pod", 0.032, 0.028, segments=18, bevel=0.006)
        B.add(pod, 'head', 'dark', loc=mirror((s * 0.140, 0.03, 1.60)),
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
    upper = geo.capsule("upper_arm", 0.058, _dist(shoulder, elbow),
                        segments=32, rings=8)
    B.add(upper, 'upper_arm' + sfx, 'main',
          loc=_scale(_add(shoulder, elbow), 0.5), rot=_align_z(d_up))
    # elbow hinge: a cylinder across the joint
    hinge = geo.cylinder("elbow_hinge", 0.040, 0.110, segments=18,
                         bevel=0.006)
    B.add(hinge, 'upper_arm' + sfx, 'dark', loc=elbow,
          rot=(0, math.radians(90), 0))

    # ---- forearm: strong taper, cuff near the wrist, plate at the elbow
    d_fore = _normv(_sub(wrist, elbow))
    fore = geo.cylinder("forearm", 0.064, p['fore_len'], segments=32,
                        bevel=0.012, radius_top=0.052)
    # the taper runs from the wrist (bottom) to the elbow (top)
    B.add(fore, 'forearm' + sfx, 'accent',
          loc=_scale(_add(elbow, wrist), 0.5), rot=_align_z(d_fore))
    cuff_c = _add(wrist, _scale(d_fore, -0.045))
    cuff = geo.cylinder("fore_cuff", 0.058, 0.042, segments=20, bevel=0.006)
    B.add(cuff, 'forearm' + sfx, 'dark', loc=cuff_c, rot=_align_z(d_fore))
    plate = geo.rounded_box("fore_plate", (0.050, 0.065, 0.080), 0.014)
    B.add(plate, 'forearm' + sfx, 'main',
          loc=_add(elbow, mirror((0.056, -0.012, -0.015))))
    bolt = geo.cylinder("fore_bolt", 0.007, 0.009, segments=6)
    B.add(bolt, 'forearm' + sfx, 'bare',
          loc=_add(elbow, mirror((0.078, -0.012, -0.015))),
          rot=(0, math.radians(90 * side), 0))

    # ---- hand: palm, wrist ball, three two-part fingers and a thumb
    palm_c = _add(wrist, (0.0, -0.008, -0.058))
    palm = geo.rounded_box("palm", (0.085, 0.050, 0.095), 0.018)
    B.add(palm, 'hand' + sfx, 'dark', loc=palm_c)
    wball = geo.capsule("wrist_ball", 0.034, 0.068, segments=12, rings=5)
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

    for dx in (-0.026, 0.0, 0.026):
        base = _add(palm_c, (dx, -0.012, -0.052))
        finger(base, _normv((0.0, -0.18, -1.0)), math.radians(28.0),
               0.014, 0.055, 0.046)
    # thumb: from the inner side of the palm, angled in and forward
    t_base = _add(palm_c, mirror((-0.036, -0.010, -0.018)))
    finger(t_base, _normv(mirror((-0.55, -0.45, -0.70))), math.radians(20.0),
           0.0145, 0.046, 0.040)

    # ---- thigh, shin, foot: stocky legs, a hinge at the knee, shaped
    #      shin armour and a boot with a rounded toe, a heel and treads
    hip = mirror((0.09, 0.0, 0.90))
    knee = mirror((0.095, -0.035, 0.50))
    ankle = mirror((0.10, 0.01, 0.16))
    joints['thigh' + sfx] = hip
    joints['shin' + sfx] = knee
    joints['foot' + sfx] = ankle

    d_thigh = _normv(_sub(hip, knee))
    thigh = geo.cylinder("thigh", 0.068, _dist(knee, hip), segments=32,
                         bevel=0.014, radius_top=0.085)
    B.add(thigh, 'thigh' + sfx, 'main', loc=_scale(_add(hip, knee), 0.5),
          rot=_align_z(d_thigh))
    plate = geo.rounded_box("thigh_plate", (0.055, 0.100, 0.200), 0.016)
    B.add(plate, 'thigh' + sfx, 'dark',
          loc=_add(hip, mirror((0.062, -0.035, -0.19))))

    # the knee hinge: a cylinder across the joint between thigh and shin
    khinge = geo.cylinder("knee_hinge", 0.048, 0.150, segments=20,
                          bevel=0.008)
    B.add(khinge, 'thigh' + sfx, 'dark', loc=knee,
          rot=(0, math.radians(90), 0))

    # shin: lathe profile with a calf bulge, shin plate and ankle cuff
    d_shin = _normv(_sub(knee, ankle))
    # the shin reaches 4 mm past the knee plane: thigh and shin then share
    # real volume at the joint (no gap when it bends) while their cap
    # centres stay 4 mm apart
    shin_top = _add(knee, _scale(d_shin, 0.004))
    Ls = _dist(ankle, shin_top)
    h = Ls / 2.0
    shin_prof = [(0.050, -h), (0.054, -h + 0.024), (0.062, -h + 0.074),
                 (0.074, -h + 0.134), (0.072, -h + 0.194), (0.062, -h + 0.244),
                 (0.058, h)]
    shin = geo.lathe("shin", shin_prof, segments=28)
    B.add(shin, 'shin' + sfx, 'accent',
          loc=_scale(_add(shin_top, ankle), 0.5), rot=_align_z(d_shin))
    plate = geo.rounded_box("shin_plate", (0.080, 0.045, 0.100), 0.014)
    B.add(plate, 'shin' + sfx, 'main',
          loc=_add(knee, mirror((0.0, -0.060, -0.030))))
    cuff_c = _add(ankle, _scale(d_shin, 0.045))
    cuff = geo.cylinder("shin_cuff", 0.060, 0.050, segments=20, bevel=0.006)
    B.add(cuff, 'shin' + sfx, 'dark', loc=cuff_c, rot=_align_z(d_shin))
    for sz in (-1, 1):
        bolt = geo.cylinder("knee_bolt", 0.007, 0.009, segments=6)
        B.add(bolt, 'shin' + sfx, 'bare',
              loc=_add(knee, mirror((0.0, -0.082, sz * 0.018))),
              rot=(math.radians(90), 0, 0))

    # boot: chunky, flat sole on z = 0, rounded toe cap, heel block,
    # ankle opening and tread blocks around the sole
    bl = p['boot_len']
    y_toe, y_heel = -0.170 * bl / 0.255, 0.085
    boot_outline = [(-0.062, y_heel), (-0.062, y_toe + 0.075),
                    (-0.050, y_toe + 0.030), (-0.028, y_toe + 0.008),
                    (0.0, y_toe),
                    (0.028, y_toe + 0.008), (0.050, y_toe + 0.030),
                    (0.062, y_toe + 0.075), (0.062, y_heel),
                    (0.0, y_heel + 0.012)]
    boot = geo.extrude_polygon("boot", boot_outline, 0.13, bevel=0.012)
    B.add(boot, 'foot' + sfx, 'dark', loc=(ankle[0], ankle[1], 0.095))
    sole_outline = [(x * 0.94, (y - 0.005) * 0.96) for (x, y) in boot_outline]
    sole = geo.extrude_polygon("sole", sole_outline, 0.035)
    B.add(sole, 'foot' + sfx, 'rubber', loc=(ankle[0], ankle[1], 0.0175))
    toe = geo.rounded_box("toe_cap", (0.095, 0.055, 0.055), 0.020)
    B.add(toe, 'foot' + sfx, 'accent',
          loc=(ankle[0], ankle[1] + y_toe + 0.028, 0.075))
    heel = geo.rounded_box("heel", (0.090, 0.045, 0.060), 0.014)
    B.add(heel, 'foot' + sfx, 'accent',
          loc=(ankle[0], ankle[1] + y_heel - 0.010, 0.070))
    aball = geo.capsule("ankle_ball", 0.042, 0.084, segments=16, rings=6)
    B.add(aball, 'foot' + sfx, 'dark', loc=ankle)
    opening = geo.torus("ankle_opening", 0.052, 0.014, major_segments=20,
                        minor_segments=8)
    B.add(opening, 'foot' + sfx, 'dark', loc=(ankle[0], ankle[1], 0.155))
    # tread blocks around the sole: three per side, one at the toe, one at
    # the heel, all seated in the sole rim
    for sy in (-1, 1):
        for i in range(3):
            tread = geo.rounded_box("tread", (0.016, 0.040, 0.026), 0.005)
            B.add(tread, 'foot' + sfx, 'rubber',
                  loc=(ankle[0] + sy * 0.062,
                       ankle[1] + y_toe + 0.055 + i * 0.070, 0.018))
    tread = geo.rounded_box("tread", (0.055, 0.018, 0.026), 0.005)
    B.add(tread, 'foot' + sfx, 'rubber',
          loc=(ankle[0], ankle[1] + y_toe + 0.004, 0.018))
    tread = geo.rounded_box("tread", (0.055, 0.018, 0.026), 0.005)
    B.add(tread, 'foot' + sfx, 'rubber',
          loc=(ankle[0], ankle[1] + y_heel - 0.002, 0.018))


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def _cleanup(created_objs, created_meshes, keep_obj):
    """Remove every object and mesh created during the call except the
    finished robot; pre-existing data is in neither set."""
    for ob in list(bpy.data.objects):
        if ob in created_objs and ob is not keep_obj:
            bpy.data.objects.remove(ob, do_unlink=True)
    keep_mesh = keep_obj.data if keep_obj is not None else None
    for m in list(bpy.data.meshes):
        if m in created_meshes and m is not keep_mesh:
            bpy.data.meshes.remove(m)


def build_robot(seed=0):
    """Build the robot for ``seed``; see the module docstring.  Data that
    was already in the file when the call started is never touched; the
    call leaves nothing behind but the joined, prepared ``Robot`` mesh."""
    pre_objs = set(bpy.data.objects)
    pre_meshes = set(bpy.data.meshes)
    mesh_obj = None
    try:
        seed = int(seed)
        p = _params(seed)
        mat_of = {
            'main': mats.make('painted_metal', name=f"robot_{seed}_main",
                              seed=seed, color=p['main']),
            'accent': mats.make('painted_metal', name=f"robot_{seed}_accent",
                                seed=seed + 1, color=p['accent']),
            'dark': mats.make('dark_metal', name=f"robot_{seed}_dark",
                              seed=seed),
            'bare': mats.make('bare_metal', name=f"robot_{seed}_bare",
                              seed=seed),
            'rubber': mats.make('rubber', name=f"robot_{seed}_rubber",
                                seed=seed),
            'visor': mats.make('visor', name=f"robot_{seed}_visor", seed=seed,
                               color=p['visor']),
            'glow': mats.make('glow', name=f"robot_{seed}_glow", seed=seed,
                              color=p['glow'], strength=_GLOW_STRENGTH),
            'hazard': mats.make('hazard', name=f"robot_{seed}_hazard",
                                seed=seed,
                                colors=[(0.80, 0.62, 0.04),
                                        (0.035, 0.035, 0.04)]),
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

        # mirror the .L limb objects to build the .R side (exact mirror
        # images); mirror_x reads matrix_world, so the placements must be
        # evaluated first
        bpy.context.view_layer.update()
        left = [(ob, seg) for (ob, seg) in parts if seg.endswith('.L')]
        right_objs = []
        for ob, seg in left:
            rob = geo.mirror_x(ob.name + '_R', ob)
            right_objs.append((rob, seg[:-2] + '.R'))
        all_parts = parts + right_objs

        created_objs = {ob for (ob, _seg) in all_parts}
        created_meshes = {ob.data for (ob, _seg) in all_parts}

        # place everything, then join into one mesh.  Vertex counts are read
        # before the join because it removes the source objects; join keeps
        # the vertex order of the source objects, so the counts map each
        # vertex range to its part's segment.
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
    except BaseException:
        _cleanup(set(bpy.data.objects) - pre_objs,
                 set(bpy.data.meshes) - pre_meshes, None)
        raise
    # the join already removed the source objects and their meshes; drop any
    # stray this call created (there should be none) without touching what
    # the file held before
    _cleanup(set(bpy.data.objects) - pre_objs, set(bpy.data.meshes) - pre_meshes,
             mesh_obj)
    return {'mesh': mesh_obj, 'joints': joints}