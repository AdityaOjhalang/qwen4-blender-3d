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


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _loft(name, stations, exponent, segments=24):
    """Closed loft through horizontal superellipse cross sections.

    ``stations`` runs bottom to top as (z, yc, half_width, half_depth); the
    outline at each station is the superellipse
    ``x = w * sign(c) * |c|**(2/n)``, ``y = yc + d * sign(s) * |s|**(2/n)``
    with ``c = cos t``, ``s = sin t``.  Flat caps close the two ends."""
    exp = 2.0 / exponent
    verts = []
    faces = []
    rings = []
    for (z, yc, w, d) in stations:
        ring = []
        for k in range(segments):
            t = 2.0 * math.pi * k / segments
            c = math.cos(t)
            s = math.sin(t)
            x = w * math.copysign(abs(c) ** exp, c)
            y = yc + d * math.copysign(abs(s) ** exp, s)
            ring.append(len(verts))
            verts.append((x, y, z))
        rings.append(ring)
    for k in range(len(rings) - 1):
        e0, e1 = rings[k], rings[k + 1]
        for i in range(segments):
            faces.append((e0[i], e0[(i + 1) % segments],
                          e1[(i + 1) % segments], e1[i]))
    faces.append(tuple(reversed(rings[0])))
    faces.append(tuple(rings[-1]))
    return geo._finalize(name, verts, faces)


def _patch(name, surf, u0, u1, v0, v1, nu, nv, off_in, off_out, ref):
    """Closed shell patch of a parametric surface ``surf(u, v) -> (x, y, z)``
    over ``u in [u0, u1]``, ``v in [v0, v1]`` (nu x nv grid).  The outer
    layer sits ``off_out`` metres along the surface normal, the inner layer
    ``off_in`` (negative reaches into the body it hugs); a rim band closes
    the boundary.  ``ref`` is a function orienting the normal: it is flipped
    when it disagrees with ``ref(point)``."""
    eps = 1e-4
    verts = []
    faces = []
    idx_out = [[0] * nu for _ in range(nv)]
    idx_in = [[0] * nu for _ in range(nv)]
    for j in range(nv):
        v = v0 + (v1 - v0) * j / (nv - 1)
        for i in range(nu):
            u = u0 + (u1 - u0) * i / (nu - 1)
            p = surf(u, v)
            du = _sub(surf(u + eps, v), surf(u - eps, v))
            dv = _sub(surf(u, v + eps), surf(u, v - eps))
            n = _normv(_cross(du, dv))
            if _dot(n, ref(p)) < 0.0:
                n = _scale(n, -1.0)
            idx_out[j][i] = len(verts)
            verts.append(_add(p, _scale(n, off_out)))
            idx_in[j][i] = len(verts)
            verts.append(_add(p, _scale(n, off_in)))
    for j in range(nv - 1):
        for i in range(nu - 1):
            faces.append((idx_out[j][i], idx_out[j][i + 1],
                          idx_out[j + 1][i + 1], idx_out[j + 1][i]))
            faces.append((idx_in[j][i], idx_in[j + 1][i],
                          idx_in[j + 1][i + 1], idx_in[j][i + 1]))
    # rim band around the boundary loop
    bnd = [(0, i) for i in range(nu - 1)]
    bnd += [(j, nu - 1) for j in range(nv - 1)]
    bnd += [(nv - 1, i) for i in range(nu - 1, 0, -1)]
    bnd += [(j, 0) for j in range(nv - 1, 0, -1)]
    for k in range(len(bnd)):
        j0, i0 = bnd[k]
        j1, i1 = bnd[(k + 1) % len(bnd)]
        faces.append((idx_out[j0][i0], idx_out[j1][i1],
                      idx_in[j1][i1], idx_in[j0][i0]))
    return geo._finalize(name, verts, faces)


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

# the torso: loft stations (z, y centre, half width, half depth) from the
# waist up to the collar.  The shoulders are about 1.5 times the waist and
# the whole chest bows a little forward (-Y) with rounded sections.
_TORSO = [(1.170, 0.004, 0.145, 0.104),
          (1.240, 0.003, 0.144, 0.103),
          (1.310, -0.004, 0.166, 0.113),
          (1.380, -0.010, 0.192, 0.123),
          (1.440, -0.011, 0.213, 0.129),
          (1.475, -0.011, 0.180, 0.118)]
_TORSO_N = 3.2


def _torso_at(z):
    """Interpolated (yc, w, d) of the torso surface at height z, clamped to
    the first and last station."""
    st = _TORSO
    if z <= st[0][0]:
        return st[0][1], st[0][2], st[0][3]
    if z >= st[-1][0]:
        return st[-1][1], st[-1][2], st[-1][3]
    for i in range(len(st) - 1):
        z0, yc0, w0, d0 = st[i]
        z1, yc1, w1, d1 = st[i + 1]
        if z0 <= z <= z1:
            f = (z - z0) / (z1 - z0)
            return (yc0 + f * (yc1 - yc0), w0 + f * (w1 - w0),
                    d0 + f * (d1 - d0))


def _torso_front(u, v):
    """Point of the torso front surface at (x, z) = (u, v)."""
    yc, w, d = _torso_at(v)
    t = min(0.999, abs(u) / w)
    y = yc - d * (1.0 - t ** _TORSO_N) ** (1.0 / _TORSO_N)
    return (u, y, v)


def _front_ref(pt):
    return (0.0, -1.0, 0.0)


def _build_body(B, p, joints, mirror):
    """Hips, spine, chest, neck and head; ``mirror`` maps (x, y, z) to the
    mirrored side (identity for the left side, x -> -x for the right)."""
    glow = p['glow']

    # ---- hips: a pelvis bowl that narrows down between the legs (a rounded
    #      V), belt, hip balls at the sides, hazard panel and a cable per
    #      side that starts inside the pelvis and ends inside the hip ball
    pelvis = _loft("pelvis", [(0.990, 0.000, 0.150, 0.108),
                              (0.955, 0.002, 0.147, 0.106),
                              (0.920, 0.004, 0.130, 0.098),
                              (0.885, 0.004, 0.105, 0.085),
                              (0.855, 0.002, 0.072, 0.065),
                              (0.835, 0.000, 0.048, 0.050)], 3.0,
                   segments=28)
    B.add(pelvis, 'hips', 'main')
    belt = geo.torus("belt", 0.150, 0.022, major_segments=40,
                     minor_segments=12)
    B.add(belt, 'hips', 'dark', loc=(0, 0.002, 0.988), scale=(1.0, 0.74, 1.0))
    for s in (-1, 1):
        ball = geo.capsule("hip_ball", 0.058, 0.116, segments=16, rings=6)
        B.add(ball, 'hips', 'dark', loc=mirror((s * 0.095, 0.0, 0.865)))
    panel = geo.rounded_box("hip_panel", (0.10, 0.03, 0.075), 0.012)
    B.add(panel, 'hips', 'hazard', loc=(0, -0.098, 0.94))
    # hip cable: a socket boss on the pelvis side and one on the front of
    # the hip ball; the cable curves between the two boss centres
    for s in (-1, 1):
        p1 = mirror((s * 0.135, -0.035, 0.945))
        p2 = mirror((s * 0.142, -0.062, 0.912))
        p3 = mirror((s * 0.118, -0.052, 0.876))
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
        B.add(bolt, 'hips', 'bare', loc=mirror((s * 0.100, -0.090, 0.965)),
              rot=(math.radians(90), 0, 0))

    # ---- spine: narrow waist column
    waist = geo.lathe("waist", [(0.0, 0.985), (0.075, 0.985), (0.083, 1.03),
                                (0.079, 1.09), (0.093, 1.155),
                                (0.093, 1.185), (0.0, 1.185)],
                      segments=24)
    B.add(waist, 'spine', 'dark')

    # ---- chest: one shaped torso lofted through superellipse sections
    #      (wider at the shoulders than at the waist, rounded and slightly
    #      forward at the chest, big edges throughout), a collar ring at
    #      the neck, two mirrored chest plates that follow the torso shape
    #      with a thin gap and a glowing strip between them, shoulders,
    #      backpack, vents and one arm cable per side
    torso = _loft("torso", _TORSO, _TORSO_N, segments=28)
    B.add(torso, 'chest', 'main')
    collar = geo.torus("collar", 0.058, 0.014, major_segments=24,
                       minor_segments=8)
    B.add(collar, 'chest', 'dark', loc=(0, 0, 1.487))
    # two mirrored chest plates as curved panels on the torso front, with
    # a thin gap between them and a glow strip seated in that gap
    for s in (-1, 1):
        plate = _patch("chest_plate", _torso_front,
                       s * 0.014, s * 0.092, 1.275, 1.415,
                       9, 7, -0.004, 0.010, _front_ref)
        B.add(plate, 'chest', 'main')
    strip = _patch("chest_strip", _torso_front, -0.006, 0.006,
                   1.285, 1.405, 5, 7, -0.004, 0.006, _front_ref)
    B.add(strip, 'chest', 'glow')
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
                  loc=mirror((s * 0.146, -0.01, 1.235 + i * 0.035)),
                  rot=(0, math.radians(12 * s), 0))
        # arm cable: socket boss on the chest side, socket boss on the
        # shoulder ball, cable bowing between them, both ends inside the
        # bosses
        boss1 = geo.cylinder("cable_socket", 0.016, 0.034, segments=12)
        B.add(boss1, 'chest', 'dark', loc=mirror((s * 0.140, -0.042, 1.240)),
              rot=(0, math.radians(90), 0))
        boss2 = geo.cylinder("cable_socket", 0.014, 0.030, segments=12)
        B.add(boss2, 'chest', 'dark', loc=mirror((s * 0.190, -0.040, 1.365)),
              rot=(0, math.radians(90), 0))
        pts = [mirror((s * 0.140, -0.042, 1.240)),
               mirror((s * 0.172, -0.075, 1.300)),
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

    # visor: one large panel on the FRONT only, about 60 % of the head wide
    # and 40 % tall, hugging the skull curve and ending in rounded corners
    # before the ears; a slightly larger dark patch just behind it reads as
    # a thin frame the visor is set into
    vz_half = 0.40 * hbz
    phi_max = math.asin(0.60)

    def corner_f(t):
        """1 across the middle of the visor, rounded corners over the
        outer 45 % of its height."""
        c = 0.55
        a = abs(t)
        if a <= c:
            return 1.0
        q = (a - c) / (1.0 - c)
        return max(0.15, math.sqrt(max(0.0, 1.0 - q * q)))

    def head_patch(kw, kh):
        def surf(s, t):
            z = zc + t * vz_half * kh
            r = skull_r(z)
            phi = s * phi_max * kw * corner_f(t)
            return (r * math.sin(phi), -0.85 * r * math.cos(phi), z)
        return surf

    def radial(pt):
        return (pt[0], pt[1], 0.0)

    frame = _patch("visor_frame", head_patch(1.14, 1.14), -1.0, 1.0,
                   -1.0, 1.0, 13, 9, -0.014, 0.003, radial)
    B.add(frame, 'head', 'dark')
    visor = _patch("visor", head_patch(1.0, 1.0), -1.0, 1.0,
                   -1.0, 1.0, 13, 9, -0.006, 0.0095, radial)
    B.add(visor, 'head', 'visor')
    # eyes: two bigger oval lights, symmetric, clearly on the visor
    z_eye = zc + 0.05 * hbz
    phi_e = math.radians(21.0)
    r_e = skull_r(z_eye) + 0.004
    for s in (-1, 1):
        eye = geo.capsule("eye", 0.026, 0.052, segments=16, rings=7)
        B.add(eye, 'head', 'glow',
              loc=(s * r_e * math.sin(phi_e),
                   -0.85 * r_e * math.cos(phi_e) - 0.003,
                   z_eye),
              scale=(1.0, 0.55, 0.85))
    # head lamp: housing plus glowing lens, tilted down-forward, above the
    # visor frame
    lamp_z = 1.775
    lamp_dir = _normv((0, -0.55, 0.835))
    lamp_q = _quat_z(lamp_dir)
    housing = geo.cylinder("lamp_housing", 0.030, 0.05, segments=14,
                           bevel=0.006)
    B.add(housing, 'head', 'dark', loc=(0, -0.078, lamp_z),
          rot=lamp_q.to_euler())
    lens = geo.cylinder("lamp_lens", 0.022, 0.014, segments=14, bevel=0.004)
    lens_loc = _add((0, -0.078, lamp_z), _scale(lamp_dir, 0.026))
    B.add(lens, 'head', 'glow', loc=lens_loc, rot=lamp_q.to_euler())
    # ear pods at the middle of the sides, at the height of the visor
    for s in (-1, 1):
        pod = geo.cylinder("ear_pod", 0.034, 0.032, segments=18, bevel=0.008)
        B.add(pod, 'head', 'dark',
              loc=mirror((s * (skull_r(zc) - 0.004), 0.004, zc)),
              rot=(0, math.radians(90), 0))
    # the back of the head stays smooth, with one small detail on it
    back_vent = geo.rounded_box("head_back_vent", (0.08, 0.024, 0.05), 0.010)
    B.add(back_vent, 'head', 'dark',
          loc=(0, 0.85 * skull_r(1.615) - 0.005, 1.615))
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
    # the shin cuff is clearly wider than the shin everywhere inside its
    # band (shin r <= 0.062 there, cuff r 0.070) and reaches down over the
    # boot top, so the two meet in clean circles, never at a grazing angle
    cuff_c = _add(ankle, _scale(d_shin, 0.045))
    cuff = geo.cylinder("shin_cuff", 0.070, 0.090, segments=20, bevel=0.006)
    B.add(cuff, 'shin' + sfx, 'dark', loc=cuff_c, rot=_align_z(d_shin))
    for sz in (-1, 1):
        bolt = geo.cylinder("knee_bolt", 0.007, 0.009, segments=6)
        B.add(bolt, 'shin' + sfx, 'bare',
              loc=_add(knee, mirror((0.0, -0.082, sz * 0.018))),
              rot=(math.radians(90), 0, 0))

    # boot: a lofted foot shape - rounded toe, sloped instep, heel and an
    # ankle area - standing on a flat sole with its bottom on z = 0.  One
    # clean accent toe cap, lower than the ankle, and a heel pad.  The
    # shin cuff ends well above the boot top, so no jagged meeting edge.
    bl = p['boot_len']
    y_toe = -0.170 * bl / 0.255
    ax, ay = ankle[0], ankle[1]
    sole = _loft("sole", [(0.0, ay - 0.048, 0.064, 0.119),
                          (0.035, ay - 0.046, 0.062, 0.116)], 3.0,
                 segments=28)
    B.add(sole, 'foot' + sfx, 'rubber', loc=(ax, 0, 0))
    boot = _loft("boot", [(0.030, ay - 0.046, 0.061, 0.114),
                          (0.055, ay - 0.040, 0.060, 0.106),
                          (0.085, ay - 0.022, 0.056, 0.090),
                          (0.115, ay - 0.006, 0.051, 0.072),
                          (0.145, ay + 0.002, 0.046, 0.058),
                          (0.162, ay + 0.002, 0.043, 0.052)], 3.0,
                 segments=24)
    B.add(boot, 'foot' + sfx, 'dark', loc=(ax, 0, 0))
    toe = geo.capsule("toe_cap", 0.045, 0.090, segments=20, rings=8)
    B.add(toe, 'foot' + sfx, 'accent',
          loc=(ax, ay + y_toe + 0.048, 0.052), scale=(0.98, 1.0, 0.62))
    heel = geo.rounded_box("heel_pad", (0.075, 0.032, 0.055), 0.012)
    B.add(heel, 'foot' + sfx, 'dark', loc=(ax, ay + 0.068, 0.055))
    aball = geo.capsule("ankle_ball", 0.042, 0.084, segments=16, rings=6)
    B.add(aball, 'foot' + sfx, 'dark', loc=ankle)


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