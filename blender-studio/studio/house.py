"""The floating island's little house (Blender 4.5, bpy/bmesh/mathutils only).

``build_house(island, seed=0)`` takes the dict returned by
``island.build_island(seed)`` (keys ``height`` and ``house_site``) and adds
exactly two mesh objects to the scene collection -- ``House`` (everything
that does not shine) and ``HouseGlow`` (the window panes and the lamp
glass) -- touching nothing else in the scene.  It returns::

    {'house': obj, 'glow': obj,
     'door': (x, y, z), 'facing': (dx, dy)}

``door`` is the middle of the doorstep at the threshold and ``facing`` a
unit vector pointing out of the door; the door looks towards the origin
(the meadow), within 10 degrees.

The house stands on the flat pad at ``house_site``, turned so its door
faces the origin.  It has a stone base sunk 3 to 20 cm into the ground
everywhere, chunky stones set into the base, plaster walls with visible
timber beams (corner posts, girders split around the openings, diagonal
braces), a steep slightly sagging gable roof covered with rows of separate
overlapping tiles in random sizes and colours, a chimney of stones with a
cap that goes through the roof, a closed plank door with frame, sill,
handle and hinges (opening at least 0.9 m wide and 1.95 m high), 3 or 4
windows on at least 2 sides with frame, cross bars, sill and a glowing
pane set back in the wall, a lamp on a bracket next to the door, two
stone steps that reach the ground, and three small things that tell a
story: a flower box under a side window, a barrel against the back wall
and a stack of firewood against a side wall.

Walls, base and small things stay inside a 1.5 m circle around the house
site, the steps reach at most 1.9 m out and the roof at most 1.75 m; the
total height is 2.9 to 4.2 m.  Every part touches another part or the
ground, overlapping by a few millimetres and never sharing a plane.

Same seed gives bit-identical meshes; different seeds change the
proportions, the tile pattern, the roof and door colours and the places
of chimney and small things.  Both objects together stay under 45,000
triangles.  All randomness comes from ``random.Random(seed * 3571 + 29)``.
The per-point colour attribute ``nd_tint`` (white where a part carries no
tint of its own) drives the ``plaster``, ``wood``, ``tiles`` and ``stone``
nature materials, so every tile, plank and stone can carry its own colour.
"""

import math
import random
import struct

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import geo, mats, nature_mats
from .uv import unwrap

__all__ = ["build_house"]

_ATTR_TINT = "nd_tint"

# material slots of the House object, in this order
_M_PLASTER, _M_WOOD, _M_TILES, _M_STONE = 0, 1, 2, 3
_M_FLOWER0, _M_FLOWER1, _M_FLOWER2, _M_LEAF, _M_METAL = 4, 5, 6, 7, 8
_M_BARK = 9

# ---------------------------------------------------------------- constants
_Z_WB = 0.16           # walls start this far above the ground
_X0 = 0.02             # the roof curve is flat within this of the ridge
_LIMIT_ROOF = 1.73     # roof corners, just inside the 1.75 task limit

_ROOF_FAMILIES = (
    # (name, hue range, sat range, val range, accent chance)
    ('terracotta', (0.02, 0.075), (0.58, 0.78), (0.58, 0.82), 0.06),
    ('slate', (0.55, 0.63), (0.14, 0.30), (0.38, 0.62), 0.05),
    ('moss', (0.22, 0.30), (0.24, 0.40), (0.42, 0.62), 0.05),
    ('patchwork', (0.0, 0.13), (0.42, 0.70), (0.46, 0.76), 0.10),
)

_DOOR_COLORS = (
    (0.36, 0.085, 0.070),   # barn red
    (0.055, 0.185, 0.095),  # forest green
    (0.075, 0.130, 0.290),  # deep navy
    (0.400, 0.250, 0.075),  # ochre
    (0.240, 0.100, 0.055),  # umber
    (0.340, 0.225, 0.110),  # warm tan
)

_FLOWER_COLORS = ((0.92, 0.70, 0.10), (0.88, 0.26, 0.32), (0.70, 0.52, 0.95))
_BEAM_TINT = (0.30, 0.195, 0.115)
_FRAME_TINT = (0.245, 0.155, 0.09)
_SILL_TINT = (0.36, 0.245, 0.14)
_STONE_BASE = (0.90, 0.88, 0.84)
_WHITE = (1.0, 1.0, 1.0)

# the glowing window panes and the lamp glass: warm amber, strength 15..25
_GLOW_WIN_COLOR = (1.0, 0.60, 0.26)
_GLOW_WIN_STRENGTH = 18.0
_GLOW_LAMP_COLOR = (1.0, 0.72, 0.40)
_GLOW_LAMP_STRENGTH = 22.0


# ------------------------------------------------------------ small helpers
def _f32(x):
    """Round to the float32 precision Blender stores, so merges are exact."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _hsv(h, s, v):
    """HSV to RGB (h in turns, s and v in 0..1)."""
    h = h % 1.0
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    return ((v, t, p), (q, v, p), (p, v, t),
            (p, q, v), (t, p, v), (v, p, q))[i]


def _mul(t, k):
    return (t[0] * k, t[1] * k, t[2] * k)


def _jitter(t, amt, rng):
    """Per-channel brightness and hue jitter of a tint."""
    k = 1.0 + rng.uniform(-amt, amt)
    return (max(0.0, t[0] * k * (1.0 + rng.uniform(-amt * 0.4, amt * 0.4))),
            max(0.0, t[1] * k * (1.0 + rng.uniform(-amt * 0.4, amt * 0.4))),
            max(0.0, t[2] * k * (1.0 + rng.uniform(-amt * 0.4, amt * 0.4))))


def _stone_tint(rng):
    br = rng.uniform(0.72, 1.28)
    return (br * rng.uniform(0.93, 1.07),
            br * rng.uniform(0.93, 1.07),
            br * rng.uniform(0.93, 1.07))


def _rot_axes(rx, ry, rz):
    """The three basis vectors of Rz(rz) @ Ry(ry) @ Rx(rx)."""
    R = (Matrix.Rotation(rz, 3, 'Z') @ Matrix.Rotation(ry, 3, 'Y')
         @ Matrix.Rotation(rx, 3, 'X'))
    return (Vector(R.col[0]), Vector(R.col[1]), Vector(R.col[2]))


def _axes_from(v1, v2):
    """Orthonormal axes with the first two given (the third is v1 x v2)."""
    a1 = Vector(v1).normalized()
    a3 = a1.cross(Vector(v2)).normalized()
    a2 = a3.cross(a1).normalized()
    return (a1, a2, a3)


# -------------------------------------------------------------------- plan
class _Plan:
    """Every parameter of one house, derived from the seed."""

    def __init__(self, seed, hx, hy, hz, height):
        rng = random.Random(seed * 3571 + 29)
        self.rng = rng
        self.ox, self.oy, self.oz = float(hx), float(hy), float(hz)
        self.height = height
        # the door looks towards the origin, well within 10 degrees
        self.theta = math.atan2(-hy, -hx) + rng.uniform(-0.085, 0.085)
        self.cos_t = math.cos(self.theta)
        self.sin_t = math.sin(self.theta)

        # ---- footprint and heights (local: ground z = 0, door towards +X)
        self.a = rng.uniform(0.78, 0.84)         # half depth (X, door side)
        self.b = rng.uniform(0.92, 1.00)         # half width (Y)
        self.t_wall = rng.uniform(0.09, 0.12)
        self.sink = rng.uniform(0.03, 0.20)      # base sink into the ground
        self.z_bt = rng.uniform(0.24, 0.26)      # base top = door threshold
        self.z_e = rng.uniform(2.50, 2.60)       # eave (wall top)
        self.ovh_x = rng.uniform(0.28, 0.36)
        room = math.sqrt(_LIMIT_ROOF ** 2 - (self.a + self.ovh_x) ** 2)
        self.ovh_y = rng.uniform(0.20, max(0.20, min(0.34, room - self.b)))
        self.x_e = self.a + self.ovh_x           # eave tip x (local)

        # ---- roof: steep and sagging; the surface crosses the wall top so
        # the slab bites a few centimetres into every wall; the ridge stays
        # inside the total height limits.  Resampled until it fits.
        span = self.x_e - _X0
        s_a = self.ovh_x / span
        for _ in range(400):
            slope = rng.uniform(0.75, 1.05)
            sag = rng.uniform(0.035, 0.085)
            t_slab = rng.uniform(0.055, 0.075)
            rise_c = slope * span
            z_e0 = (self.z_e + t_slab / 2.0 - rise_c * s_a
                    + sag * math.sin(math.pi * s_a))
            ridge = z_e0 + rise_c
            if 3.15 <= ridge <= 3.60:
                break
        else:
            raise ValueError("no roof plan fits (internal error)")
        self.t_slab = t_slab
        self.sag = sag
        self.z_e0 = z_e0                         # roof surface at the eave
        self.rise_c = rise_c
        self.ridge = ridge                       # surface at the ridge
        self.s0_tile = 0.14                      # first tile row centre x

        # ---- door
        self.y0 = rng.uniform(-0.16, 0.16)
        self.w_d = rng.uniform(0.93, 1.03)
        self.h_d = rng.uniform(1.99, 2.05)
        self.n_planks = rng.randint(5, 7)
        self.door_top = self.z_bt + self.h_d
        # the clear opening between the frame lips stays at least
        # 0.9 m wide and 1.95 m high for a 1.8 m robot
        assert self.w_d - 0.024 >= 0.90
        assert self.h_d - 0.029 >= 1.95
        # the door head must stay clear of the upper girder
        assert self.door_top + 0.045 < self.z_e - 0.1375
        assert self.z_e - 0.1375 > 2.35

        # ---- windows: one or two on the back wall, one on each side wall
        # (at least 3 windows on at least 2 sides, for every seed)
        self.win_backs = []
        n_back = 1 if rng.random() < 0.5 else 2
        if n_back == 1:
            self.win_backs.append((rng.uniform(-0.25, 0.25),
                                   rng.uniform(0.50, 0.60),
                                   rng.uniform(0.55, 0.68),
                                   rng.uniform(0.95, 1.25)))
        else:
            w2 = rng.uniform(0.42, 0.52)
            c = w2 / 2.0 + 0.10
            for sgn in (-1, 1):
                self.win_backs.append((sgn * c + rng.uniform(-0.03, 0.03),
                                       w2,
                                       rng.uniform(0.55, 0.68),
                                       rng.uniform(0.95, 1.25)))
        self.sides = [1, -1]
        self.win_side = {}
        for sy in self.sides:
            # |x_w| <= 0.05 and w <= 0.60 keep the frames clear of the
            # diagonal braces, which start at |u| = 0.45
            self.win_side[sy] = (rng.uniform(-0.05, 0.05),
                                 rng.uniform(0.50, 0.60),
                                 rng.uniform(0.55, 0.68),
                                 rng.uniform(0.95, 1.25))
        for w in self.win_backs + list(self.win_side.values()):
            # window head + frame below the upper girder
            assert w[3] + w[2] + 0.05 < self.z_e - 0.1375
        assert (abs(self.win_backs[0][0]) + self.win_backs[0][1] / 2.0
                + 0.06) < self.b - 0.10

        # ---- chimney on one roof slope
        self.chim_sigma = rng.choice((-1, 1))
        self.chim_x = rng.uniform(0.30, 0.60)
        self.chim_y = rng.uniform(-(self.b - 0.42), self.b - 0.42)
        surf = self.roof_z(self.chim_x)
        self.chim_cap = min(4.02,
                            max(self.ridge + rng.uniform(0.14, 0.32),
                                surf + 0.50))
        self.chim_n = max(4, min(9,
                                 int((self.chim_cap - 0.065 - surf + 0.02)
                                     / 0.12)))

        # ---- tiles
        self.tile_w = rng.uniform(0.20, 0.26)
        self.tile_gap = rng.uniform(0.011, 0.017)
        self.tile_th = rng.uniform(0.016, 0.024)
        self.tile_lift = rng.uniform(0.0035, 0.0050)
        self.n_rows = rng.randint(10, 13)
        self.tile_jit = rng.uniform(0.003, 0.006)

        # ---- lower girder height
        self.z_girder_lo = rng.uniform(1.00, 1.10)

        # ---- colours
        fam = _ROOF_FAMILIES[rng.randint(0, 3)]
        self.roof_fam = fam[0]
        self.roof_hr = fam[1]
        self.roof_h = rng.uniform(*fam[1])
        self.roof_s = rng.uniform(*fam[2])
        self.roof_v = rng.uniform(*fam[3])
        self.accent_p = fam[4] + 0.03
        self.door_color = _DOOR_COLORS[rng.randint(0, len(_DOOR_COLORS) - 1)]
        self.plaster_tint = (rng.uniform(0.96, 1.04),
                             rng.uniform(0.94, 1.02),
                             rng.uniform(0.90, 1.00))
        self.lamp_side = rng.choice((-1, 1))
        self.lamp_z = rng.uniform(1.92, 2.10)
        self.lamp_y = self.y0 + self.lamp_side * (self.w_d / 2.0 + 0.20)
        self.hinge_side = rng.choice((-1, 1))

        # ---- small things
        self.barrel_r = rng.uniform(0.19, 0.23)
        self.barrel_h = rng.uniform(0.46, 0.56)
        self.barrel_y = rng.uniform(-0.32, 0.32)
        self.wood_side = rng.choice((-1, 1))
        self.wood_rows = rng.randint(3, 5)
        self.flower_side = rng.choice(self.sides)
        self.flower_n = rng.randint(4, 6)

    # roof surface height at horizontal distance x from the ridge (x >= 0)
    def roof_z(self, x):
        x = min(max(float(x), _X0), self.x_e)
        s = (self.x_e - x) / (self.x_e - _X0)
        return self.z_e0 + self.rise_c * s - self.sag * math.sin(math.pi * s)

    def world(self, x, y, z):
        """Local (door towards +X) coordinates to world coordinates."""
        return (self.cos_t * x - self.sin_t * y + self.ox,
                self.sin_t * x + self.cos_t * y + self.oy,
                z + self.oz)

    def ground_local(self, x, y):
        """Ground height in local z (the flat pad is at local z = 0)."""
        wx, wy, _ = self.world(x, y, 0.0)
        h = self.height(wx, wy)
        return 0.0 if h is None else h - self.oz


# ----------------------------------------------------------------- mesh bin
class _Mesh:
    """Accumulates closed parts into one vertex/face list with material
    indices and per-point tints; both objects are created at the end."""

    def __init__(self):
        self.verts = []
        self.faces = []
        self.mat = []
        self.tint = []
        self.own = []
        self.parts = []      # names, one per added part
        self.pidx = []       # part index per vertex

    def add(self, verts, faces, mat_idx, tint, name='part'):
        off = len(self.verts)
        pid = len(self.parts)
        self.parts.append(name)
        self.verts.extend(verts)
        self.faces.extend(tuple(i + off for i in f) for f in faces)
        self.mat.extend([mat_idx] * len(faces))
        self.tint.extend([tuple(tint)] * len(verts))
        self.own.extend([name] * len(verts))
        self.pidx.extend([pid] * len(verts))

    def add_geo(self, name, ob, M, mat_idx, tint):
        """Steal the geometry of a fresh geo primitive, place it with M and
        merge it in; the temporary object and mesh are removed again."""
        verts = []
        for v in ob.data.vertices:
            p = M @ v.co
            verts.append((_f32(p.x), _f32(p.y), _f32(p.z)))
        faces = [tuple(p.vertices) for p in ob.data.polygons]
        mesh = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        self.add(verts, faces, mat_idx, tint, name)


def _box(mesh, name, center, size, mat_idx, tint, bevel=0.012, segments=1,
         axes=None):
    """A rounded (bevelled) box from the geo library, placed by an axes
    frame (default: world axes) and a centre."""
    ob = geo.rounded_box(name, size, bevel, segments=segments)
    if axes is None:
        M = Matrix.Translation(center)
    else:
        a1, a2, a3 = axes
        M = Matrix(((a1[0], a2[0], a3[0], center[0]),
                    (a1[1], a2[1], a3[1], center[1]),
                    (a1[2], a2[2], a3[2], center[2]),
                    (0.0, 0.0, 0.0, 1.0)))
    mesh.add_geo(name, ob, M, mat_idx, tint)


def _cyl(mesh, name, center, radius, depth, mat_idx, tint,
         segments=10, bevel=0.008, axes=None, radius_top=None):
    ob = geo.cylinder(name, radius, depth, segments=segments, bevel=bevel,
                      radius_top=radius_top)
    if axes is None:
        M = Matrix.Translation(center)
    else:
        a1, a2, a3 = axes
        M = Matrix(((a1[0], a2[0], a3[0], center[0]),
                    (a1[1], a2[1], a3[1], center[1]),
                    (a1[2], a2[2], a3[2], center[2]),
                    (0.0, 0.0, 0.0, 1.0)))
    mesh.add_geo(name, ob, M, mat_idx, tint)


# ------------------------------------------------------------- roof helpers
def _roof_profile(plan, n=9):
    """The top surface profile of the roof solid, from the +X eave tip over
    the flat ridge to the -X eave tip, as (x, z) points."""
    pts = []
    x_e = plan.x_e
    # +X slope, from the eave tip to the single ridge point (the roof
    # surface is flat within _X0 of the ridge, so both slopes meet exactly
    # at (0, ridge)); the ridge beam hides the seam
    for i in range(n + 1):
        x = x_e - i * x_e / n
        pts.append((x, plan.roof_z(x)))
    # -X slope, from the ridge point to the eave tip
    for i in range(1, n + 1):
        x = -i * x_e / n
        pts.append((x, plan.roof_z(-x)))
    return pts


def _add_roof_slab(mesh, plan, tint):
    """One closed solid for both slopes: the profile swept across y with a
    vertical thickness.  The ridge beam hides the ridge seam."""
    pts = _roof_profile(plan)
    y0 = -(plan.b + plan.ovh_y)
    y1 = plan.b + plan.ovh_y
    t = plan.t_slab
    verts = []
    for (x, z) in pts:
        verts.append((x, y0, z))
        verts.append((x, y1, z))
    m = len(pts)
    for (x, z) in pts:
        verts.append((x, y0, z - t))
        verts.append((x, y1, z - t))
    faces = []

    def ti(i):
        return 2 * i

    def tj(i):
        return 2 * i + 1

    def bi(i):
        return 2 * m + 2 * i

    def bj(i):
        return 2 * m + 2 * i + 1

    for i in range(m - 1):
        faces.append((ti(i), tj(i), tj(i + 1), ti(i + 1)))       # top
        faces.append((bi(i), bi(i + 1), bj(i + 1), bj(i)))       # bottom
        # the side strips: no quads on the vertical ridge steps, whose four
        # corners would be collinear (zero-area faces)
        if abs(pts[i + 1][0] - pts[i][0]) > 1e-9:
            faces.append((ti(i), bi(i), bi(i + 1), ti(i + 1)))   # side y0
            faces.append((tj(i), bj(i), bj(i + 1), tj(i + 1)))   # side y1
    # end caps at the two eave tips (rings around the rim, no bowties)
    faces.append((ti(0), tj(0), bj(0), bi(0)))
    faces.append((ti(m - 1), bi(m - 1), bj(m - 1), tj(m - 1)))
    mesh.add(verts, faces, _M_WOOD, tint)


def _slope_frame(plan, sigma, x):
    """(P, t, n) at the roof surface: point P (y = 0), unit downhill tangent
    t and unit outward normal n of the slope ``sigma`` at horizontal
    distance x from the ridge."""
    h = 2e-3
    z0 = plan.roof_z(x - h)
    z1 = plan.roof_z(x + h)
    dzdx = (z1 - z0) / (2.0 * h)          # dz/d(x distance) < 0, downhill
    # downhill direction: sigma * x horizontally, and dzdx vertically (the
    # surface falls the same way on both slopes)
    t = Vector((sigma, 0.0, dzdx)).normalized()
    n = Vector((-t.z, 0.0, t.x))
    if n.z < 0.0:
        n = -n
    P = Vector((sigma * x, 0.0, plan.roof_z(x)))
    return P, t, n


def _tile_tint(plan, rng):
    """One tile colour from the seed's palette, with per-tile variation and
    the occasional accent tile."""
    if plan.roof_fam == 'patchwork':
        h = rng.uniform(*plan.roof_hr)
    else:
        h = plan.roof_h + rng.uniform(-0.028, 0.028)
    s = min(1.0, plan.roof_s * rng.uniform(0.80, 1.20))
    v = plan.roof_v * rng.uniform(0.76, 1.26)
    if rng.random() < plan.accent_p:
        v *= rng.choice((0.55, 1.45))
    return _hsv(h, s, min(1.0, v))


# ------------------------------------------------------------------- parts
def _add_base(mesh, plan):
    """The stone base plinth, sunk into the ground, with chunky stones set
    into its faces."""
    rng = plan.rng
    a, b = plan.a + 0.07, plan.b + 0.07
    j = lambda: rng.uniform(-0.025, 0.025)   # noqa: E731
    outline = [(-a + j(), -b + j()),
               (j(), -b + rng.uniform(-0.02, 0.02)),
               (a + j(), -b + j()),
               (a + rng.uniform(-0.02, 0.02), j()),
               (a + j(), b + j()),
               (j(), b + rng.uniform(-0.02, 0.02)),
               (-a + j(), b + j()),
               (-a + rng.uniform(-0.02, 0.02), j())]
    depth = plan.z_bt + plan.sink
    ob = geo.extrude_polygon('base', outline, depth, bevel=0.025)
    M = Matrix.Translation((0.0, 0.0, (plan.z_bt - plan.sink) / 2.0))
    mesh.add_geo('base', ob, M, _M_STONE, _STONE_BASE)

    # stones set into the back and side faces; the front face is covered by
    # the door sill and the steps
    for (axis, sigma) in (('x', -1), ('y', 1), ('y', -1)):
        face = (plan.a if axis == 'x' else plan.b) + 0.07
        half = (plan.b if axis == 'x' else plan.a) + 0.05
        lo, hi = -half + 0.14, half - 0.14
        placed = []
        for _ in range(9):
            tl = rng.uniform(0.16, 0.30)
            if hi - lo < tl + 0.04:
                continue
            t = rng.uniform(lo + tl / 2.0, hi - tl / 2.0)
            if any(abs(t - q) < (tl + q_l) / 2.0 + 0.02
                   for (q, q_l) in placed):
                continue
            placed.append((t, tl))
            if len(placed) >= 6:
                break
            th = rng.uniform(0.09, 0.16)
            zc = rng.uniform(0.03, max(0.04, plan.z_bt - 0.02 - th / 2.0))
            dep = 0.11
            if axis == 'x':
                center = (sigma * (face - 0.035), t, zc)
                size = (dep, tl, th)
                axes = _rot_axes(0.0, rng.uniform(-0.05, 0.05),
                                 rng.uniform(-0.06, 0.06))
            else:
                center = (t, sigma * (face - 0.035), zc)
                size = (tl, dep, th)
                axes = _rot_axes(rng.uniform(-0.05, 0.05), 0.0,
                                 rng.uniform(-0.06, 0.06))
            _box(mesh, 'base_stone', center, size, _M_STONE,
                 _stone_tint(rng), bevel=0.015, axes=axes)


def _wall_panels(u0, u1, z0, z1, openings, ext=0.02, wall_no=0):
    """Split a wall rectangle into panels around rectangular openings
    (ua, ub, za, zb).  Panels reach 2 cm past their interior joints so that
    neighbours overlap far beyond the bevel of each edge (no groove line
    at the joint); panels at the wall ends are not extended.  Every panel
    carries a small depth stagger (0, 0.8 or 1.6 mm towards the outside)
    that differs from its neighbours, so overlapping faces never lie in
    one plane.  Returns a list of (ua, ub, za, zb, stagger) panels."""
    cuts = sorted({u0, u1} | {e for o in openings for e in (o[0], o[1])
                               if u0 < e < u1})
    out = []
    for i in range(len(cuts) - 1):
        ua, ub = cuts[i], cuts[i + 1]
        mid = 0.5 * (ua + ub)
        hit = None
        for o in openings:
            if o[0] < mid < o[1]:
                hit = o
                break
        if ua > u0 + 1e-9:
            ua -= ext
        if ub < u1 - 1e-9:
            ub += ext
        # depth stagger and a tiny height jitter, cycling over the panels:
        # neighbours in u, in z and above/below an opening all get different
        # planes, so no two panels ever share one; the stagger cycles over
        # four values, the height jitter alternates, so neither the flat
        # faces nor the 45 degree bevel faces at a joint (which mix the two)
        # land on a neighbour's plane; every wall starts 5 mm deeper than
        # the previous one, so bevels of two walls never meet either
        # stagger and height jitter cycle per appended panel (an opening
        # column consumes two of them), so every pair of panels that
        # overlaps in plan differs in both
        if hit is None:
            k = len(out)
            out.append((ua, ub, z0 + (k % 3) * 0.004,
                        z1 - (k % 3) * 0.004,
                        (k % 4) * 0.007, 0.008 + (k % 3) * 0.003))
        else:
            if hit[2] > z0 + 1e-6:
                k = len(out)
                out.append((ua, ub, z0 + (k % 3) * 0.004,
                            hit[2] - 0.0008,
                            (k % 4) * 0.007, 0.008 + (k % 3) * 0.003))
            if hit[3] < z1 - 1e-6:
                k = len(out)
                out.append((ua, ub, hit[3] - ext,
                            z1 - (k % 3) * 0.004,
                            (k % 4) * 0.007, 0.008 + (k % 3) * 0.003))
    return out


_WALLS = {}   # filled by build_house: name -> (axis, sigma, d)
_LAST_PART_NAMES = None   # (house part names, glow part names), per build


def _wall_box(mesh, name, wall, ua, ub, oa, ob, za, zb, mat_idx, tint,
              bevel=0.010, axes=None):
    """A box on a wall: ``wall`` is (axis, sigma, d); u spans [ua, ub] along
    the wall (y on x-walls, x on y-walls), o spans [oa, ob] outward from the
    face at distance d, z spans [za, zb]."""
    axis, sigma, d = wall
    if axis == 'x':
        center = (sigma * (d + 0.5 * (oa + ob)), 0.5 * (ua + ub),
                  0.5 * (za + zb))
        size = (ob - oa, ub - ua, zb - za)
    else:
        center = (0.5 * (ua + ub), sigma * (d + 0.5 * (oa + ob)),
                  0.5 * (za + zb))
        size = (ub - ua, ob - oa, zb - za)
    _box(mesh, name, center, size, mat_idx, tint, bevel=bevel, axes=axes)


def _openings(plan):
    """Opening rectangles per wall: front door, back and side windows."""
    op = {'px': [], 'nx': [], 'py': [], 'ny': []}
    op['px'].append((plan.y0 - plan.w_d / 2.0, plan.y0 + plan.w_d / 2.0,
                     plan.z_bt, plan.door_top))
    for (y_bw, w_w, h_w, z_s) in plan.win_backs:
        op['nx'].append((y_bw - w_w / 2.0, y_bw + w_w / 2.0, z_s, z_s + h_w))
    for sy in plan.sides:
        x_w, w2, h2, z2 = plan.win_side[sy]
        op['py' if sy > 0 else 'ny'].append(
            (x_w - w2 / 2.0, x_w + w2 / 2.0, z2, z2 + h2))
    return op


def _add_walls(mesh, plan):
    rng = plan.rng
    op = _openings(plan)
    for wi, (name, wall) in enumerate(_WALLS.items()):
        axis, sigma, d = wall
        # the front/back walls stop 1 cm short of the side walls' inner
        # faces: at the corners the two wall bands then never overlap in
        # plan, so no face of one lies in the plane of a face of the other
        lim = plan.b - plan.t_wall - 0.013 if axis == 'x' else plan.a
        u0, u1 = (-lim, lim)
        t_w = (wi - 1.5) * 0.002
        roll = _rot_axes(0.0, t_w, 0.0) if axis == 'x' \
            else _rot_axes(t_w, 0.0, 0.0)
        for (ua, ub, za, zb, stag, bev) in _wall_panels(
                u0, u1, _Z_WB, plan.z_e, op[name], wall_no=wi):
            _wall_box(mesh, 'wall', wall, ua, ub, -plan.t_wall + stag, stag,
                      za, zb, _M_PLASTER, _jitter(plan.plaster_tint, 0.05,
                      rng), bevel=bev, axes=roll)


def _girt_spans(u0, u1, openings, margin=0.10):
    """Wall stretches for a girder at any height, split around the openings
    (only their u ranges matter)."""
    ivs = sorted((max(u0, o[0] - margin), min(u1, o[1] + margin))
                 for o in openings)
    spans = []
    cur = u0
    for (va, vb) in ivs:
        if va > cur:
            spans.append((cur, va))
        cur = max(cur, vb)
    if cur < u1:
        spans.append((cur, u1))
    return [(s, e) for (s, e) in spans if e - s > 0.08]


def _add_beams(mesh, plan):
    rng = plan.rng
    a, b, z_e = plan.a, plan.b, plan.z_e
    op = _openings(plan)
    beam_t = _jitter(_BEAM_TINT, 0.07, rng)

    # corner posts, a little crooked
    for sx in (1, -1):
        for sy in (1, -1):
            axes = _rot_axes(rng.uniform(-0.020, 0.020),
                             rng.uniform(-0.020, 0.020),
                             rng.uniform(-0.016, 0.016))
            _box(mesh, 'post',
                 (sx * (a - 0.035), sy * (b - 0.035), (z_e + plan.z_bt) / 2.0),
                 (0.115, 0.115, z_e + 0.06 - plan.z_bt + 0.03),
                 _M_WOOD, beam_t, bevel=0.012, axes=axes)

    # girders: a lower one split around the openings, an upper one full;
    # thick, hand-set beams, slightly crooked along their length
    z_hi = z_e - 0.095
    for (name, wall) in _WALLS.items():
        axis, sigma, d = wall
        lim = (b - plan.t_wall - 0.013) if axis == 'x' else a
        u0, u1 = (-lim + 0.03, lim - 0.03)
        for zc, spans in ((plan.z_girder_lo,
                           _girt_spans(u0, u1, op[name])),
                          (z_hi, [(u0, u1)])):
            for (s0, s1) in spans:
                tl = rng.uniform(0.012, 0.022)
                if axis == 'x':
                    axes = _rot_axes(rng.uniform(-tl, tl), 0.0,
                                     rng.uniform(-tl * 0.6, tl * 0.6))
                else:
                    axes = _rot_axes(0.0, rng.uniform(-tl, tl),
                                     rng.uniform(-tl * 0.6, tl * 0.6))
                _wall_box(mesh, 'girder', wall, s0, s1, -0.025, 0.05,
                          zc - 0.0575, zc + 0.0575, _M_WOOD,
                          _jitter(_BEAM_TINT, 0.07, rng), bevel=0.010,
                          axes=axes)

    # diagonal braces on both side walls, running from the upper girder at
    # the corner post down to the lower girder, beam to beam; they stay
    # clear of the window frames (|u| <= 0.41 there)
    for sy in (1, -1):
        for sx in (1, -1):
            Ax = sx * (a - 0.035)
            Bx = sx * 0.45
            Az = z_e - 0.16
            Bz = plan.z_girder_lo + 0.03
            d = Vector((Bx - Ax, 0.0, Bz - Az))
            length = d.length + 0.16
            axes = _axes_from(d.normalized(), Vector((0.0, sy, 0.0)))
            _box(mesh, 'brace', ((Ax + Bx) / 2.0, sy * (b + 0.013),
                                 (Az + Bz) / 2.0),
                 (length, 0.06, 0.09), _M_WOOD,
                 _jitter(_BEAM_TINT, 0.07, rng), bevel=0.010, axes=axes)


def _add_gables(mesh, plan):
    rng = plan.rng
    a, b, z_e = plan.a, plan.b, plan.z_e
    for sy in (1, -1):
        # the triangular gable prism, standing on the side wall
        outline = [(-(a + 0.02), z_e - 0.06), (a + 0.02, z_e - 0.06),
                   (0.0, plan.ridge - 0.03)]
        ob = geo.extrude_polygon('gable', outline, 0.09, bevel=0.012)
        # a slight turn about Z keeps the gable caps from ever lying in a
        # wall face's plane (the corners stay hidden by roof and post)
        M = (Matrix.Translation((0.0, sy * (b - 0.041), 0.0))
             @ Matrix.Rotation(0.02, 4, 'Z')
             @ Matrix.Rotation(math.pi / 2.0, 4, 'X'))
        mesh.add_geo('gable', ob, M, _M_PLASTER,
                     _jitter(plan.plaster_tint, 0.05, rng))
        # the gable post
        _box(mesh, 'gable_post',
             (0.0, sy * (b - 0.0125), (z_e - 0.04 + plan.ridge - 0.09) / 2.0),
             (0.075, 0.055, plan.ridge - 0.09 - (z_e - 0.04)),
             _M_WOOD, _jitter(_BEAM_TINT, 0.07, rng), bevel=0.010,
             axes=_rot_axes(0.0, 0.0, rng.uniform(-0.012, 0.012)))
        _add_bargeboard(mesh, plan, sy)


def _add_bargeboard(mesh, plan, sy):
    """The rake trim along one roof edge over the gable: a slim curved
    strip that follows the roof curve and caps the raw ends of the outer
    tile column, standing a little proud of the slab edge."""
    rng = plan.rng
    x0, x1 = 0.10, plan.x_e - 0.02
    n = 8
    yc = sy * (plan.b + plan.ovh_y - 0.012)
    y0, y1 = yc - 0.022, yc + 0.022
    # tall enough to cap the lifted tile ends of the lowest rows, which
    # stand up to about 0.06 m proud of the roof surface near the eave
    top = [(x0 + (x1 - x0) * i / n,
            plan.roof_z(x0 + (x1 - x0) * i / n) + 0.100)
           for i in range(n + 1)]
    bot = [(x, z - 0.150) for (x, z) in top]
    verts = []
    for (x, z) in top:
        verts.append((x, y0, z))
        verts.append((x, y1, z))
    m = len(top)
    for (x, z) in bot:
        verts.append((x, y0, z))
        verts.append((x, y1, z))
    faces = []

    def ti(i):
        return 2 * i

    def tj(i):
        return 2 * i + 1

    def bi(i):
        return 2 * m + 2 * i

    def bj(i):
        return 2 * m + 2 * i + 1

    for i in range(m - 1):
        faces.append((ti(i), tj(i), tj(i + 1), ti(i + 1)))
        faces.append((bi(i), bi(i + 1), bj(i + 1), bj(i)))
        faces.append((ti(i), bi(i), bi(i + 1), ti(i + 1)))
        faces.append((tj(i), bj(i), bj(i + 1), tj(i + 1)))
    faces.append((ti(0), tj(0), bj(0), bi(0)))
    faces.append((ti(m - 1), bi(m - 1), bj(m - 1), tj(m - 1)))
    mesh.add(verts, faces, _M_WOOD, _jitter(_BEAM_TINT, 0.06, rng))


def _add_ridge_beam(mesh, plan):
    rng = plan.rng
    _box(mesh, 'ridge_beam', (0.0, 0.0, plan.ridge + 0.02),
         (0.13, 2.0 * (plan.b + plan.ovh_y) - 0.12, 0.15),
         _M_WOOD, _jitter(_BEAM_TINT, 0.06, rng), bevel=0.012,
         axes=_rot_axes(0.0, rng.uniform(-0.008, 0.008),
                        rng.uniform(-0.006, 0.006)))


def _add_tiles(mesh, plan):
    """Rows of tiles along the eaves (courses).  Every second row is shifted
    by half a tile and ends in half tiles, so the joints of neighbouring
    rows never line up; each tile is a little turned, lifted or shorter, and
    each row stands a little above the row below it, so the lower edge of a
    tile reads as a small step with a shadow."""
    rng = plan.rng
    y_span = 2.0 * (plan.b + plan.ovh_y) - 0.06
    n_cols = max(6, int(round(y_span / (plan.tile_w + plan.tile_gap))))
    pitch = y_span / n_cols
    x_start = plan.s0_tile
    x_end = plan.x_e - 0.14
    step = (x_end - x_start) / (plan.n_rows - 1)
    yhat = Vector((0.0, 1.0, 0.0))
    hw = (pitch - plan.tile_gap) / 2.0
    for sigma in (1, -1):
        for r in range(plan.n_rows):
            x_r = x_start + r * step
            za = plan.roof_z(x_r - step / 2.0)
            zb = plan.roof_z(x_r + step / 2.0)
            chord = math.hypot(step, zb - za)
            L = chord * 1.60 + 0.012
            # the cells of this row: whole tiles, or a half tile at each end
            cells = []
            if r % 2:
                cells.append((-y_span / 2.0, hw))
                pos = -y_span / 2.0 + hw + plan.tile_gap
                for _ in range(n_cols - 1):
                    cells.append((pos, pitch))
                    pos += pitch
                cells.append((y_span / 2.0 - hw, hw))
            else:
                pos = -y_span / 2.0
                for _ in range(n_cols):
                    cells.append((pos, pitch))
                    pos += pitch
            for ci, (p0, cw) in enumerate(cells):
                y_c = p0 + 0.5 * cw + rng.uniform(-1.0, 1.0) * plan.tile_jit
                # the width follows the cell so every gap stays the small
                # random width, never a wide open joint
                w_i = cw - plan.tile_gap * rng.uniform(
                    0.7, 1.4) if cw >= pitch * 0.75 else \
                    cw - plan.tile_gap * rng.uniform(0.35, 0.5)
                L_i = L * (1.0 + rng.uniform(-0.06, 0.06))
                if rng.random() < 0.12:
                    L_i *= 0.88            # a tile cut a little shorter
                # every tile sinks the same 12 mm into the slab and stands a
                # little higher or lower along the row: the lift steps are
                # fixed quantised values, so no two tiles (or a tile and the
                # slab) ever share a plane
                lift_i = (ci % 5) * 0.003
                if rng.random() < 0.15:
                    lift_i += 0.0045
                th_i = plan.tile_th * (1.0 + rng.uniform(-0.06, 0.06))
                # the along-slope jitter cycles with the tile index, so two
                # tiles with the same lift and turn never share a plane
                x_j = x_r + (ci % 3 - 1) * 0.002
                P, t, n = _slope_frame(plan, sigma, x_j)
                center = P + n * (th_i / 2.0 - 0.010 + lift_i) \
                    + yhat * y_c
                alpha = rng.uniform(-1.0, 1.0) * 0.030
                # the roll cycles between two clearly different turns, so no
                # tile face is parallel enough to a neighbour's (or to the
                # slab's) to lie in its plane
                beta = 0.024 + (ci % 2) * 0.028 + rng.uniform(-0.004, 0.004)
                R = (Matrix.Rotation(beta, 3, 'Y')
                     @ Matrix.Rotation(alpha, 3, n))
                axes = (R @ t, R @ yhat, R @ n)
                _box(mesh, 'tile', center, (L_i, w_i, th_i), _M_TILES,
                     _tile_tint(plan, rng), bevel=0.005, segments=1,
                     axes=axes)


def _add_chimney(mesh, plan):
    """A wedge whose bottom follows the roof surface and whose top is
    horizontal, then a stack of upright stones and the cap."""
    rng = plan.rng
    sigma = plan.chim_sigma
    xc, yc = plan.chim_x, plan.chim_y
    # ---- the wedge (raw geometry: tilted bottom, horizontal top)
    hx, hy = 0.185, 0.170
    def zb(x):
        return plan.roof_z(x) - 0.03
    z_top = zb(xc - hx) + 0.07      # above the highest bottom corner
    x0, x1 = xc - hx, xc + hx
    y0, y1 = yc - hy, yc + hy
    vb = [(x0, y0, zb(x0)), (x1, y0, zb(x1)), (x1, y1, zb(x1)),
          (x0, y1, zb(x0))]
    vt = [(x0, y0, z_top), (x1, y0, z_top), (x1, y1, z_top),
          (x0, y1, z_top)]
    verts = [(sigma * p[0], p[1], p[2]) for p in vb + vt]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    # darker than the stones above: it reads as the flashing the stack
    # rises from, not as one more pale block
    mesh.add(verts, faces, _M_STONE, _mul(_stone_tint(rng), 0.62))

    # ---- the upright stones: chunky blocks of different size, courses of
    # one or two stones with offset joints, never a row of same boxes
    z0 = z_top - 0.025
    z_stack_top = plan.chim_cap - 0.065
    n_up = plan.chim_n
    hh = (z_stack_top - z0) / n_up
    assert hh > 0.045
    hs = [hh * rng.uniform(0.70, 1.30) for _ in range(n_up)]
    fac = (z_stack_top - z0) / sum(hs)
    z = z0
    last_rz = 0.0
    last = (0.24, 0.24, sigma * xc, yc, z_stack_top)
    for k in range(n_up):
        h_k = hs[k] * fac
        sh = h_k + 0.016                 # bites into the course below/above
        cz = z + h_k / 2.0
        # offset joints: each course shifts against the one below
        cx = sigma * xc + rng.uniform(-0.022, 0.022)
        cy = yc + rng.uniform(-0.022, 0.022)
        rz = rng.uniform(-0.09, 0.09)
        last_rz = rz
        sy_s = rng.uniform(0.17, 0.26)
        if rng.random() < 0.45:
            # two stones side by side, of different width
            sx_tot = rng.uniform(0.21, 0.29)
            f = rng.uniform(0.38, 0.62)
            s1 = sx_tot * f - 0.004
            s2 = sx_tot * (1.0 - f) - 0.004
            axes = _rot_axes(rng.uniform(-0.015, 0.015),
                             rng.uniform(-0.015, 0.015), rz)
            u_ax = Vector((math.cos(rz), math.sin(rz), 0.0))
            _box(mesh, 'chim_stone', (cx - u_ax.x * (s2 + 0.004) / 2.0,
                                      cy - u_ax.y * (s2 + 0.004) / 2.0, cz),
                 (s1, sy_s * rng.uniform(0.85, 1.05), sh), _M_STONE,
                 _stone_tint(rng), bevel=0.014, axes=axes)
            _box(mesh, 'chim_stone', (cx + u_ax.x * (s1 + 0.004) / 2.0,
                                      cy + u_ax.y * (s1 + 0.004) / 2.0, cz),
                 (s2, sy_s * rng.uniform(0.85, 1.05), sh), _M_STONE,
                 _stone_tint(rng), bevel=0.014, axes=axes)
            last = (s1 + s2 + 0.008, sy_s, cx, cy, cz + sh / 2.0)
        else:
            sx_tot = rng.uniform(0.20, 0.28)
            axes = _rot_axes(rng.uniform(-0.015, 0.015),
                             rng.uniform(-0.015, 0.015), rz)
            _box(mesh, 'chim_stone', (cx, cy, cz),
                 (sx_tot, sy_s, sh), _M_STONE, _stone_tint(rng),
                 bevel=0.014, axes=axes)
            last = (sx_tot, sy_s, cx, cy, cz + sh / 2.0)
        z += h_k

    # ---- the cap, a darker slab of its own
    sx, sy, cx, cy, cz = last
    axes = _rot_axes(0.0, 0.0, last_rz)
    cap_t = _mul(_stone_tint(rng), 0.72)
    _box(mesh, 'chim_cap', (cx, cy, plan.chim_cap - 0.035),
         (sx + 0.10, sy + 0.10, 0.07), _M_STONE, cap_t,
         bevel=0.013, axes=axes)


def _add_door(mesh, plan):
    rng = plan.rng
    wall = _WALLS['px']
    a, y0, w_d = plan.a, plan.y0, plan.w_d
    z_bt, door_top = plan.z_bt, plan.door_top
    yl, yr = y0 - w_d / 2.0, y0 + w_d / 2.0
    door_c = plan.door_color
    fr_t = _mul(door_c, 0.55)
    fr_t = (fr_t[0] * rng.uniform(0.95, 1.05),
            fr_t[1] * rng.uniform(0.95, 1.05),
            fr_t[2] * rng.uniform(0.95, 1.05))

    # frame: jambs and head, proud of the wall
    _wall_box(mesh, 'door_jamb', wall, yl - 0.075, yl + 0.012,
              -0.062, 0.042, z_bt - 0.03, door_top + 0.035,
              _M_WOOD, fr_t, bevel=0.010)
    _wall_box(mesh, 'door_jamb', wall, yr - 0.012, yr + 0.075,
              -0.062, 0.042, z_bt - 0.03, door_top + 0.035,
              _M_WOOD, fr_t, bevel=0.010)
    _wall_box(mesh, 'door_head', wall, yl - 0.067, yr + 0.067,
              -0.060, 0.044, door_top - 0.04, door_top + 0.04,
              _M_WOOD, fr_t, bevel=0.010)
    # the sill at the threshold
    _wall_box(mesh, 'door_sill', wall, yl - 0.09, yr + 0.09,
              -0.050, 0.06, z_bt - 0.05, z_bt + 0.014,
              _M_WOOD, _jitter(_SILL_TINT, 0.06, rng), bevel=0.008)

    # the closed plank door, set back in the opening
    W = w_d - 0.030
    gap = 0.004
    fracs = [rng.uniform(0.85, 1.18) for _ in range(plan.n_planks)]
    tot = sum(fracs)
    widths = [(W - (plan.n_planks - 1) * gap) * f / tot for f in fracs]
    x_d1 = a - 0.035
    x_d0 = a - 0.077
    z0 = z_bt + 0.012
    z1 = door_top - 0.012
    cursor = y0 - W / 2.0
    for i in range(plan.n_planks):
        jit = rng.uniform(-0.0035, 0.0035)
        kb = rng.uniform(0.93, 1.07)
        tint = (max(0.0, door_c[0] * kb), max(0.0, door_c[1] * kb),
                max(0.0, door_c[2] * kb))
        _wall_box(mesh, 'door_plank', wall, cursor, cursor + widths[i],
                  x_d0 - a, x_d1 + jit - a, z0, z1,
                  _M_WOOD, tint, bevel=0.005)
        cursor += widths[i] + gap

    # a backing board closes the gaps between the planks
    _wall_box(mesh, 'door_back', wall, y0 - W / 2.0 - 0.004,
              y0 + W / 2.0 + 0.004, x_d0 - 0.014 - a, x_d0 + 0.002 - a,
              z0 - 0.004, z1 + 0.004, _M_WOOD, _mul(door_c, 0.70),
              bevel=0.006)

    # two rails across the planks
    rail_t = _mul(door_c, 0.50)
    for zc in (z0 + 0.30 * (z1 - z0), z0 + 0.72 * (z1 - z0)):
        _wall_box(mesh, 'door_rail', wall, y0 - W / 2.0 - 0.002,
                  y0 + W / 2.0 + 0.002, x_d0 + 0.006 - a, x_d1 + 0.016 - a,
                  zc - 0.055, zc + 0.055, _M_WOOD, rail_t, bevel=0.006)

    # the handle, on the side opposite the hinges
    s_h = -plan.hinge_side
    y_h = y0 + s_h * (w_d / 2.0 - 0.10)
    z_h = z_bt + 1.02
    _box(mesh, 'handle_plate', (x_d1 + 0.004, y_h, z_h),
         (0.028, 0.085, 0.05), _M_METAL, _WHITE, bevel=0.006)
    _cyl(mesh, 'handle_stem', (x_d1 + 0.038, y_h, z_h), 0.011, 0.046,
         _M_METAL, _WHITE, segments=8, bevel=0.004,
         axes=((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
    ob = geo.capsule('handle_knob', 0.026, 0.052, segments=10, rings=5)
    mesh.add_geo('handle_knob', ob,
                 Matrix.Translation((x_d1 + 0.064, y_h, z_h)),
                 _M_METAL, _WHITE)

    # two strap hinges with knuckles, on the hinge side
    s = plan.hinge_side
    y_edge = y0 + s * w_d / 2.0
    ua, ub = sorted((y_edge - s * 0.105, y_edge + s * 0.055))
    for z_hh in (z_bt + 0.38, door_top - 0.42):
        _wall_box(mesh, 'hinge', wall, ua, ub, x_d1 - 0.006 - a,
                  x_d1 + 0.020 - a, z_hh - 0.028, z_hh + 0.028,
                  _M_METAL, _WHITE, bevel=0.005)
        _cyl(mesh, 'hinge_knuckle',
             (x_d1 + 0.008, y_edge + s * 0.004, z_hh), 0.015, 0.075,
             _M_METAL, _WHITE, segments=8, bevel=0.004)


def _add_window(mesh, glow, plan, wall_name, wspec, win_no, glow_mat):
    """Frame, cross bars, sill board on the wall; the recessed glowing pane
    goes to the glow mesh."""
    rng = plan.rng
    wall = _WALLS[wall_name]
    u_c, w, z0, z1 = wspec
    u_c = u_c + (win_no % 3 - 1) * 0.0015
    fr_t = _jitter(_FRAME_TINT, 0.08, rng)
    # trim backs, each on its own plane, all in front of the pane
    _wall_box(mesh, 'win_jamb', wall, u_c - w / 2.0 - 0.06,
              u_c - w / 2.0 + 0.015, -0.050, 0.038, z0 - 0.06, z1 + 0.045,
              _M_WOOD, fr_t, bevel=0.008)
    _wall_box(mesh, 'win_jamb', wall, u_c + w / 2.0 - 0.015,
              u_c + w / 2.0 + 0.06, -0.050, 0.038, z0 - 0.06, z1 + 0.045,
              _M_WOOD, fr_t, bevel=0.008)
    # every trim board stands a little proud of the next, so no two of
    # them share a plane where they overlap at the frame corners
    _wall_box(mesh, 'win_head', wall, u_c - w / 2.0 - 0.052,
              u_c + w / 2.0 + 0.052, -0.046, 0.040, z1 - 0.035, z1 + 0.05,
              _M_WOOD, fr_t, bevel=0.008)
    _wall_box(mesh, 'win_rail', wall, u_c - w / 2.0 - 0.052,
              u_c + w / 2.0 + 0.052, -0.052, 0.036, z0 - 0.055, z0 + 0.015,
              _M_WOOD, fr_t, bevel=0.008)
    # cross bars, a little in front of the pane
    zc = 0.5 * (z0 + z1)
    _wall_box(mesh, 'win_bar_v', wall, u_c - 0.017, u_c + 0.017,
              -0.047, -0.014, z0 - 0.012, z1 + 0.012,
              _M_WOOD, fr_t, bevel=0.004)
    _wall_box(mesh, 'win_bar_h', wall, u_c - w / 2.0 - 0.012,
              u_c + w / 2.0 + 0.012, -0.043, -0.010, zc - 0.017,
              zc + 0.017, _M_WOOD, fr_t, bevel=0.004)
    # the sill board, tilted slightly down towards the outside.  The box
    # axes follow the wall: width along the wall (u), depth outward (o),
    # thickness up (z); on x-walls the depth is the first size component,
    # so the axes order swaps there, otherwise the sill turns 90 degrees
    # and sticks out of the wall like a perch.
    axis, sigma, d = wall
    u_hat = Vector((0.0, 1.0, 0.0)) if axis == 'x' else Vector((1.0, 0.0, 0.0))
    o_hat = Vector((sigma, 0.0, 0.0)) if axis == 'x' \
        else Vector((0.0, sigma, 0.0))
    R = Matrix.Rotation(0.06, 3, u_hat)
    if (R @ o_hat).z > 0.0:
        R = Matrix.Rotation(-0.06, 3, u_hat)
    if axis == 'x':
        a1, a2 = R @ o_hat, sigma * u_hat
    else:
        a1, a2 = u_hat, R @ o_hat
    axes = (a1, a2, a1.cross(a2).normalized())
    _wall_box(mesh, 'win_sill', wall, u_c - w / 2.0 - 0.08,
              u_c + w / 2.0 + 0.08, -0.015, 0.075, z0 - 0.055, z0 - 0.012,
              _M_WOOD, _jitter(_SILL_TINT, 0.06, rng), bevel=0.007,
              axes=axes)
    # the glowing pane, set back in the wall
    _wall_box(glow, 'win_pane', wall, u_c - w / 2.0 + 0.006,
              u_c + w / 2.0 - 0.006, -0.072, -0.054, z0 + 0.006, z1 - 0.006,
              glow_mat, _WHITE, bevel=0.004)


def _add_lamp(mesh, glow, plan, glow_mat):
    wall = _WALLS['px']
    a = plan.a
    y_l = plan.lamp_y
    z_br = plan.lamp_z
    # wall plate, arm and strut
    _wall_box(mesh, 'lamp_plate', wall, y_l - 0.045, y_l + 0.045,
              -0.018, 0.018, z_br - 0.13, z_br + 0.13,
              _M_METAL, _WHITE, bevel=0.006)
    _wall_box(mesh, 'lamp_arm', wall, y_l - 0.017, y_l + 0.017,
              -0.012, 0.25, z_br - 0.017, z_br + 0.017,
              _M_METAL, _WHITE, bevel=0.006)
    A = Vector((a + 0.005, 0.0, z_br - 0.115))
    B = Vector((a + 0.185, 0.0, z_br - 0.014))
    d = B - A
    axes = _axes_from(d.normalized(), Vector((0.0, 1.0, 0.0)))
    _box(mesh, 'lamp_strut', ((A.x + B.x) / 2.0, y_l, (A.z + B.z) / 2.0),
         (d.length + 0.05, 0.026, 0.026), _M_METAL, _WHITE, bevel=0.005,
         axes=axes)
    # the lantern under the arm end
    x_l = a + 0.215
    _cyl(mesh, 'lamp_cap', (x_l, y_l, z_br + 0.0025), 0.115, 0.075,
         _M_METAL, _WHITE, segments=8, bevel=0.005, radius_top=0.0)
    for (dx, dy) in ((0.045, 0.045), (0.045, -0.045),
                     (-0.045, 0.045), (-0.045, -0.045)):
        _box(mesh, 'lamp_post', (x_l + dx, y_l + dy, z_br - 0.10),
             (0.016, 0.016, 0.138), _M_METAL, _WHITE, bevel=0.004)
    _box(mesh, 'lamp_bottom', (x_l, y_l, z_br - 0.178),
         (0.115, 0.115, 0.022), _M_METAL, _WHITE, bevel=0.005)
    _box(glow, 'lamp_glass', (x_l, y_l, z_br - 0.103),
         (0.082, 0.082, 0.146), glow_mat, _WHITE, bevel=0.004)


def _add_steps(mesh, plan):
    rng = plan.rng
    a, y0, z_bt = plan.a, plan.y0, plan.z_bt
    # the upper step: the doorstep in front of the door; its top sits
    # 4 mm under the base top, so the two never share a plane
    _box(mesh, 'step_up', (a + 0.16, y0, (z_bt - 0.034) / 2.0),
         (0.48, plan.w_d + 0.32, z_bt + 0.030 - 0.004), _M_STONE,
         _stone_tint(rng), bevel=0.015)
    # the lower step: its bottom follows the ground under the whole footprint
    xs0, xs1 = a + 0.32, a + 0.76
    gmin = 0.0
    for ix in range(5):
        x = xs0 + (xs1 - xs0) * ix / 4.0
        for iy in range(5):
            y = y0 - 0.55 + 1.10 * iy / 4.0
            gmin = min(gmin, plan.ground_local(x, y))
    bot = gmin - 0.035
    top = z_bt - 0.13
    assert top - bot > 0.05
    _box(mesh, 'step_low', ((xs0 + xs1) / 2.0, y0, (bot + top) / 2.0),
         (xs1 - xs0, 1.10, top - bot), _M_STONE, _stone_tint(rng),
         bevel=0.015)


def _add_barrel(mesh, plan):
    rng = plan.rng
    r_b, h_b = plan.barrel_r, plan.barrel_h
    x_c = -(plan.a + r_b - 0.03)
    y_c = plan.barrel_y
    tint = (rng.uniform(0.38, 0.46), rng.uniform(0.26, 0.32),
            rng.uniform(0.15, 0.20))
    prof = []
    npt = 9
    for i in range(npt):
        t = i / (npt - 1.0)
        prof.append((r_b * (0.80 + 0.20 * math.sin(math.pi * t)),
                     -0.03 + t * h_b))
    r_top, z_top = prof[-1]
    prof[-1] = (r_top, z_top - 0.013)
    prof.append((r_top - 0.013, z_top))
    ob = geo.lathe('barrel', prof, segments=12)
    mesh.add_geo('barrel', ob, Matrix.Translation((x_c, y_c, 0.0)),
                 _M_WOOD, tint)
    for t in (0.26, 0.74):
        z = -0.03 + t * h_b
        r_t = r_b * (0.80 + 0.20 * math.sin(math.pi * t))
        ob = geo.torus('hoop', r_t + 0.008, 0.016, major_segments=14,
                       minor_segments=6)
        mesh.add_geo('hoop', ob, Matrix.Translation((x_c, y_c, z)),
                     _M_METAL, _WHITE)


def _add_firewood(mesh, plan):
    """A wood pile against the side wall: rows of split logs lying along the
    wall, each upper row seated in the hollow of the row below, so the round
    cut ends show at both ends of the pile."""
    rng = plan.rng
    sy = plan.wood_side
    b = plan.b
    r0 = rng.uniform(0.048, 0.060)
    z = 0.0
    for k, n_log in enumerate((4, 3, 2)):
        r = r0 * rng.uniform(0.92, 1.08)
        zc = (r - 0.012) if k == 0 else z + 1.55 * r + 0.004
        for i in range(n_log):
            l = rng.uniform(0.40, 0.55)
            xc = rng.uniform(-0.05, 0.05)
            yc = sy * (b - 0.012) + sy * (k * 0.95 + i * 1.9) * r
            tilt = _rot_axes(rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03),
                             rng.uniform(-0.02, 0.02))
            axes = (tilt[1], tilt[2], tilt[0])   # the log lies along X
            _cyl(mesh, 'log', (xc, yc, zc), r, l, _M_BARK,
                 _jitter((0.34, 0.235, 0.145), 0.10, rng), segments=9,
                 bevel=0.008, axes=axes)
        z = zc


def _add_flowerbox(mesh, plan):
    rng = plan.rng
    sy = plan.flower_side
    wall = _WALLS['py' if sy > 0 else 'ny']
    x_w, w, h, z_s = plan.win_side[sy]
    # the box hangs under the window sill
    _wall_box(mesh, 'flower_box', wall, x_w - (w + 0.10) / 2.0,
              x_w + (w + 0.10) / 2.0, -0.02, 0.17, z_s - 0.185, z_s - 0.035,
              _M_WOOD, _jitter(_SILL_TINT, 0.08, rng), bevel=0.010)
    # flowers: a stem and a round head each
    y_out = sy * (plan.b + 0.09)
    for i in range(plan.flower_n):
        x_f = x_w + rng.uniform(-1, 1) * (w / 2.0 - 0.03)
        h_st = rng.uniform(0.10, 0.17)
        tilt = _rot_axes(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15),
                         0.0)
        z_base = z_s - 0.07
        z_top = z_base + h_st
        _cyl(mesh, 'stem', (x_f, y_out, (z_base + z_top) / 2.0),
             0.006, h_st + 0.03, _M_LEAF, _WHITE, segments=6, bevel=0.002,
             axes=tilt)
        r_h = rng.uniform(0.026, 0.040)
        mat = _M_FLOWER0 + (i % 3)
        ob = geo.capsule('head', r_h, r_h * 2.0, segments=8, rings=4)
        mesh.add_geo('head', ob,
                     Matrix.Translation((x_f, y_out, z_top + r_h * 0.4)),
                     mat, _WHITE)

# ------------------------------------------------------------ finalisation
def _finish(mesh, name, mat_list):
    """Create the mesh object from a _Mesh bin: recalculate outward normals,
    assign the materials per face, write the nd_tint attribute, unwrap."""
    data = bpy.data.meshes.new(name + "_mesh")
    data.from_pydata(mesh.verts, [], mesh.faces)
    data.update()
    bm = bmesh.new()
    try:
        bm.from_mesh(data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(data)
    finally:
        bm.free()
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    for i, p in enumerate(data.polygons):
        p.material_index = mesh.mat[i]
    for m in mat_list:
        data.materials.append(m)
    attr = data.color_attributes.new(name=_ATTR_TINT, type='FLOAT_COLOR',
                                     domain='POINT')
    for i, t in enumerate(mesh.tint):
        attr.data[i].color = (t[0], t[1], t[2], 1.0)
    # which part every vertex belongs to: tests check parts against each
    # other (no two parts sharing a plane of faces)
    pattr = data.attributes.new(name='nd_part', type='INT', domain='POINT')
    for i, p in enumerate(mesh.pidx):
        pattr.data[i].value = p
    unwrap(obj)
    return obj


def _remove_all(objs):
    for ob in objs:
        m = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if m.users == 0:
            bpy.data.meshes.remove(m)


# --------------------------------------------------------------------- API
def build_house(island, seed=0):
    """Build the house for ``seed``; see the module docstring."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    try:
        site = island['house_site']
        height = island['height']
        hx, hy, hz = float(site[0]), float(site[1]), float(site[2])
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError(
            f"island must be the dict returned by build_island: {exc}")

    global _WALLS, _LAST_PART_NAMES
    plan = _Plan(seed, hx, hy, hz, height)
    # the side walls stand 4 mm inside the front/back wall faces, so no two
    # wall faces are ever coplanar at the corners (no flickering faces)
    _WALLS = {'px': ('x', 1, plan.a),
              'nx': ('x', -1, plan.a),
              'py': ('y', 1, plan.b - 0.004),
              'ny': ('y', -1, plan.b - 0.004)}

    m_plaster = nature_mats.make('plaster', seed=seed)
    m_wood = nature_mats.make('wood', seed=seed)
    m_tiles = nature_mats.make('tiles', seed=seed)
    m_stone = nature_mats.make('stone', seed=seed)
    m_bark = nature_mats.make('bark', seed=seed)
    m_leaf = nature_mats.make('leaves', seed=seed)
    m_flower = [nature_mats.make('flower', seed=seed,
                                 name=f'house_flower{seed}_{i}', color=c)
                for i, c in enumerate(_FLOWER_COLORS)]
    m_metal = mats.make('dark_metal', seed=seed)
    m_glow_w = mats.make('glow', name=f'house_glow_win{seed}', seed=seed,
                         color=_GLOW_WIN_COLOR, strength=_GLOW_WIN_STRENGTH)
    m_glow_l = mats.make('glow', name=f'house_glow_lamp{seed}', seed=seed,
                         color=_GLOW_LAMP_COLOR,
                         strength=_GLOW_LAMP_STRENGTH)
    house_mats = [m_plaster, m_wood, m_tiles, m_stone,
                  m_flower[0], m_flower[1], m_flower[2], m_leaf, m_metal,
                  m_bark]
    glow_mats = [m_glow_w, m_glow_l]

    house = _Mesh()
    glow = _Mesh()
    created = []
    try:
        _add_base(house, plan)
        _add_walls(house, plan)
        _add_beams(house, plan)
        _add_gables(house, plan)
        _add_roof_slab(house, plan, _BEAM_TINT)
        _add_ridge_beam(house, plan)
        _add_tiles(house, plan)
        _add_chimney(house, plan)
        _add_door(house, plan)
        for wi, (c, w, h, z_s) in enumerate(plan.win_backs):
            _add_window(house, glow, plan, 'nx', (c, w, z_s, z_s + h), wi,
                        0)
        for si, sy in enumerate(plan.sides):
            c, w, h, z_s = plan.win_side[sy]
            _add_window(house, glow, plan, 'py' if sy > 0 else 'ny',
                        (c, w, z_s, z_s + h), si + 1, 0)
        _add_lamp(house, glow, plan, 1)
        _add_steps(house, plan)
        _add_barrel(house, plan)
        _add_firewood(house, plan)
        _add_flowerbox(house, plan)
        created.append(_finish(house, 'House', house_mats))
        created.append(_finish(glow, 'HouseGlow', glow_mats))
        _LAST_PART_NAMES = (list(house.parts), list(glow.parts))
    except Exception:
        _remove_all(created)
        raise

    # place the house: rotate around Z by theta, then translate to the site
    M = (Matrix.Translation((hx, hy, hz))
         @ Matrix.Rotation(plan.theta, 4, 'Z'))
    for ob in created:
        co = []
        for v in ob.data.vertices:
            p = M @ v.co
            co.extend((p.x, p.y, p.z))
        ob.data.vertices.foreach_set('co', co)
        ob.data.update()

    dx, dy, dz = plan.world(plan.a + 0.16, plan.y0, plan.z_bt)
    return {'house': created[0], 'glow': created[1],
            'door': (dx, dy, dz),
            'facing': (plan.cos_t, plan.sin_t)}
