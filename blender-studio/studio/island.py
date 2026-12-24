"""The floating island: terrain, rocks and water (Blender 4.5, bpy/bmesh/
mathutils only).

``build_island(seed=0)`` builds one island and links exactly three mesh
objects to the scene collection -- ``Island`` (terrain), ``Rocks`` and
``Water`` -- touching nothing else in the scene.  Same seed gives
bit-identical meshes; different seeds give clearly different islands.

The island: an irregular (never circular) top about 16 m wide with a flat
meadow of 3 m radius around the origin at z = 0, gentle hills of 1 to 2 m
around it, a pond with a shore, a stream valley that runs from the pond to
the edge and a house pad on the opposite side of the meadow from the pond.
The rim is broken rock; below it the island tapers into a rugged rock mass
6 to 10 m deep with ledges, big facets and a few deep lobes that hang
lower than their neighbours.  Rocks are 25 to 60 boulders of very different
size in natural groups (rim, pond shore, foot of the hills), each partly
sunk into the ground, none in the meadow.  Water is one open surface: the
flat pond meeting the ground all around at the shore, the short stream in
its valley, and a waterfall that drops over the rim and thins out 3 to 5 m
below.

Returned dict::

    {'terrain': obj, 'rocks': obj, 'water': obj,
     'height': callable(x, y) -> ground height or None outside the island,
     'pond': {'center': (x, y), 'radius': r, 'level': z},
     'house_site': (x, y, z), 'seed': seed}

``height`` agrees with the terrain mesh within 1 cm (the mesh samples it
densely).  All randomness comes from ``random.Random(seed)``; nothing else
in the scene is touched.
"""

import math
import random

import bmesh
import bpy

from .uv import unwrap

__all__ = ["build_island"]

# ---------------------------------------------------------------- constants
N_ANG = 224          # outline samples (and top-grid columns)
N_RING = 58          # radial rings of the top surface
N_BOT = 7            # underside rings between the rim and the tip
MEADOW_R = 3.0       # flat meadow radius around the origin
PAD_R = 1.5          # flat house-pad radius (flat within this radius)
PAD_BLEND = 3.0      # the pad blends back into the terrain here


# ------------------------------------------------------------- small tools
def _smoothstep(t):
    """Quintic smoothstep: 0 and 1 at the ends with zero first and second
    derivative there, so blended features stay gently curved."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * t * (6.0 * t * t - 15.0 * t + 10.0)


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _seg_closest(px, py, ax, ay, bx, by):
    """(s, dist2) of the closest point on segment AB to P."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 1e-18:
        return 0.0, (px - ax) ** 2 + (py - ay) ** 2
    s = _clamp(((px - ax) * dx + (py - ay) * dy) / L2, 0.0, 1.0)
    qx, qy = ax + dx * s, ay + dy * s
    return s, (px - qx) ** 2 + (py - qy) ** 2


def _path_dist(x, y, path):
    """(t, u): parameter along the polyline (0..1) and distance to it."""
    best = None
    m = len(path) - 1
    for i in range(m):
        s, d2 = _seg_closest(x, y, path[i][0], path[i][1],
                             path[i + 1][0], path[i + 1][1])
        if best is None or d2 < best[1]:
            best = (s, d2, i)
    s, d2, i = best
    return (i + s) / m, math.sqrt(d2)


# ------------------------------------------------------------------- plan
class _Plan:
    """Every parameter of one island, derived from a single seed."""

    def __init__(self, seed):
        rng = random.Random(seed * 7919 + 13)
        self.seed = seed
        # ---- outline: irregular, never a circle
        self.ca = [(rng.uniform(-math.pi, math.pi),
                    rng.uniform(0.05, 0.10),
                    rng.uniform(0.0, 2.0 * math.pi)) for _ in range(3)]
        R0 = rng.uniform(7.9, 8.6)
        self.step = 2.0 * math.pi / N_ANG
        radii = []
        for i in range(N_ANG):
            a = i * self.step
            r = R0
            for (am, amp, ph) in self.ca:
                r *= 1.0 + amp * math.sin(2.0 * a + ph) \
                        + 0.6 * amp * math.sin(3.0 * a + 2.0 * ph)
            radii.append(r)
        # uniform scale so the top is 14 to 18 m wide (target near 16 m),
        # with a modest floor on the radius so the rim stays far enough out
        # that a house pad always fits; the angular modulation still makes
        # the outline irregular.  The floor changes the extent, so the
        # scale is refined until the floored outline hits the target.
        target = rng.uniform(15.6, 16.4)
        k = target / max(max(r * math.cos(i * self.step)
                             for i, r in enumerate(radii))
                         - min(r * math.cos(i * self.step)
                               for i, r in enumerate(radii)),
                         max(r * math.sin(i * self.step)
                             for i, r in enumerate(radii))
                         - min(r * math.sin(i * self.step)
                               for i, r in enumerate(radii)))
        for _ in range(3):
            xs = [max(r * k, 7.9) * math.cos(i * self.step)
                  for i, r in enumerate(radii)]
            ys = [max(r * k, 7.9) * math.sin(i * self.step)
                  for i, r in enumerate(radii)]
            ext = max(max(xs) - min(xs), max(ys) - min(ys))
            k *= target / ext
        self.out = [(max(r * k, 7.9) * math.cos(i * self.step),
                     max(r * k, 7.9) * math.sin(i * self.step))
                    for i, r in enumerate(radii)]
        # ---- pond angle first: the hills stay out of the sector opposite
        # the pond, so the house site on that side is reachable on foot
        pa = rng.uniform(0.0, 2.0 * math.pi)
        ah0 = pa + math.pi
        # ---- gentle hills around the meadow
        self.hills = []
        n_h = rng.randint(3, 5)
        a0 = rng.uniform(0.0, 2.0 * math.pi)
        for i in range(n_h):
            a = a0 + 2.0 * math.pi * i / n_h + rng.uniform(-0.35, 0.35)
            d = rng.uniform(5.0, 6.6)
            da = abs((a - ah0 + math.pi) % (2.0 * math.pi) - math.pi)
            sup = _smoothstep((da - 0.5) / 0.8)
            self.hills.append((d * math.cos(a), d * math.sin(a),
                               rng.uniform(1.1, 1.9) * max(sup, 0.12),
                               rng.uniform(1.7, 2.3)))
        # ---- pond: far enough from the meadow that it stays intact,
        # small enough that the whole shore ring stays on the island
        self.pond_ang = pa
        self.sway = rng.uniform(-0.20, 0.20)
        re_pa = self._chord_r(pa)
        rp = _clamp(rng.uniform(1.35, 1.9), 1.2, (re_pa - 3.5) / 2.0)
        dc = rp + 3.33
        self.pond_c = (dc * math.cos(pa), dc * math.sin(pa))
        self.pond_r = rp
        self.pond_level = -0.06
        self.pond_depth = rng.uniform(0.45, 0.65)
        # ---- stream: from the pond centre to just inside the rim, along
        # the direction where the rim leaves the most room
        pd = dc
        best = None
        for j in range(48):
            cand = pa + (j - 24) * (2.0 * math.pi / 48.0)
            re = self._chord_r(cand)
            room = re - pd - self.pond_r
            if best is None or room > best[0]:
                best = (room, cand, re)
        _, self.a_stream, re_edge = best
        self.re_edge = re_edge - 0.05
        self.path = self._make_path()
        self.t_shore = self._find_t_shore()
        self.stream_drop = rng.uniform(0.38, 0.50)
        self.fall_drop = rng.uniform(2.9, 4.3)
        # ---- underside: depth, facets, ledges, hanging lobes
        self.under_ph = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(4)]
        self.under_facet = rng.uniform(0.42, 0.58)
        self.depth = rng.uniform(6.1, 7.7)
        self.lobes = []
        for _ in range(rng.randint(2, 4)):
            self.lobes.append({
                'a': rng.uniform(0.0, 2.0 * math.pi),
                'amp': rng.uniform(0.6, 1.5),
                'width': rng.uniform(0.16, 0.38),
            })
        # ---- house pad: opposite side of the meadow from the pond,
        # reachable without rising steeper than 30 degrees
        self.house = self._pick_house()
        self.house_z = self._base(*self.house)

    # ---- outline helpers
    def _chord_r(self, a):
        """Radius where the ray at angle ``a`` leaves the outline polygon
        (star-shaped about the origin, so this is exact)."""
        a = a % (2.0 * math.pi)
        i = int(a / self.step) % N_ANG
        (x0, y0), (x1, y1) = self.out[i], self.out[(i + 1) % N_ANG]
        dx, dy = math.cos(a), math.sin(a)
        den = dx * (y1 - y0) - dy * (x1 - x0)
        if abs(den) < 1e-12:
            return math.hypot(x0, y0)
        return (x0 * (y1 - y0) - y0 * (x1 - x0)) / den

    def inside(self, x, y):
        """True when (x, y) is on or inside the outline polygon."""
        r = math.hypot(x, y)
        if r < 1e-9:
            return True
        return r <= self._chord_r(math.atan2(y, x)) + 1e-9

    # ---- terrain height (top surface), without the house pad
    def _base(self, x, y):
        rho = math.hypot(x, y)
        if rho <= MEADOW_R:
            return 0.0
        h = 0.0
        fade = _smoothstep((rho - MEADOW_R) / 2.2)
        for (hx, hy, hh, sig) in self.hills:
            d2 = (x - hx) ** 2 + (y - hy) ** 2
            h += hh * math.exp(-d2 / (2.0 * sig * sig))
        h *= fade
        # gentle bumpiness growing away from the meadow; the angular
        # frequencies are integers so the term is continuous across the
        # atan2 branch cut
        a = math.atan2(y, x)
        h += (0.05 * (math.sin(2.0 * a + 0.7) + math.sin(3.0 * a + 2.1)
                      + math.sin(1.8 * rho + 0.4))
              * _smoothstep((rho - 3.2) / 1.6))
        # ---- pond bowl, blended into the terrain around it
        px, py = self.pond_c
        d = math.hypot(x - px, y - py)
        rp, L = self.pond_r, self.pond_level
        if d < rp:
            # cosine-squared bowl: flat at the centre and at the shore
            # (zero slope there), so it joins the shore ramp smoothly
            c = math.cos(0.5 * math.pi * d / rp)
            bowl = L - self.pond_depth * c * c
        else:
            bowl = L + 0.18 * (d - rp)
        w = _smoothstep((d - (rp + 1.2)) / 2.0)
        if w < 1.0:
            h = max(h, L + 0.04)
            h = h * w + bowl * (1.0 - w)
        # ---- stream valley: a broad shallow valley from the pond to the
        # rim, with a shallow rill inside it.  Both are smooth blends
        # (no creases), so the height stays gently curved everywhere.
        t, u = _path_dist(x, y, self.path)
        if u < 3.0 and t > self.t_shore:
            bed = self._bed_v(t)
            vfade = _smoothstep((t - self.t_shore) / 0.15)
            phi = math.exp(-(u / 1.1) ** 2)
            g = h - (h - bed) * phi * vfade
            fade_r = _smoothstep((t - self.t_shore) / 0.25)
            g -= 0.10 * math.exp(-(u / 0.45) ** 2) * fade_r
            h = g
        # the meadow edge: everything fades back to the flat meadow level
        # so the height is continuous across rho = MEADOW_R
        h *= _smoothstep((rho - MEADOW_R) / 0.75)
        return h

    def _bed_v(self, t):
        """Valley-floor height along the stream: pond level at the shore,
        falling to level - stream_drop at the rim."""
        ts = self.t_shore
        if t <= ts:
            return self.pond_level
        return self.pond_level - self.stream_drop \
            * ((t - ts) / (1.0 - ts)) ** 1.5

    def _make_path(self):
        """Polyline from the pond centre to the rim, slightly swaying."""
        pa, ae = self.pond_ang, self.a_stream
        pd = math.hypot(*self.pond_c)
        pts = []
        n = 24
        for i in range(n + 1):
            t = i / n
            a = pa + (ae - pa) * t + self.sway * math.sin(math.pi * t)
            r = pd + t * (self.re_edge - pd)
            pts.append((r * math.cos(a), r * math.sin(a)))
        return pts

    def _find_t_shore(self):
        """Parameter where the path first crosses the shore circle."""
        rp = self.pond_r

        def dist(t):
            x, y = self._path_point(t)
            return math.hypot(x - self.pond_c[0], y - self.pond_c[1])

        if dist(1.0) < rp:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if dist(mid) < rp:
                lo = mid
            else:
                hi = mid
        return hi

    def _path_point(self, t):
        """Point on the path polyline at parameter t (interpolated)."""
        m = len(self.path) - 1
        f = _clamp(t, 0.0, 1.0) * m
        i = min(int(f), m - 1)
        s = f - i
        (x0, y0), (x1, y1) = self.path[i], self.path[i + 1]
        return (x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)

    def _pick_house(self):
        """A flat spot opposite the pond, reachable on foot: along the
        straight line from the origin the ground never rises steeper than
        30 degrees, and the pad stays off the meadow, the pond and the
        stream."""
        ah = self.pond_ang + math.pi
        cands = []
        for j in range(-10, 11):
            a = ah + j * 0.12
            r_edge = self._chord_r(a)
            s0 = MEADOW_R + PAD_BLEND + 0.1  # the pad stays off the meadow
            # a dented rim can leave less room than the pad needs; the
            # pad-inside check below rejects those spots anyway
            s_end = max(s0, r_edge - 1.8)
            s = s0
            while s <= s_end:
                hx, hy = s * math.cos(a), s * math.sin(a)
                slope = 0.0
                z_prev = 0.0
                ss = 0.2
                while ss <= s + 1e-9:
                    zz = self._base(hx * ss / s, hy * ss / s)
                    slope = max(slope, abs(zz - z_prev) / 0.2)
                    z_prev = zz
                    ss += 0.2
                cands.append((slope, s, a))
                s += 0.25
        cands.sort(key=lambda c: c[0])
        for (slope, s, a) in cands[:60]:
            hx, hy = s * math.cos(a), s * math.sin(a)
            self.house = (hx, hy)
            self.house_z = self._base(hx, hy)
            # verify with the final height (pad included)
            slope2 = 0.0
            z_prev = 0.0
            ss = 0.2
            slope2 = 0.0
            ray_ok = True
            while ss <= s + 1e-9:
                zz = self.height(hx * ss / s, hy * ss / s)
                if zz is None:
                    ray_ok = False
                    break
                slope2 = max(slope2, abs(zz - z_prev) / 0.2)
                z_prev = zz
                ss += 0.2
            if ray_ok and slope2 <= 0.57 and self.slope_at(hx, hy) <= 0.50 \
                    and all(self.height(hx + 1.55 * math.cos(k * math.pi / 4),
                                        hy + 1.55 * math.sin(k * math.pi / 4))
                            is not None for k in range(8)):
                return (hx, hy)
        raise RuntimeError("no reachable house site found")

    # ---- final height: base plus the house pad
    def height(self, x, y):
        """Ground height of the top surface at (x, y), or None outside
        the island.  Agrees with the terrain mesh within 1 cm."""
        if not self.inside(x, y):
            return None
        h = self._base(x, y)
        hx, hy = self.house
        dh = math.hypot(x - hx, y - hy)
        if dh < PAD_BLEND:
            w = 1.0 - _smoothstep((dh - PAD_R) / (PAD_BLEND - PAD_R))
            h = h * (1.0 - w) + self.house_z * w
        return h

    def _dirt(self, x, y):
        """nd_dirt attribute value: shore ring, stream banks, rim edge."""
        d = math.hypot(x - self.pond_c[0], y - self.pond_c[1])
        rp = self.pond_r
        dirt = 0.0
        if rp - 0.25 < d < rp + 1.6:
            dirt = max(dirt, _clamp(1.0 - abs(d - rp) / 0.7, 0.0, 1.0))
        t, u = _path_dist(x, y, self.path)
        if u < 1.8 and t > self.t_shore - 0.05:
            dirt = max(dirt, (1.0 - u / 1.8) * 0.9)
        rho = math.hypot(x, y)
        s = rho / self._chord_r(math.atan2(y, x))
        if s > 0.90:
            dirt = max(dirt, (s - 0.90) / 0.10 * 0.8)
        return _clamp(dirt, 0.0, 1.0)

    def slope_at(self, x, y):
        """Largest ground slope (rise over run) within 0.6 m of (x, y)."""
        z0 = self.height(x, y)
        if z0 is None:
            return 9.9
        m = 0.0
        for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1),
                         (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7),
                         (-0.7, -0.7)):
            z = self.height(x + dx * 0.6, y + dy * 0.6)
            if z is None:
                return 9.9
            m = max(m, abs(z - z0) / 0.6)
        return m


# ---------------------------------------------------------- mesh building
def _new_object(name, verts, faces, recalc=True):
    """New mesh object linked to the scene collection.  ``recalc`` makes
    the normals of every closed shell point outward (bmesh)."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    if recalc:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _build_terrain(plan, ground_mat):
    verts = [(0.0, 0.0, 0.0)]          # meadow centre, z = 0
    faces = []
    ring_of = []
    for j in range(1, N_RING + 1):
        s = j / N_RING
        ring = []
        for i in range(N_ANG):
            ox, oy = plan.out[i]
            x, y = s * ox, s * oy
            ring.append(len(verts))
            verts.append((x, y, plan.height(x, y)))
        ring_of.append(ring)
    r0 = ring_of[0]
    for i in range(N_ANG):
        faces.append((0, r0[i], r0[(i + 1) % N_ANG]))
    for j in range(N_RING - 1):
        e0, e1 = ring_of[j], ring_of[j + 1]
        for i in range(N_ANG):
            i2 = (i + 1) % N_ANG
            faces.append((e0[i], e1[i], e1[i2], e0[i2]))
    # ---- underside: rings between the rim and the tip
    rim = ring_of[-1]
    ph = plan.under_ph

    def depth_at(a):
        D = plan.depth * (0.85 + 0.15 * math.sin(2.0 * a + ph[1])
                          + 0.08 * math.sin(3.0 * a + ph[2]))
        for lb in plan.lobes:
            da = (a - lb['a'] + math.pi) % (2.0 * math.pi) - math.pi
            D += lb['amp'] * math.exp(-(da / lb['width']) ** 2)
        return D

    def facet(a, k):
        return (math.sin(3.0 * a + ph[0] + k) * 0.50
                + math.sin(5.0 * a + ph[3] - 1.7 * k) * 0.30
                + math.sin(9.0 * a + 2.3 * k) * 0.20)

    bot_rings = []
    for k in range(1, N_BOT + 1):
        u = 0.88 * k / (N_BOT + 1.0)
        # broad in the middle, tapering fast at the tip: a mass, not a cone
        shrink = (1.0 - u ** 1.6) ** 1.1
        w = u ** 0.85
        ledge = 0.30 * math.sin(6.0 * u + ph[0]) \
                + 0.20 * math.sin(9.0 * u + ph[2])
        ring = []
        for i in range(N_ANG):
            a = i * plan.step
            ox, oy = plan.out[i]
            rz = verts[rim[i]][2]
            if k == 1:
                # a broken rim: inside the outline, jagged in height
                f = shrink * (0.92 + 0.06 * math.sin(4.0 * a + ph[1])
                              + 0.03 * math.sin(7.0 * a + ph[2]))
                z = rz - (0.25 + 0.45 * (0.5 + 0.5 * math.sin(3.0 * a
                                                             + ph[2])))
            else:
                f = shrink * (1.0 + plan.under_facet * facet(a, 0.7 * k)
                              + 0.12 * math.sin(6.0 * a + 2.5 * k
                                                + ph[0]))
                z = rz * (1.0 - w) - depth_at(a) * w + ledge
                # facet creases across the rings
                z += 0.18 * math.sin(5.0 * a + 3.0 * k + ph[1])
            # the underside stays inside the rim silhouette
            f = min(max(f, 0.02), 0.97)
            ring.append(len(verts))
            verts.append((f * ox, f * oy, z))
        bot_rings.append(ring)
    # rim band and the remaining underside bands
    for i in range(N_ANG):
        i2 = (i + 1) % N_ANG
        faces.append((rim[i], bot_rings[0][i], bot_rings[0][i2], rim[i2]))
    for k in range(N_BOT - 1):
        e0, e1 = bot_rings[k], bot_rings[k + 1]
        for i in range(N_ANG):
            i2 = (i + 1) % N_ANG
            faces.append((e0[i], e1[i], e1[i2], e0[i2]))
    # tip: a fan to a single vertex slightly off the axis
    aa = ph[0]
    apex = len(verts)
    verts.append((0.9 * math.cos(aa), 0.9 * math.sin(aa),
                  -plan.depth * 1.03))
    last = bot_rings[-1]
    for i in range(N_ANG):
        faces.append((last[i], last[(i + 1) % N_ANG], apex))

    obj = _new_object("Island", verts, faces)
    obj.data.materials.append(ground_mat)
    a = obj.data.attributes.new("nd_dirt", 'FLOAT', 'POINT')
    for i, (x, y, z) in enumerate(verts):
        a.data[i].value = plan._dirt(x, y)
    unwrap(obj)
    return obj


def _boulder(rng, R, noise, nlon, nlat):
    """Local vertices and faces of one low-poly boulder of radius R: a
    lat/long sphere with per-vertex radial noise."""
    verts = []
    poles = []
    for sz in (-1.0, 1.0):
        poles.append(len(verts))
        rv = 1.0 + rng.uniform(-noise, noise)
        verts.append((0.0, 0.0, sz * R * rv))
    rings = []
    for j in range(1, nlat):
        phi = math.pi * j / nlat
        ring = []
        for i in range(nlon):
            lam = 2.0 * math.pi * i / nlon
            rv = 1.0 + rng.uniform(-noise, noise)
            ring.append(len(verts))
            verts.append((R * rv * math.sin(phi) * math.cos(lam),
                          R * rv * math.sin(phi) * math.sin(lam),
                          R * rv * math.cos(phi)))
        rings.append(ring)
    faces = []
    top, bot = poles[1], poles[0]
    for i in range(nlon):
        i2 = (i + 1) % nlon
        faces.append((top, rings[0][i], rings[0][i2]))
        faces.append((bot, rings[-1][i2], rings[-1][i]))
    for j in range(len(rings) - 1):
        e0, e1 = rings[j], rings[j + 1]
        for i in range(nlon):
            i2 = (i + 1) % nlon
            faces.append((e0[i], e1[i], e1[i2], e0[i2]))
    return verts, faces


def _build_rocks(plan, rock_mat, rng):
    # size classes: very different sizes, guaranteed variety
    sizes = ([(rng.uniform(0.55, 0.95), 'big')
              for _ in range(rng.randint(3, 5))]
             + [(rng.uniform(0.28, 0.50), 'med')
                for _ in range(rng.randint(6, 9))]
             + [(rng.uniform(0.10, 0.22), 'small')
                for _ in range(rng.randint(16, 30))])
    rng.shuffle(sizes)
    verts = []
    faces = []
    placed = []   # centres of placed rocks

    def try_place(group, R):
        for _ in range(200):
            if group == 'rim':
                a = rng.uniform(0.0, 2.0 * math.pi)
                f = rng.uniform(0.82, 0.90)
                r = f * plan._chord_r(a)
                x, y = r * math.cos(a), r * math.sin(a)
                t, u = _path_dist(x, y, plan.path)
                if t > 0.72 and u < 1.9:
                    continue          # keep the waterfall corridor clear
            elif group == 'shore':
                a = rng.uniform(0.0, 2.0 * math.pi)
                d = plan.pond_r + rng.uniform(0.25, 1.10)
                x = plan.pond_c[0] + d * math.cos(a)
                y = plan.pond_c[1] + d * math.sin(a)
                t, u = _path_dist(x, y, plan.path)
                if u < 1.3:
                    continue
            else:
                a = rng.uniform(0.0, 2.0 * math.pi)
                rho = rng.uniform(3.2, 6.9)
                x, y = rho * math.cos(a), rho * math.sin(a)
                if math.hypot(x - plan.pond_c[0], y - plan.pond_c[1]) \
                        < plan.pond_r + 1.15:
                    continue
                t, u = _path_dist(x, y, plan.path)
                if u < 1.4:
                    continue
            if math.hypot(x - plan.house[0], y - plan.house[1]) < 2.9:
                continue
            if math.hypot(x, y) < 3.05 + 1.5 * R:
                continue          # the whole stone must stay out of the meadow
            if plan.slope_at(x, y) > 0.45:
                continue
            if any(math.hypot(x - px, y - py) < 0.75
                   for (px, py) in placed):
                continue
            return (x, y)
        return None

    groups = ['rim', 'shore', 'foot']
    for (R, cls) in sizes:
        group = groups[rng.randint(0, 2)]
        spot = None
        r_try = R
        for attempt in range(4):
            for g in (group, 'foot', 'rim', 'shore'):
                spot = try_place(g, r_try)
                if spot is not None:
                    break
            if spot is not None:
                break
            r_try *= 0.7     # a smaller stone fits more places
        if spot is None:
            continue
        R = r_try
        hx, hy = spot
        g = plan.height(hx, hy)
        if g is None:
            continue
        # anisotropic scale, spin and tilt
        sx = R * rng.uniform(0.75, 1.25)
        sy = R * rng.uniform(0.75, 1.25)
        sz = R * rng.uniform(0.55, 0.95)
        spin = rng.uniform(0.0, 2.0 * math.pi)
        tilt = rng.uniform(-0.4, 0.4)
        noise = 0.22 if cls == 'big' else 0.28
        nlon = 8 if cls == 'big' else (7 if cls == 'med' else 6)
        nlat = 4 if cls == 'big' else 3
        lv, lf = _boulder(rng, 1.0, noise, nlon, nlat)
        cs, ss = math.cos(spin), math.sin(spin)
        ct, st = math.cos(tilt), math.sin(tilt)
        sink = sz * rng.uniform(0.25, 0.40)
        zc = g - sink
        base = len(verts)
        ok = True
        for (lx, ly, lz) in lv:
            x = lx * sx
            y = ly * sy
            z = lz * sz
            y, z = y * ct - z * st, y * st + z * ct
            x, y = x * cs - y * ss, x * ss + y * cs
            wx, wy = hx + x, hy + y
            if math.hypot(wx, wy) <= 3.05:
                ok = False
                break
            verts.append((wx, wy, zc + z))
        if not ok:
            continue
        placed.append((hx, hy))
        for f in lf:
            faces.append(tuple(base + i for i in f))

    if len(placed) < 25:
        raise RuntimeError(f"only {len(placed)} rocks placed")
    obj = _new_object("Rocks", verts, faces)
    obj.data.materials.append(rock_mat)
    unwrap(obj)
    return obj


def _build_water(plan, water_mat):
    verts = []
    faces = []
    foam = []
    L = plan.pond_level
    rp = plan.pond_r
    px, py = plan.pond_c

    def add_piece(vlist, flist, foaml, expect):
        base = len(verts)
        verts.extend(vlist)
        foam.extend(foaml)
        # orient the piece so its first face normal points along expect
        f0 = flist[0]
        p0, p1, p2 = (vlist[f0[0]], vlist[f0[1]], vlist[f0[2]])
        ux, uy, uz = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        vx, vy, vz = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        if nx * expect[0] + ny * expect[1] + nz * expect[2] < 0.0:
            flist = [tuple(reversed(f)) for f in flist]
        faces.extend(tuple(base + i for i in f) for f in flist)

    # ---- pond: a flat disc meeting the ground at the shore circle
    NA, NR = 48, 6
    vlist = [(px, py, L)]
    foaml = [0.0]
    rings = []
    for j in range(1, NR + 1):
        r = rp * j / NR
        ring = []
        for i in range(NA):
            a = 2.0 * math.pi * i / NA
            ring.append(len(vlist))
            vlist.append((px + r * math.cos(a), py + r * math.sin(a), L))
            foaml.append(0.5 if j == NR else (0.12 if j == NR - 1 else 0.0))
        rings.append(ring)
    flist = []
    r0 = rings[0]
    for i in range(NA):
        flist.append((0, r0[i], r0[(i + 1) % NA]))
    for j in range(NR - 1):
        e0, e1 = rings[j], rings[j + 1]
        for i in range(NA):
            i2 = (i + 1) % NA
            flist.append((e0[i], e1[i], e1[i2], e0[i2]))
    add_piece(vlist, flist, foaml, (0.0, 0.0, 1.0))

    # ---- stream: a flat ribbon down the valley to the rim
    NS, NC = 16, 6
    hw = 0.42
    vlist, foaml, rows = [], [], []
    ts = plan.t_shore
    for i in range(NS + 1):
        t = ts + (1.0 - ts) * i / NS
        x, y = plan._path_point(t)
        # central difference along the path; the clamp keeps it non-zero
        # at both ends (a one-sided difference would collapse there and
        # flip the lateral direction, twisting the last quads)
        xa, ya = plan._path_point(max(ts, t - 0.02))
        xb, yb = plan._path_point(min(1.0, t + 0.02))
        dx, dy = xb - xa, yb - ya
        dl = math.hypot(dx, dy)
        if dl < 1e-9:
            dx, dy, dl = 1.0, 0.0, 1.0
        perp = (-dy / dl, dx / dl)
        gz = plan.height(x, y)
        z = (plan._bed_v(t) + 0.02) if gz is None else             max(plan._bed_v(t) + 0.02, gz + 0.015)
        fm = 0.9 * _smoothstep((t - 0.65) / 0.35)
        row = []
        for k in range(NC + 1):
            f = -1.0 + 2.0 * k / NC
            row.append(len(vlist))
            vlist.append((x + perp[0] * hw * f, y + perp[1] * hw * f, z))
            foaml.append(fm)
        rows.append(row)
    flist = []
    for i in range(NS):
        e0, e1 = rows[i], rows[i + 1]
        for k in range(NC):
            flist.append((e0[k], e1[k], e1[k + 1], e0[k + 1]))
    add_piece(vlist, flist, foaml, (0.0, 0.0, 1.0))

    # ---- waterfall: drops over the rim, thins out below
    E = plan._path_point(1.0)
    el = math.hypot(E[0], E[1])
    out = (E[0] / el, E[1] / el)
    lat = (-out[1], out[0])
    z0 = plan._bed_v(1.0) + 0.02
    NSW, NCW = 14, 6
    vlist, foaml, rows = [], [], []
    for i in range(NSW + 1):
        s = i / NSW
        z = z0 - plan.fall_drop * s
        off = 0.45 * s * s
        hws = 0.42 * (1.0 - 0.45 * s)
        wander = 0.06 * math.sin(6.0 * s + 1.3) + 0.04 * math.sin(11.0 * s)
        cx = E[0] + out[0] * off + lat[0] * wander
        cy = E[1] + out[1] * off + lat[1] * wander
        row = []
        for k in range(NCW + 1):
            f = -1.0 + 2.0 * k / NCW
            row.append(len(vlist))
            vlist.append((cx + lat[0] * hws * f, cy + lat[1] * hws * f, z))
            foaml.append(0.65 - 0.25 * s)
        rows.append(row)
    flist = []
    for i in range(NSW):
        e0, e1 = rows[i], rows[i + 1]
        for k in range(NCW):
            flist.append((e0[k], e1[k], e1[k + 1], e0[k + 1]))
    add_piece(vlist, flist, foaml, (out[0], out[1], 0.0))

    obj = _new_object("Water", verts, faces, recalc=False)
    obj.data.materials.append(water_mat)
    a = obj.data.attributes.new("nd_foam", 'FLOAT', 'POINT')
    for i, v in enumerate(foam):
        a.data[i].value = v
    unwrap(obj)
    return obj


# -------------------------------------------------------------------- API
def build_island(seed=0):
    """Build the island for ``seed``; see the module docstring."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    from . import nature_mats
    plan = _Plan(seed)
    rng = random.Random(seed * 104729 + 7)
    created = []
    try:
        terrain = _build_terrain(plan, nature_mats.make('ground',
                                                        seed=seed))
        created.append(terrain)
        rocks = _build_rocks(plan, nature_mats.make('rock', seed=seed),
                             rng)
        created.append(rocks)
        water = _build_water(plan, nature_mats.make('water', seed=seed))
        created.append(water)
    except Exception:
        for ob in created:
            m = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if m.users == 0:
                bpy.data.meshes.remove(m)
        raise
    hx, hy = plan.house
    return {'terrain': terrain, 'rocks': rocks, 'water': water,
            'height': plan.height,
            'pond': {'center': plan.pond_c, 'radius': plan.pond_r,
                     'level': plan.pond_level},
            'house_site': (hx, hy, plan.house_z),
            'seed': seed}
