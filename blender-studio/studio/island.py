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

``height`` is the bilinear interpolant of the terrain's top grid, so it
agrees with the terrain mesh exactly.  All randomness comes from
``random.Random(seed)``; nothing else in the scene is touched.
"""

import math
import random

import bmesh
import bpy

from .uv import unwrap

__all__ = ["build_island"]

# ---------------------------------------------------------------- constants
N_ANG = 320          # outline samples (and top-grid columns)
N_RING = 58          # radial rings of the top surface
N_COL = 32           # columns of the underside (rim vertices / N_COL)
N_LEDGE = 5          # ledge levels of the underside between cliff and tips
N_TIP = 3            # extra levels the hanging rock points run over
MEADOW_R = 3.0       # flat meadow radius around the origin
MEADOW_FLAT = 3.3    # the ground is exactly flat inside this radius
PAD_R = 1.5          # flat house-pad radius (flat within this radius)
PAD_BLEND = 3.0      # the pad blends back into the terrain here
STREAM_HW = 0.42     # half width of the stream ribbon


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
        # ---- outline: a natural coast -- broad bays and headlands from
        # low harmonics plus one or two narrow notches.  The spread of the
        # rim radius stays above 8 percent of its mean (tested).
        self.step = 2.0 * math.pi / N_ANG
        harms = [(2, rng.uniform(0.09, 0.13)), (3, rng.uniform(0.06, 0.10)),
                 (4, rng.uniform(0.03, 0.06)), (5, rng.uniform(0.02, 0.04))]
        self.ca = [(k, amp, rng.uniform(0.0, 2.0 * math.pi))
                   for (k, amp) in harms]
        self.notches = []
        for _ in range(rng.randint(1, 2)):
            self.notches.append((rng.uniform(0.0, 2.0 * math.pi),
                                 rng.uniform(0.10, 0.16),
                                 rng.uniform(0.10, 0.16)))
        R0 = 8.0

        def _radii():
            rr = []
            for i in range(N_ANG):
                a = i * self.step
                r = R0
                for (kh, amp, ph) in self.ca:
                    r *= 1.0 + amp * math.sin(kh * a + ph)
                for (an, amp, w) in self.notches:
                    da = (a - an + math.pi) % (2.0 * math.pi) - math.pi
                    r *= 1.0 - amp * math.exp(-(da / w) ** 2)
                rr.append(r)
            return rr

        def _width_k(rs):
            return target / max(
                max(r * math.cos(i * self.step) for i, r in enumerate(rs))
                - min(r * math.cos(i * self.step) for i, r in enumerate(rs)),
                max(r * math.sin(i * self.step) for i, r in enumerate(rs))
                - min(r * math.sin(i * self.step) for i, r in enumerate(rs)))

        target = rng.uniform(15.6, 16.4)
        radii = _radii()
        k = _width_k(radii)
        # the notches must not pinch the coast so hard that the pond or the
        # house pad would not fit: keep the smallest rim radius above 6.4 m
        # after the width scale, softening the notches until it does
        for _ in range(4):
            if min(radii) * k >= 6.8:
                break
            self.notches = [(an, amp * 0.75, w)
                            for (an, amp, w) in self.notches]
            radii = _radii()
            k = _width_k(radii)
        for _ in range(3):
            xs = [r * k * math.cos(i * self.step)
                  for i, r in enumerate(radii)]
            ys = [r * k * math.sin(i * self.step)
                  for i, r in enumerate(radii)]
            ext = max(max(xs) - min(xs), max(ys) - min(ys))
            k *= target / ext
        self.out = [(r * k * math.cos(i * self.step),
                     r * k * math.sin(i * self.step))
                    for i, r in enumerate(radii)]
        # ---- pond angle first: the hills stay out of the sector opposite
        # the pond, so the house site on that side is reachable on foot.
        # The pond takes one of the widest coast directions: between
        # meadow and rim there must be room for the pond and a stretch of
        # stream, and a narrow coast would pinch both.
        wide = sorted(((self._chord_r(2.0 * math.pi * i / 24.0),
                        2.0 * math.pi * i / 24.0) for i in range(24)),
                      key=lambda w: -w[0])
        pa = wide[rng.randint(0, 2)][1] + rng.uniform(-0.05, 0.05)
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
        # the pond centre stays clear of the meadow fade (its inner shore
        # ring must not be crushed towards the meadow level), and the whole
        # water disc plus a stretch of stream between shore and rim has to
        # fit on the island: shrink the pond until both hold
        re_pa = self._chord_r(pa)
        rp = _clamp(rng.uniform(1.35, 1.9), 1.2,
                    max(1.2, (re_pa - 4.6) / 2.0))
        while True:
            dc = rp + 3.9
            pc = (dc * math.cos(pa), dc * math.sin(pa))
            fits = re_pa - 0.25 - dc - rp >= 0.5
            if fits:
                for i in range(32):
                    a = 2.0 * math.pi * i / 32.0
                    if not self.inside(pc[0] + (rp + 0.2) * math.cos(a),
                                       pc[1] + (rp + 0.2) * math.sin(a)):
                        fits = False
                        break
            if fits or rp <= 1.2:
                break
            rp -= 0.1
        self.pond_c = pc
        self.pond_r = rp
        self.pond_level = -0.06
        self.pond_depth = rng.uniform(0.45, 0.65)
        # ---- stream: from the pond centre to just inside the rim, along
        # the direction where the rim leaves the most room; of the rooms
        # that fit, take the largest one whose borders stay on the island
        pd = dc
        cands = []
        for j in range(48):
            cand = pa + (j - 24) * (2.0 * math.pi / 48.0)
            re = self._chord_r(cand)
            cands.append((re - pd - self.pond_r, cand, re))
        cands.sort(key=lambda c: -c[0])
        for (room, cand, re) in cands:
            self.a_stream = cand
            # stop a little inside the rim so the stream borders (which
            # reach half the ribbon width sideways) stay on the island
            self.re_edge = re - 0.25
            self.path = self._make_path()
            if self._borders_on_island():
                break
        else:
            self.sway = 0.0
            self.path = self._make_path()
        # the valley keeps cutting a little past the rim, so the rill does
        # not end in a bump on the lip
        (px0, py0), (px1, py1) = self.path[-2], self.path[-1]
        dl = math.hypot(px1 - px0, py1 - py0) or 1.0
        ex, ey = (px1 - px0) / dl, (py1 - py0) / dl
        self.path_ext = list(self.path)
        for k in range(1, 4):
            self.path_ext.append((px1 + ex * 0.25 * k, py1 + ey * 0.25 * k))
        self.t_shore = self._find_t_shore()
        self.stream_drop = rng.uniform(0.38, 0.50)
        self.fall_drop = rng.uniform(2.8, 3.8)
        # waterfall shape: a fan that widens as it falls, waves across the
        # width, and 2 or 3 strands of different length whose lobes make
        # the lower end ragged
        n_str = rng.randint(2, 3)
        strands = []
        for i in range(n_str):
            strands.append((rng.uniform(-0.62, 0.62),      # centre across
                            rng.uniform(0.34, 0.55),       # lobe width
                            rng.uniform(0.45, 1.0)))       # relative length
        self.fall = {'ph': [rng.uniform(0.0, 2.0 * math.pi) for _ in range(3)],
                     'extra': rng.uniform(0.5, 0.8),
                     'strands': strands}
        # ---- underside: a thick cliff under the grass, then stepped rock
        # ledges, then a few hanging rock points of clearly different length
        self.cliffs = [rng.uniform(1.05, 1.28) for _ in range(N_COL)]
        self.jit = [rng.uniform(-1.0, 1.0) for _ in range(N_COL)]
        self.jit2 = [rng.uniform(-1.0, 1.0) for _ in range(N_COL)]
        # each ledge level: drop, shelf depth, an angular wave (frequency,
        # amplitude, phase) that tilts the step differently on every side,
        # and per-column noise so no two columns take the same step
        self.ledge = []
        for _ in range(N_LEDGE):
            self.ledge.append((rng.uniform(0.34, 0.58),   # drop per step
                               rng.uniform(0.22, 0.62),   # shelf depth
                               rng.randint(2, 4),         # wave frequency
                               rng.uniform(0.05, 0.14),   # wave amplitude
                               rng.uniform(0.0, 2.0 * math.pi)))
        self.ljit = [[rng.uniform(-1.0, 1.0) for _ in range(N_COL)]
                     for _ in range(2 * N_LEDGE)]
        self.tips = []
        n_tips = rng.randint(3, 5)
        for i in range(n_tips):
            # tips sit on an even angular grid with a little jitter, so
            # they never stack on top of each other
            a = (i * 2.0 * math.pi / n_tips
                 + rng.uniform(-0.45, 0.45) * (2.0 * math.pi / n_tips))
            self.tips.append({
                'a': a,
                'width': rng.uniform(0.70, 1.05),
                'extra': rng.uniform(4.2, 5.2) if i == 0
                         else rng.uniform(1.6, 3.2),
            })
        self.tip_decay = [1.0, 0.65, 0.40]
        self.under_ph = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(2)]
        # ---- house pad: opposite side of the meadow from the pond,
        # reachable without rising steeper than 30 degrees
        self.house = self._pick_house()
        self._build_grid()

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
        if rho <= MEADOW_FLAT:
            return 0.0
        h = 0.0
        fade = _smoothstep((rho - MEADOW_FLAT) / 2.2)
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
            u = d - rp
            # starts with zero slope at the shore circle, so the bowl and
            # the shore ramp join without a crease
            bowl = L + 0.18 * u * u / (u + 0.25)
        w = _smoothstep((d - (rp + 1.2)) / 2.0)
        if w < 1.0:
            # smooth maximum with the terrain: a plain max would leave a
            # crease on the circle where the two agree
            a, b = h, L + 0.04
            dif = a - b
            h = 0.5 * (a + b + math.sqrt(dif * dif + 0.0064))
            h = h * w + bowl * (1.0 - w)
        # ---- stream valley: a broad shallow valley from the pond to the
        # rim, with a shallow rill inside it.  Both are smooth blends
        # (no creases), so the height stays gently curved everywhere.
        # The distance runs over the extended path, which continues past
        # the rim, so the rill does not end in a bump on the lip.
        t, u = _path_dist(x, y, self.path_ext)
        # the extended path has three extra segments: rescale t back to the
        # path's own 0..1, which is what t_shore and _bed_v use
        t = t * (len(self.path_ext) - 1) / (len(self.path) - 1)
        if u < 3.0 and t > self.t_shore:
            # near the mouth the nearest path segment switches; blending
            # u towards the last segment there keeps the valley floor
            # crease-free (a crease would break the 1 cm mesh agreement)
            w = _smoothstep((t - 0.75) / 0.25)
            if w > 0.0:
                _s, d2 = _seg_closest(x, y, self.path_ext[-2][0],
                                      self.path_ext[-2][1],
                                      self.path_ext[-1][0],
                                      self.path_ext[-1][1])
                u = u + w * (math.sqrt(d2) - u)
            bed = self._bed_v(t)
            # the cut starts a little below the shore circle, so the ground
            # around the pond stays at its level and the water disc border
            # never hangs over a carved hole.  The path curves, so a point
            # on the disc border can sit far along the path yet only a
            # little outside the pond: the cut is gated by the real
            # distance from the pond centre, which makes "no ground below
            # the water inside the basin" true for every seed
            vfade = _smoothstep((t - self.t_shore - 0.10) / 0.15)
            gate = _smoothstep((d - (rp + 0.18)) / 0.6)
            phi = math.exp(-(u / 1.5) ** 2) * vfade * gate
            g = h - (h - bed) * phi
            fade_r = _smoothstep((t - self.t_shore - 0.10) / 0.25) * gate
            g -= 0.05 * math.exp(-(u / 0.60) ** 2) * fade_r
            h = g
        # the meadow edge: everything fades back to the flat meadow level
        # so the height is continuous across rho = MEADOW_FLAT
        h *= _smoothstep((rho - MEADOW_FLAT) / 0.75)
        return h

    def _bed_v(self, t):
        """Valley-floor height along the stream: pond level at the shore,
        falling to level - stream_drop at the rim and beyond."""
        ts = self.t_shore
        if t <= ts:
            return self.pond_level
        s = min(1.0, (t - ts) / (1.0 - ts))
        return self.pond_level - self.stream_drop * s ** 1.35

    def _make_path(self):
        """Polyline from the pond centre to the rim, slightly swaying."""
        pa, ae = self.pond_ang, self.a_stream
        pd = math.hypot(*self.pond_c)
        pts = []
        n = 24
        for i in range(n + 1):
            t = i / n
            # the sway envelope has zero slope at t = 1, so the stream
            # leaves the rim along the radial direction and the waterfall
            # falls straight out
            a = pa + (ae - pa) * t + self.sway * math.sin(math.pi * t) ** 2
            r = pd + t * (self.re_edge - pd)
            pts.append((r * math.cos(a), r * math.sin(a)))
        return pts

    def _borders_on_island(self):
        """True when both stream borders stay on the island along the
        path, with a little margin for the ribbon width."""
        hw = STREAM_HW * 1.05
        ts = self._find_t_shore()
        for i in range(9):
            t = ts + (1.0 - ts) * i / 8.0
            x, y = self._path_point(t)
            xa, ya = self._path_point(max(ts, t - 0.02))
            xb, yb = self._path_point(min(1.0, t + 0.02))
            dx, dy = xb - xa, yb - ya
            dl = math.hypot(dx, dy) or 1.0
            perp = (-dy / dl, dx / dl)
            hw_t = hw * (1.0 - 0.30 * _smoothstep((t - 0.65) / 0.35))
            for sg in (-1.0, 1.0):
                if not self.inside(x + perp[0] * hw_t * sg,
                                   y + perp[1] * hw_t * sg):
                    return False
        return True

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
            a = ah + j * 0.125
            r_edge = self._chord_r(a)
            s0 = MEADOW_R + PAD_BLEND + 0.1  # the pad stays off the meadow
            # a dented rim can leave less room than the pad needs; the
            # pad-inside check below rejects those spots anyway
            s_end = max(s0, r_edge - 1.5)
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
                if not self.inside(hx * ss / s, hy * ss / s):
                    ray_ok = False
                    break
                zz = self._full(hx * ss / s, hy * ss / s)
                slope2 = max(slope2, abs(zz - z_prev) / 0.2)
                z_prev = zz
                ss += 0.2
            if ray_ok and slope2 <= 0.59 and self.slope_at(hx, hy) <= 0.50 \
                    and all(self.inside(hx + 1.45 * math.cos(k * math.pi / 12),
                                        hy + 1.45 * math.sin(k * math.pi / 12))
                            for k in range(24)):
                return (hx, hy)
        bs = cands[0][0] if cands else -1.0
        raise RuntimeError(f"no reachable house site found "
                           f"({len(cands)} candidates, best slope {bs:.2f})")

    # ---- final height: base plus the house pad, then the grid
    def _pad(self, h, x, y):
        hx, hy = self.house
        dh = math.hypot(x - hx, y - hy)
        if dh < PAD_BLEND:
            w = 1.0 - _smoothstep((dh - PAD_R) / (PAD_BLEND - PAD_R))
            h = h * (1.0 - w) + self.house_z * w
        return h

    def _full(self, x, y):
        """Base terrain plus the house pad, analytically."""
        return self._pad(self._base(x, y), x, y)

    def _build_grid(self):
        """Sample the full ground onto the polar top grid.  height() then
        interpolates exactly these samples, so the terrain mesh and the
        height function agree by construction."""
        self.R = [math.hypot(px, py) for (px, py) in self.out]
        self.Z = []
        for j in range(1, N_RING + 1):
            s = j / N_RING
            row = []
            for i in range(N_ANG):
                a = i * self.step
                r = s * self.R[i]
                row.append(self._full(r * math.cos(a), r * math.sin(a)))
            self.Z.append(row)

    def _uv(self, x, y):
        """(u, v, j0, i0) of (x, y) in the top grid quad it lies in:
        u across columns, v across rings.  Newton on the quad bilinear,
        which converges in two or three steps from the polar guess."""
        af = math.atan2(y, x) / self.step
        fi = math.floor(af)
        i0 = int(fi) % N_ANG
        i1 = (i0 + 1) % N_ANG
        u = af - fi
        rho = math.hypot(x, y)
        R = self.R[i0] * (1.0 - u) + self.R[i1] * u
        vf = rho / R * N_RING if R > 1e-9 else 0.0
        j0 = min(max(int(vf), 0), N_RING - 1)
        v = min(max(vf - j0, 0.0), 1.0)
        a0, a1 = i0 * self.step, i1 * self.step
        ca0, sa0 = math.cos(a0), math.sin(a0)
        ca1, sa1 = math.cos(a1), math.sin(a1)
        R0, R1 = self.R[i0], self.R[i1]
        for _ in range(3):
            s0 = j0 / N_RING
            s1 = (j0 + 1) / N_RING
            # c00 at (v=0,u=0), cu at (u=1,v=0) next column, cv at (u=0,v=1)
            # next ring, c11 at (1,1)
            c00x, c00y = s0 * R0 * ca0, s0 * R0 * sa0
            cux, cuy = s0 * R1 * ca1, s0 * R1 * sa1
            cvx, cvy = s1 * R0 * ca0, s1 * R0 * sa0
            c11x, c11y = s1 * R1 * ca1, s1 * R1 * sa1
            w00 = (1 - u) * (1 - v)
            wu = u * (1 - v)
            wv = (1 - u) * v
            w11 = u * v
            ex = x - (w00 * c00x + wu * cux + wv * cvx + w11 * c11x)
            ey = y - (w00 * c00y + wu * cuy + wv * cvy + w11 * c11y)
            ux = (1 - v) * (cux - c00x) + v * (c11x - cvx)
            uy = (1 - v) * (cuy - c00y) + v * (c11y - cvy)
            vx = (1 - u) * (cvx - c00x) + u * (c11x - cux)
            vy = (1 - u) * (cvy - c00y) + u * (c11y - cuy)
            det = ux * vy - vx * uy
            if abs(det) < 1e-12:
                break
            u += (ex * vy - vx * ey) / det
            v += (ux * ey - ex * uy) / det
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
                j0 = min(j0 + 1, N_RING - 1)
        return u, v, j0, i0, i1

    def height(self, x, y):
        """Ground height at (x, y): the bilinear interpolant of the
        terrain mesh's top grid, so it agrees with the mesh everywhere.
        None outside the island."""
        if not self.inside(x, y):
            return None
        if math.hypot(x, y) < 1e-9:
            return 0.0
        u, v, j0, i0, i1 = self._uv(x, y)
        u = min(max(u, 0.0), 1.0)
        v = min(max(v, 0.0), 1.0)
        z0 = self.Z[j0 - 1] if j0 >= 1 else [0.0] * N_ANG
        z1 = self.Z[j0]
        z00, zu = z0[i0], z0[i1]
        zv, z11 = z1[i0], z1[i1]
        # the quad is two triangles split along the C00-C11 diagonal,
        # exactly like the mesh faces
        if v <= u:
            return (1.0 - u) * z00 + (u - v) * zu + v * z11
        return (1.0 - v) * z00 + (v - u) * zv + u * z11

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
        if not self.inside(x, y):
            return 9.9
        z0 = self._full(x, y)
        m = 0.0
        for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1),
                         (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7),
                         (-0.7, -0.7)):
            if not self.inside(x + dx * 0.6, y + dy * 0.6):
                return 9.9
            z = self._full(x + dx * 0.6, y + dy * 0.6)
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
            verts.append((x, y, plan.Z[j - 1][i]))
        ring_of.append(ring)
    r0 = ring_of[0]
    for i in range(N_ANG):
        faces.append((0, r0[i], r0[(i + 1) % N_ANG]))
    for j in range(N_RING - 1):
        e0, e1 = ring_of[j], ring_of[j + 1]
        for i in range(N_ANG):
            i2 = (i + 1) % N_ANG
            # two triangles per quad, diagonal C00-C11: the mesh surface
            # and height() then share exactly the same interpolation
            faces.append((e0[i], e0[i2], e1[i2]))
            faces.append((e0[i], e1[i2], e1[i]))
    # ---- underside: a thick cliff straight under the grass, then stepped
    # rock ledges, then a few hanging rock points of different length.  Each
    # column's profile goes strictly inwards and strictly down (shelves only
    # inwards), so the surface is a height field over the disc and can never
    # fold onto itself or leave a hole.
    rim = ring_of[-1]
    per = N_ANG // N_COL
    cols = []
    for j in range(N_COL):
        a = j * 2.0 * math.pi / N_COL
        cr = plan._chord_r(a)
        ca, sa = math.cos(a), math.sin(a)
        rz = verts[rim[j * per]][2]
        w = 0.0                     # how far this column hangs into a point
        for tp in plan.tips:
            da = (a - tp['a'] + math.pi) % (2.0 * math.pi) - math.pi
            w += tp['extra'] * math.exp(-(da / tp['width']) ** 2)
        f = 0.995 - 0.020 * plan.jit[j]
        z = rz - plan.cliffs[j]
        pts = [(f * cr * ca, f * cr * sa, z)]
        for k in range(N_LEDGE):
            dz, shelf, fq, amp, ph = plan.ledge[k]
            # per-column noise plus a per-level angular wave: the steps are
            # no longer parallel and equally high on every side
            z -= max(0.16, dz * (0.60 + 0.80 * plan.ljit[k][j])
                     + amp * math.sin(fq * a + ph))
            f -= 0.020 + 0.015 * abs(plan.jit[j])
            pts.append((f * cr * ca, f * cr * sa, z))
            f -= max(0.05, shelf * (0.55 + 0.8 * abs(plan.ljit[N_LEDGE + k][j]))) / cr
            pts.append((f * cr * ca, f * cr * sa, z))
        # the hanging points keep dropping where the tip weight is high and
        # pull in faster towards the point
        wu = min(w, 5.0)     # never stack tips into an unbounded depth
        for m in range(N_TIP):
            dec = plan.tip_decay[m]
            # the tip weight drives the drop hard, so a tip column hangs
            # clearly below its neighbours instead of blending into them
            z -= (0.30 + 0.20 * wu) * dec + 0.04 * abs(plan.jit2[j])
            f = max(f - 0.030 - 0.055 * w * dec, 0.14)
            pts.append((f * cr * ca, f * cr * sa, z))
        # one last shelf inwards: the columns end on the cap ring
        f = max(f - 0.22, 0.14)
        pts.append((f * cr * ca, f * cr * sa, z))
        cols.append(pts)
    n_pts = len(cols[0])
    # soften the profile radii across columns (z untouched), so neighbouring
    # columns never differ by more than a little in radius at one level and
    # no band quad skews; the ring hugging the outline is left alone
    for _pass in range(2):
        for k in range(1, n_pts - 4):
            sm = []
            for j in range(N_COL):
                pa, pb, pc = cols[j - 1][k], cols[j][k], \
                    cols[(j + 1) % N_COL][k]
                sm.append((0.25 * pa[0] + 0.5 * pb[0] + 0.25 * pc[0],
                           0.25 * pa[1] + 0.5 * pb[1] + 0.25 * pc[1], pb[2]))
            for j in range(N_COL):
                cols[j][k] = sm[j]
    # the four fine rings sit at constant radii (a stepped cone), so no
    # band skews wherever a column dove deep; a tip then reads from its
    # depth at that radius, not from a collapsing point
    for k, rad in zip((n_pts - 4, n_pts - 3, n_pts - 2, n_pts - 1),
                      (3.0, 2.8, 2.6, 2.4)):
        for j in range(N_COL):
            a = j * 2.0 * math.pi / N_COL
            cols[j][k] = (rad * math.cos(a), rad * math.sin(a),
                          cols[j][k][2])
    rings = []
    for k in range(n_pts - 1):
        ring = []
        for j in range(N_COL):
            ring.append(len(verts))
            verts.append(cols[j][k])
        rings.append(ring)
    # cliff band: the rim ring fans down onto the first underside ring
    for j in range(N_COL):
        j2 = (j + 1) % N_COL
        r0, r1 = j * per, j * per + per - 1
        for t in range(per - 1):
            faces.append((rim[r0 + t], rim[r0 + t + 1], rings[0][j]))
        faces.append((rim[r1], rim[(j2 * per)], rings[0][j2], rings[0][j]))
    # the stepped rock bands
    for k in range(len(rings) - 1):
        e0, e1 = rings[k], rings[k + 1]
        for j in range(N_COL):
            j2 = (j + 1) % N_COL
            faces.append((e0[j], e1[j], e1[j2], e0[j2]))
    last = rings[-1]
    # the cap: a sixteen-vertex ring at the same radius, each vertex 0.35 m
    # below the mean tip depth of its column pair, joined to the fine ring
    # by a triangle, a quad and a triangle per pair (closed), then a fan
    # over the ring.  The fan must be coarse: over 32 columns its faces
    # could never be under the proportion limit, whatever their height.
    half = N_COL // 2
    pair_z = [(cols[2 * j][n_pts - 2][2]
               + cols[(2 * j + 1) % N_COL][n_pts - 2][2]) / 2.0
              for j in range(half)]
    zmin = min(pair_z)
    cap = []
    for j in range(half):
        a = (2 * j + 0.5) * 2.0 * math.pi / N_COL
        # the cap follows its column pair's depth almost fully, so a tip
        # column that hung low reads as its own hanging point in the rim
        # of the underside instead of being averaged away
        zc = zmin + 0.85 * (pair_z[j] - zmin) - 0.30
        cap.append(len(verts))
        verts.append((2.2 * math.cos(a), 2.2 * math.sin(a), zc))
    for j in range(half):
        j2 = (j + 1) % half
        a, b = last[2 * j], last[2 * j + 1]
        c = last[(2 * j + 2) % N_COL]
        ca, cb = cap[j], cap[j2]
        # a triangle and a quad per pair tile the whole strip; a third
        # triangle would overlap the quad and leave the strip open
        faces.append((a, b, ca))
        faces.append((b, c, cb, ca))
    # the apex sits about one cap radius below the deepest cap vertex, so
    # every fan triangle stays near its best proportion (depth ~ radius)
    zc = min(verts[v][2] for v in cap)
    apex = len(verts)
    verts.append((0.0, 0.0, zc - 1.4))
    for j in range(half):
        j2 = (j + 1) % half
        faces.append((cap[j], cap[j2], apex))

    obj = _new_object("Island", verts, faces)
    # crisp shading: every edge well below the grass line is marked sharp so
    # the rock reads as hard facets and not as cloth (shade_smooth in the
    # render keeps edges that are already sharp)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        for e in bm.edges:
            if min(e.verts[0].co.z, e.verts[1].co.z) < -0.9:
                e.smooth = False
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()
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
            elif group == 'shore':
                a = rng.uniform(0.0, 2.0 * math.pi)
                d = plan.pond_r + rng.uniform(0.25, 1.10)
                x = plan.pond_c[0] + d * math.cos(a)
                y = plan.pond_c[1] + d * math.sin(a)
            else:
                a = rng.uniform(0.0, 2.0 * math.pi)
                rho = rng.uniform(3.2, 6.9)
                x, y = rho * math.cos(a), rho * math.sin(a)
                if math.hypot(x - plan.pond_c[0], y - plan.pond_c[1]) \
                        < plan.pond_r + 1.15:
                    continue
            # no stone may lie in the water: inside the pond disc, in the
            # stream corridor from the shore on, or (at the rim) in the
            # wide outlet corridor the waterfall hangs over.  Small stones
            # on the dry shore ring are still fine.
            if math.hypot(x - plan.pond_c[0], y - plan.pond_c[1]) \
                    < plan.pond_r + 0.18:
                continue
            t, u = _path_dist(x, y, plan.path)
            if t > plan.t_shore - 0.05 and u < 1.3:
                continue
            if group == 'rim' and t > 0.60 and u < 1.9:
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

    # ---- pond: a flat disc whose border ring ends inside the bank (the
    # ground rises above the level from the shore circle outwards)
    NA, NR = 48, 6
    rw = rp + 0.18
    vlist = [(px, py, L)]
    foaml = [0.0]
    rings = []
    for j in range(1, NR + 1):
        r = rw * j / NR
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

    # ---- stream and waterfall: one continuous surface.  The ribbon runs
    # down the valley with its borders sunk into the banks, leaves the rim
    # over a curved lip and falls as a fanned, wavy sheet that breaks into
    # ragged strands and thins out below.
    NS, NC = 16, 6
    NSW = 12
    hw = STREAM_HW
    # the ribbon starts just outside the shore circle: on the bowl's inner
    # dip the ground sinks below the level, and a row there would leave
    # border vertices standing above it
    t0 = min(plan.t_shore + 0.07, 0.97)
    vlist, foaml, rows = [], [], []
    for i in range(NS + 1):
        t = t0 + (1.0 - t0) * i / NS
        x, y = plan._path_point(t)
        # central difference along the path; the clamp keeps it non-zero
        # at both ends (a one-sided difference would collapse there and
        # flip the lateral direction, twisting the last quads)
        xa, ya = plan._path_point(max(t0, t - 0.02))
        xb, yb = plan._path_point(min(1.0, t + 0.02))
        dx, dy = xb - xa, yb - ya
        dl = math.hypot(dx, dy)
        if dl < 1e-9:
            dx, dy, dl = 1.0, 0.0, 1.0
        perp = (-dy / dl, dx / dl)
        gz = plan.height(x, y)
        zc = (plan._bed_v(t) + 0.02) if gz is None else \
            max(plan._bed_v(t) + 0.02, gz + 0.01)
        # at the source the sheet meets the pond flush, never above it
        zc = min(zc, L)
        # the ribbon narrows towards the rim, where a full width sideways
        # could reach past the coast
        hw_t = hw * (1.0 - 0.30 * _smoothstep((t - 0.65) / 0.35))
        # the two border columns sink into the banks, so the water ends
        # inside the ground instead of standing on it
        ze = []
        for sg in (-1.0, 1.0):
            g2 = plan.height(x + perp[0] * hw_t * sg,
                             y + perp[1] * hw_t * sg)
            ze.append(zc if g2 is None else min(zc, g2 - 0.02))
        fm = 0.9 * _smoothstep((t - 0.65) / 0.35)
        row = []
        for k in range(NC + 1):
            f = -1.0 + 2.0 * k / NC
            w = _smoothstep((abs(f) - 0.5) / 0.5)
            zz = zc * (1.0 - w) + (ze[0] if f < 0.0 else ze[1]) * w
            row.append(len(vlist))
            vlist.append((x + perp[0] * hw_t * f, y + perp[1] * hw_t * f, zz))
            foaml.append(fm)
        rows.append(row)
    hw_end = hw * (1.0 - 0.30 * _smoothstep((1.0 - 0.65) / 0.35))
    # ---- the fall continues the same rows over the lip: the flow direction
    # is the path tangent at the rim, the lateral direction its perpendicular
    # (the same frame the last stream row was built with)
    ex, ey = plan._path_point(1.0)
    xa, ya = plan._path_point(0.98)
    tang = (ex - xa, ey - ya)
    tl = math.hypot(*tang)
    if tl < 1e-9:
        tang, tl = (1.0, 0.0), 1.0
    tang = (tang[0] / tl, tang[1] / tl)
    perp = (-tang[1], tang[0])
    z0 = sum(vlist[v][2] for v in rows[-1]) / len(rows[-1])
    ph = plan.fall['ph']
    exra = plan.fall['extra']
    strands = plan.fall['strands']
    for i in range(1, NSW + 1):
        s = i / NSW
        cur = s * s * (3.0 - 2.0 * s)
        row = []
        for k in range(NC + 1):
            f = -1.0 + 2.0 * k / NC
            # ragged lower end: 2 or 3 strands of different length hang
            # further down as smooth lobes across the width.  It must stay
            # smooth across the width, or the sheet corrugates vertically
            # and its faces turn sideways.
            exk = 0.0
            tot = 0.0
            for (sc, sw, sl) in strands:
                exk += sl * math.exp(-((f - sc) / sw) ** 2)
                tot += sl
            # normalised, so overlapping strands never stack the drop
            exk = exra * exk / tot
            z = z0 - (plan.fall_drop + exk) * cur
            # waves across the width, growing with the fall
            z += s * (0.045 * math.sin(2.0 * math.pi * f + 4.0 * s + ph[1])
                      + 0.025 * math.sin(4.6 * math.pi * f
                                         + 7.0 * s + ph[2]))
            # the sheet leans out as it falls and fans wider
            off = 0.8 * s * s + 0.05 * math.sin(3.0 * math.pi * s + ph[0]) * s
            hws = hw_end * (1.0 + 0.9 * s)
            lat = hws * f + 0.06 * math.sin(5.0 * s + 2.0 * f) * s
            row.append(len(vlist))
            vlist.append((ex + tang[0] * off + perp[0] * lat,
                          ey + tang[1] * off + perp[1] * lat, z))
            foaml.append(max(0.05, 1.0 - 1.4 * max(0.0, s - 0.2)))
        rows.append(row)
    flist = []
    for i in range(NS + NSW):
        e0, e1 = rows[i], rows[i + 1]
        for k in range(NC):
            flist.append((e0[k], e1[k], e1[k + 1], e0[k + 1]))
    add_piece(vlist, flist, foaml, (0.0, 0.0, 1.0))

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
            'height': plan.height, 'stream_hw': STREAM_HW,
            'pond': {'center': plan.pond_c, 'radius': plan.pond_r,
                     'level': plan.pond_level},
            'house_site': (hx, hy, plan.house_z),
            'seed': seed}
