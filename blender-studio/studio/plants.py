"""Trees and plants for the floating island (Blender 4.5, bpy only).

``build_plants(island, seed=0)`` takes the dict returned by
``island.build_island(seed)`` (keys ``height``, ``pond``, ``house_site``,
``terrain``, ``rocks``, ``water``) and adds exactly two mesh objects to the
scene collection -- ``Plants_Trees`` and ``Plants_Ground`` -- touching
nothing else.  It returns::

    {'trees': obj, 'plants': obj,
     'tree_spots': [(x, y, trunk_radius), ...]}

where ``trunk_radius`` is the trunk radius at ground level (the root
flare).  ``Trees`` holds 6 to 10 individual trees of two species: a
broad-leaved tree with a slightly bent trunk that widens at the roots, 3 to
6 visible branches and a crown of several bumpy leaf masses with leaf cards
around them (2.5 to 4.5 m high), and a slim conifer with irregular layered
branches (2 to 4 m high).  ``Plants`` holds 5 to 10 bushes, at least 150
grass tufts of bent blades and at least 30 flowers in 2 or 3 colours that
grow in groups, denser at the foot of trees, at stones and around the pond.

Placement rules, for every seed: every plant stands on the ground (its
lowest part 1 to 15 cm below ``height(x, y)`` at its spot, no root hangs in
the air on slopes); no trunk within 3.2 m of the origin, 2.2 m of the house
site, 0.6 m of the straight path from the origin to the house site, in the
pond, stream or waterfall, inside a boulder, or closer than 0.4 m to the
rim; trunks at least 1.3 m apart and crowns that do not swallow each other;
nothing but grass and flowers under 25 cm in the meadow (radius 3 m), and
no plant at all in the water or on the 0.4 m wide path.

Same seed gives bit-identical meshes; both objects together stay under
60,000 triangles.  All randomness comes from ``random.Random(seed * 6151 +
3)``.  The per-point attribute ``nd_tone`` (0..1, brighter towards the top
and outside of every crown, up the grass blades and towards the petal tips)
drives the colour variation of the ``bark``, ``leaves``, ``grass`` and
``flower`` nature materials.
"""

import math
import random

import bpy

from .uv import unwrap

__all__ = ["build_plants"]

_TONE = "nd_tone"

# placement margins, all a little beyond the task limits so that every seed
# has slack to place 6..10 trees
_R_MIN = 3.45          # trunks this far from the origin (limit 3.2)
_RIM_R = 0.50          # trunk centre this far from the rim (limit 0.4)
_HOUSE_R = 2.35        # trunk centre this far from the house site
_TRUNK_GAP = 1.35      # trunks at least this far apart (limit 1.3)
_SLOPE_T = 0.20        # max ground slope within 0.5 m of a trunk
_SLOPE_S = 0.30        # max ground slope for bushes, tufts and flowers
_BUSH_R = 3.90         # bush centres this far from the origin
_SINK_T = (0.030, 0.060)   # trunk base sink below the ground (m)
_SINK_S = (0.020, 0.080)   # small plant root sink below the ground (m)

_FLOWER_COLORS = ((0.92, 0.70, 0.10),    # warm yellow
                  (0.88, 0.26, 0.32),    # coral red
                  (0.70, 0.52, 0.95))    # soft violet


# ------------------------------------------------------------ small helpers
def _clamp01(t):
    return 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def _f32(x):
    import struct
    return struct.unpack("f", struct.pack("f", x))[0]


# --------------------------------------------------------------- site probe
class _Site:
    """Everything ``build_plants`` may probe on the island dict."""

    def __init__(self, island):
        self.h = island['height']
        self.water = island['water']
        self.rocks = island['rocks']
        self.pond = island['pond']
        hx, hy, _hz = island['house_site']
        self.house = (hx, hy)
        self.seg = (0.0, 0.0, hx, hy)

    def ground(self, x, y):
        return self.h(x, y)

    def wet(self, x, y):
        """True when water covers (x, y): the pond disc, the stream ribbon
        or the waterfall sheet, wherever it is."""
        g = self.h(x, y)
        if g is None:
            return True
        hit, loc, _n, _i = self.water.ray_cast((x, y, 25.0),
                                               (0.0, 0.0, -1.0))
        return bool(hit) and loc.z > g - 0.03

    def wet_ring(self, x, y, r, n=8):
        for i in range(n):
            a = 2.0 * math.pi * i / n
            if self.wet(x + r * math.cos(a), y + r * math.sin(a)):
                return True
        return False

    def boulder(self, x, y):
        """True when a boulder surface stands above the ground at (x, y)."""
        g = self.h(x, y)
        if g is None:
            return True
        hit, loc, _n, _i = self.rocks.ray_cast((x, y, 25.0),
                                               (0.0, 0.0, -1.0))
        return bool(hit) and loc.z > g + 0.03

    def boulder_ring(self, x, y, r, n=6):
        for i in range(n):
            a = 2.0 * math.pi * i / n
            if self.boulder(x + r * math.cos(a), y + r * math.sin(a)):
                return True
        return False

    def path_dist(self, x, y):
        return _seg_dist(x, y, self.seg[0], self.seg[1],
                         self.seg[2], self.seg[3])

    def rim_clear(self, x, y, r):
        """True when the disc of radius r around (x, y) is on the island
        (the height function is None off the island)."""
        for i in range(12):
            a = 2.0 * math.pi * i / 12.0
            if self.h(x + r * math.cos(a), y + r * math.sin(a)) is None:
                return False
        return True

    def slope_ok(self, x, y, rad, limit):
        g = self.h(x, y)
        if g is None:
            return False
        for i in range(8):
            a = 2.0 * math.pi * i / 8.0
            g2 = self.h(x + rad * math.cos(a), y + rad * math.sin(a))
            if g2 is None or abs(g2 - g) / rad > limit:
                return False
        return True


# ------------------------------------------------------------------- plan
def _crown_radius(species, H):
    if species == 'broad':
        return 0.30 * H + 0.05
    return 0.24 * H + 0.10


def _extent(species, cr):
    """Bound on how far any vertex of the crown reaches horizontally from
    the trunk axis (see the builders: branch reach, blob radii, card sizes)."""
    if species == 'broad':
        return 0.52 * cr + 0.82
    return 0.85 * cr + 0.38


def _tree_record(site, rng, x, y, species, H):
    """One individual tree: species, size, bend, branch count, sink."""
    if species == 'broad':
        n_br = rng.randint(3, 6)
        bend = rng.uniform(0.08, 0.30)
    else:
        n_br = rng.randint(4, 6)          # layers of the conifer
        bend = rng.uniform(0.03, 0.13)
    rec = {'x': x, 'y': y, 'g': site.ground(x, y), 'species': species,
           'H': H, 'cr': _crown_radius(species, H),
           'ext': _extent(species, _crown_radius(species, H)),
           'sink': rng.uniform(*_SINK_T), 'n_br': n_br,
           'bend_a': rng.uniform(0.0, 2.0 * math.pi),
           'bend_m': bend * (H / 3.5),
           'ph': rng.uniform(0.0, 2.0 * math.pi),
           'tr': rng.uniform(0.085, 0.135) if species == 'broad'
                 else rng.uniform(0.055, 0.085)}
    rec['Rf'] = rec['tr'] * rng.uniform(2.4, 2.9)
    return rec


def _tree_ok(site, placed, x, y, ext, gap_crown):
    """All placement rules for one trunk, against the trees already placed.
    ``ext`` is the crown reach bound: the whole crown stays off the path."""
    if math.hypot(x, y) < _R_MIN:
        return False
    if site.path_dist(x, y) < 0.25 + ext:
        return False
    if math.hypot(x - site.house[0], y - site.house[1]) < _HOUSE_R:
        return False
    if site.wet_ring(x, y, 0.55):
        return False
    if site.boulder(x, y) or site.boulder_ring(x, y, 0.40):
        return False
    if not site.rim_clear(x, y, _RIM_R):
        return False
    if not site.slope_ok(x, y, 0.45, _SLOPE_T):
        return False
    for (ox, oy, oext) in placed:
        d = math.hypot(x - ox, y - oy)
        if d < _TRUNK_GAP or d < ext + oext + gap_crown:
            return False
    return True


def _height_band(heights, lo, hi):
    """A height in [lo, hi] at least 0.16 m away from every placed height,
    drawn from the allowed bands; None when the bands are too thin."""
    bands = []
    prev = lo
    for hh in sorted(heights):
        a0, a1 = hh - 0.16, hh + 0.16
        if a1 <= prev or a0 >= hi:
            continue
        if a0 > prev:
            bands.append((prev, min(a0, hi)))
        prev = max(prev, a1)
    if prev < hi:
        bands.append((prev, hi))
    bands = [(a, b) for (a, b) in bands if b - a > 0.02]
    if not bands:
        return None
    return bands


def _pick_height(heights, lo, hi, rng):
    bands = _height_band(heights, lo, hi)
    if bands is None:
        return None
    tot = sum(b - a for (a, b) in bands)
    u = rng.random() * tot
    for (a, b) in bands:
        if u <= b - a:
            return rng.uniform(a, b)
        u -= b - a
    return rng.uniform(*bands[-1])


def _plan_trees(site, rng):
    n_broad = rng.randint(3, 4)
    n_con = rng.randint(3, 4)
    need = {'broad': n_broad, 'con': n_con}
    recs = []            # placed records
    placed = []          # (x, y, extent bound) for the spacing checks
    heights = []
    # three passes: strict margins first, then looser, so that 6 trees
    # always fit even on a cramped island
    for (gap_crown, slope, rho_max) in ((0.10, _SLOPE_T, 6.7),
                                        (0.0, 0.24, 7.0),
                                        (0.0, 0.28, 7.2)):
        tries = 0
        while (need['broad'] + need['con'] > 0) and tries < 5000:
            tries += 1
            a = rng.uniform(0.0, 2.0 * math.pi)
            rho = _R_MIN + rng.random() * (rho_max - _R_MIN)
            x, y = rho * math.cos(a), rho * math.sin(a)
            # species: the one with more left, ties broken at random
            if need['broad'] and need['con']:
                sp = 'broad' if (need['broad'] > need['con']
                                 or (need['broad'] == need['con']
                                     and rng.random() < 0.5)) else 'con'
            else:
                sp = 'broad' if need['broad'] else 'con'
            lo, hi = (2.6, 4.4) if sp == 'broad' else (2.0, 3.9)
            H = _pick_height(heights, lo, hi, rng)
            if H is None:
                continue
            cr = _crown_radius(sp, H)
            ext = _extent(sp, cr)
            if not _tree_ok(site, placed, x, y, ext, gap_crown):
                continue
            rec = _tree_record(site, rng, x, y, sp, H)
            recs.append(rec)
            placed.append((x, y, ext))
            heights.append(H)
            need[sp] -= 1
        if need['broad'] + need['con'] == 0:
            break
    if len(recs) < 6 or need['broad'] or need['con']:
        raise RuntimeError(f"only {len(recs)} tree spots placed "
                           f"(still needing {need})")
    return recs


def _plan_bushes(site, rng, trees):
    n = rng.randint(6, 8)
    recs = []
    tries = 0
    while len(recs) < n and tries < 5000:
        tries += 1
        a = rng.uniform(0.0, 2.0 * math.pi)
        rho = _BUSH_R + rng.random() * 2.8
        x, y = rho * math.cos(a), rho * math.sin(a)
        if site.path_dist(x, y) < 1.05:
            continue
        if math.hypot(x - site.house[0], y - site.house[1]) < 2.6:
            continue
        if site.wet_ring(x, y, 0.55):
            continue
        if site.boulder(x, y) or site.boulder_ring(x, y, 0.45):
            continue
        if not site.rim_clear(x, y, 0.60):
            continue
        if not site.slope_ok(x, y, 0.5, _SLOPE_S):
            continue
        if any(math.hypot(x - t['x'], y - t['y']) < 1.30 for t in trees):
            continue
        if any(math.hypot(x - b['x'], y - b['y']) < 1.60 for b in recs):
            continue
        recs.append({'x': x, 'y': y, 'g': site.ground(x, y),
                     'sink': rng.uniform(0.03, 0.09),
                     'n': rng.randint(2, 4),
                     'r0': rng.uniform(0.24, 0.36),
                     'spin': rng.uniform(0.0, 2.0 * math.pi)})
    if len(recs) < 5:
        raise RuntimeError(f"only {len(recs)} bush spots placed")
    return recs


def _plan_small(site, rng, trees, bushes):
    """Grass tufts and flowers, in groups: at the foot of every tree,
    around the pond shore and at the stones, then scattered up to the
    counts.  Returns (tuft records, flower records, palette)."""
    tufts = []
    flowers = []
    taken = []            # (x, y) of every placed small plant
    n_col = rng.randint(2, 3)
    order = [0, 1, 2]
    rng.shuffle(order)
    colors = [_FLOWER_COLORS[i] for i in order[:n_col]]

    def free(x, y, rmin):
        for (tx, ty) in taken:
            if math.hypot(x - tx, y - ty) < rmin:
                return False
        return True

    def ok_site(x, y, rmin):
        if site.path_dist(x, y) < 0.42:
            return False
        if site.wet(x, y) or site.wet_ring(x, y, 0.22, 6):
            return False
        if site.boulder(x, y):
            return False
        if not site.rim_clear(x, y, 0.20):
            return False
        if not site.slope_ok(x, y, 0.35, _SLOPE_S):
            return False
        if math.hypot(x, y) < 0.55:
            return False
        if not free(x, y, rmin):
            return False
        for b in bushes:
            if math.hypot(x - b['x'], y - b['y']) < 0.95:
                return False
        for t in trees:
            if math.hypot(x - t['x'], y - t['y']) < 0.50:
                return False
        return True

    def add_tuft(x, y):
        tufts.append({'x': x, 'y': y, 'g': site.ground(x, y),
                      'sink': rng.uniform(*_SINK_S)})
        taken.append((x, y))

    def add_flower(x, y, ci):
        flowers.append({'x': x, 'y': y, 'g': site.ground(x, y),
                        'sink': rng.uniform(*_SINK_S), 'ci': ci})
        taken.append((x, y))

    def group_tufts(cx, cy, n, rad):
        got = 0
        for _ in range(50):
            if got >= n:
                break
            a = rng.uniform(0.0, 2.0 * math.pi)
            r = rad * (0.45 + 0.55 * rng.random())
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if ok_site(x, y, 0.26):
                add_tuft(x, y)
                got += 1

    def group_flowers(cx, cy, n, rad, ci):
        got = 0
        for _ in range(50):
            if got >= n:
                break
            a = rng.uniform(0.0, 2.0 * math.pi)
            r = rad * rng.random()
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            if ok_site(x, y, 0.24):
                add_flower(x, y, ci)
                got += 1

    # ---- at the foot of every tree: tufts all around, flowers in a group
    cluster = 0
    for t in trees:
        group_tufts(t['x'], t['y'], rng.randint(4, 6), 1.8)
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(0.6, 1.5)
        ax, ay = t['x'] + r * math.cos(a), t['y'] + r * math.sin(a)
        group_flowers(ax, ay, rng.randint(4, 5), 0.32, cluster % n_col)
        cluster += 1
    # ---- around the pond shore
    pc = site.pond['center']
    rp = site.pond['radius']
    n_sh = rng.randint(3, 4)
    for k in range(n_sh):
        cx = cy = None
        for _ in range(40):
            a = rng.uniform(0.0, 2.0 * math.pi)
            d = rp + rng.uniform(0.50, 1.15)
            cx, cy = pc[0] + d * math.cos(a), pc[1] + d * math.sin(a)
            if not site.wet_ring(cx, cy, 0.30):
                break
        else:
            continue
        group_tufts(cx, cy, rng.randint(4, 6), 0.75)
        group_flowers(cx, cy, rng.randint(4, 5), 0.35, (k + 1) % n_col)
        cluster += 1
    # ---- at the stones: find boulder surfaces, plant at their feet
    anchors = []
    for _ in range(90):
        a = rng.uniform(0.0, 2.0 * math.pi)
        rho = 3.3 + rng.random() * 3.7
        x, y = rho * math.cos(a), rho * math.sin(a)
        if not site.boulder(x, y):
            continue
        if any(math.hypot(x - ax, y - ay) < 1.6 for (ax, ay) in anchors):
            continue
        anchors.append((x, y))
        if len(anchors) >= 6:
            break
    for (ax, ay) in anchors:
        a0 = rng.uniform(0.0, 2.0 * math.pi)
        for k in range(rng.randint(3, 5)):
            a = a0 + k * 2.0 * math.pi / 5.0 + rng.uniform(-0.4, 0.4)
            r = rng.uniform(0.45, 0.95)
            x, y = ax + r * math.cos(a), ay + r * math.sin(a)
            if ok_site(x, y, 0.26):
                add_tuft(x, y)
        group_flowers(ax, ay, rng.randint(2, 3), 0.40,
                      cluster % n_col)
        cluster += 1
    # ---- scatter: fill up the tuft count, on and off the meadow
    target = rng.randint(300, 360)
    tries = 0
    while len(tufts) < target and tries < 8000:
        tries += 1
        a = rng.uniform(0.0, 2.0 * math.pi)
        rho = 0.55 + rng.random() * 6.3
        x, y = rho * math.cos(a), rho * math.sin(a)
        if ok_site(x, y, 0.26):
            add_tuft(x, y)
    # ---- scatter flowers: next to a flower of the same colour, so every
    # flower grows in a group of its colour
    target_f = max(40, len(flowers) + 6)
    tries = 0
    while len(flowers) < target_f and flowers and tries < 4000:
        tries += 1
        f = flowers[rng.randrange(len(flowers))]
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(0.30, 0.70)
        x, y = f['x'] + r * math.cos(a), f['y'] + r * math.sin(a)
        if ok_site(x, y, 0.24):
            add_flower(x, y, f['ci'])
    if len(tufts) < 150 or len(flowers) < 30:
        raise RuntimeError(f"too few plants: {len(tufts)} tufts, "
                           f"{len(flowers)} flowers")
    return tufts, flowers, colors


def _plan_all(site, rng):
    trees = _plan_trees(site, rng)
    bushes = _plan_bushes(site, rng, trees)
    tufts, flowers, colors = _plan_small(site, rng, trees, bushes)
    return {'trees': trees, 'bushes': bushes, 'tufts': tufts,
            'flowers': flowers, 'colors': colors}


# ---------------------------------------------------------- mesh building
class _MeshBuf:
    """Vertices, faces, material per face and tone per vertex."""

    def __init__(self):
        self.verts = []
        self.faces = []
        self.fmat = []
        self.vtone = []

    def add(self, vlist, flist, mat, tones):
        base = len(self.verts)
        self.verts.extend(vlist)
        self.vtone.extend(tones)
        for f in flist:
            self.faces.append(tuple(base + i for i in f))
            self.fmat.append(mat)

    def add_joint(self, vlist, parts, tones):
        """One vertex list, several face groups with their own material.
        ``parts`` is a list of (local face list, material)."""
        base = len(self.verts)
        self.verts.extend(vlist)
        self.vtone.extend(tones)
        for (flist, mat) in parts:
            for f in flist:
                self.faces.append(tuple(base + i for i in f))
                self.fmat.append(mat)


def _sheet_orient(vlist, flist, want):
    """Flip every face of an open sheet so that its first face normal
    points along ``want`` (all faces of a sheet wind the same way)."""
    f0 = flist[0]
    p0, p1, p2 = vlist[f0[0]], vlist[f0[1]], vlist[f0[2]]
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    if nx * want[0] + ny * want[1] + nz * want[2] < 0.0:
        flist = [tuple(reversed(f)) for f in flist]
    return flist


def _tone_around(c, axis_xy, p):
    """0..1: brighter towards the top and towards the outside of the crown
    (away from the tree axis), darker below and inside."""
    dx, dy, dz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    dl = math.hypot(dx, dy, dz)
    if dl < 1e-9:
        return 0.5
    dz /= dl
    dhl = math.hypot(dx, dy)
    ahx, ahy = c[0] - axis_xy[0], c[1] - axis_xy[1]
    al = math.hypot(ahx, ahy)
    if dhl > 1e-9 and al > 1e-9:
        oh = (dx / dhl) * (ahx / al) + (dy / dhl) * (ahy / al)
    else:
        oh = 0.0
    return _clamp01(0.5 + 0.42 * dz + 0.30 * oh)


def _add_blob(rng, c, r, axis_xy, nlon=7, nlat=4, noise=0.26, zsq=0.85,
              fix_top=False):
    """One bumpy faceted leaf mass: a lat/long sphere with per-vertex
    radial noise, so the outline is leafy and never a smooth ball.
    Returns (verts, faces, tones)."""
    cx, cy, cz = c
    verts = []
    faces = []
    poles = []
    for sz in (-1.0, 1.0):
        f = 1.0 if (fix_top and sz > 0.0) else 1.0 + rng.uniform(-noise,
                                                                 noise)
        poles.append(len(verts))
        verts.append((cx, cy, cz + sz * zsq * r * f))
    rings = []
    for j in range(1, nlat):
        phi = math.pi * j / nlat
        ring = []
        for i in range(nlon):
            lam = 2.0 * math.pi * i / nlon + 0.3
            f = 1.0 + rng.uniform(-noise, noise)
            ring.append(len(verts))
            verts.append((cx + r * f * math.sin(phi) * math.cos(lam),
                          cy + r * f * math.sin(phi) * math.sin(lam),
                          cz + zsq * r * f * math.cos(phi)))
        rings.append(ring)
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
    tones = [_tone_around(c, axis_xy, v) for v in verts]
    return verts, faces, tones


def _add_card(mesh, rng, base, normal, size, tone, mat):
    """One leaf card: a single open quad, normal along ``normal``."""
    nx, ny, nz = normal
    if abs(nz) < 0.9:
        ref = (0.0, 0.0, 1.0)
    else:
        ref = (1.0, 0.0, 0.0)
    ux = ny * ref[2] - nz * ref[1]
    uy = nz * ref[0] - nx * ref[2]
    uz = nx * ref[1] - ny * ref[0]
    ul = math.hypot(ux, uy, uz) or 1.0
    ux, uy, uz = ux / ul, uy / ul, uz / ul
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    an = rng.uniform(0.0, 2.0 * math.pi)
    pts = []
    for k in range(4):
        th = an + k * math.pi / 2.0 + rng.uniform(-0.25, 0.25)
        rr = size * rng.uniform(0.55, 1.0)
        pts.append((base[0] + ux * math.cos(th) * rr
                    + vx * math.sin(th) * rr,
                    base[1] + uy * math.cos(th) * rr
                    + vy * math.sin(th) * rr,
                    base[2] + uz * math.cos(th) * rr
                    + vz * math.sin(th) * rr))
    flist = _sheet_orient(pts, [(0, 1, 2, 3)], normal)
    mesh.add(pts, flist, mat, [tone] * 4)


def _add_blob_cards(mesh, rng, c, r, axis_xy, mat, n, size_max=0.14,
                    zc_max=1.0):
    """n leaf cards floating close around a leaf mass."""
    for _ in range(n):
        zc = rng.uniform(-0.30, zc_max)
        rh = math.sqrt(max(0.0, 1.0 - zc * zc))
        th = rng.uniform(0.0, 2.0 * math.pi)
        d = (rh * math.cos(th), rh * math.sin(th), zc)
        base = (c[0] + d[0] * r * 0.96, c[1] + d[1] * r * 0.96,
                c[2] + d[2] * r * 0.96)
        size = rng.uniform(0.09, size_max)
        tone = _tone_around(c, axis_xy, base)
        _add_card(mesh, rng, base, d, size, tone, mat)


def _add_tube(rng, pts, radii, sides):
    """A closed tapered tube through 3D points with flat caps at both ends.
    Returns (verts, faces).  The ring frame is built per point from the
    local direction, so short gently curved branches do not twist."""
    verts = []
    faces = []
    rings = []
    n = len(pts)
    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1][0] - p[0], pts[1][1] - p[1], pts[1][2] - p[2])
        elif i == n - 1:
            t = (p[0] - pts[i - 1][0], p[1] - pts[i - 1][1],
                 p[2] - pts[i - 1][2])
        else:
            t = (pts[i + 1][0] - pts[i - 1][0],
                 pts[i + 1][1] - pts[i - 1][1],
                 pts[i + 1][2] - pts[i - 1][2])
        tl = math.hypot(*t) or 1.0
        t = (t[0] / tl, t[1] / tl, t[2] / tl)
        if abs(t[2]) < 0.95:
            ref = (0.0, 0.0, 1.0)
        else:
            ref = (1.0, 0.0, 0.0)
        ux = t[1] * ref[2] - t[2] * ref[1]
        uy = t[2] * ref[0] - t[0] * ref[2]
        uz = t[0] * ref[1] - t[1] * ref[0]
        ul = math.hypot(ux, uy, uz) or 1.0
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        vx = t[1] * uz - t[2] * uy
        vy = t[2] * ux - t[0] * uz
        vz = t[0] * uy - t[1] * ux
        r = radii[i]
        ring = []
        a0 = rng.uniform(0.0, 2.0 * math.pi)
        for j in range(sides):
            a = a0 + 2.0 * math.pi * j / sides
            ca, sa = math.cos(a), math.sin(a)
            ring.append(len(verts))
            verts.append((p[0] + r * (ux * ca + vx * sa),
                          p[1] + r * (uy * ca + vy * sa),
                          p[2] + r * (uz * ca + vz * sa)))
        rings.append(ring)
    for i in range(n - 1):
        e0, e1 = rings[i], rings[i + 1]
        for j in range(sides):
            j2 = (j + 1) % sides
            faces.append((e0[j], e0[j2], e1[j2], e1[j]))
    # caps: fans over the first and the last ring to a centre vertex
    c0 = len(verts)
    verts.append(pts[0])
    c1 = len(verts)
    verts.append(pts[-1])
    for j in range(sides):
        j2 = (j + 1) % sides
        faces.append((c0, rings[0][j2], rings[0][j]))
        faces.append((c1, rings[-1][j], rings[-1][j2]))
    return verts, faces


def _add_tube_to(mesh, rng, pts, radii, sides, mat, tone=0.5):
    verts, faces = _add_tube(rng, pts, radii, sides)
    mesh.add(verts, faces, mat, [tone] * len(verts))


def _spine_factory(rec, Ht):
    """The bent trunk spine of one tree: a point at parameter t (0..1)."""
    x, y, g = rec['x'], rec['y'], rec['g']
    bend_a, bend_m = rec['bend_a'], rec['bend_m']
    ph = rec['ph']

    def spine(t):
        z = Ht * t
        lat = bend_m * t ** 1.7
        ang = bend_a + 0.45 * math.sin(2.0 * t + ph) * t
        return (x + lat * math.cos(ang), y + lat * math.sin(ang), g + z)

    return spine


def _add_trunk(mesh, rng, site, rec, mat, n=7):
    """Closed trunk: a bent spine, a root flare that widens at the bottom,
    the bottom ring sunk per-vertex into the ground (no root hangs)."""
    x, y, g, H = rec['x'], rec['y'], rec['g'], rec['H']
    broad = rec['species'] == 'broad'
    Ht = 0.68 * H if broad else 0.97 * H
    sink = rec['sink']
    tr0, Rf = rec['tr'], rec['Rf']
    spine = _spine_factory(rec, Ht)

    def radius(zr):
        taper = tr0 + (0.040 - tr0) * (zr / Ht) ** 1.1
        return taper + (Rf - tr0) * math.exp(-zr / 0.16)

    verts = []
    faces = []
    # buried bottom ring: every vertex sunk below the local ground
    ring0 = []
    a_off = rng.uniform(0.0, 2.0 * math.pi / n)
    for i in range(n):
        a = a_off + 2.0 * math.pi * i / n
        vx = x + Rf * math.cos(a)
        vy = y + Rf * math.sin(a)
        gv = site.ground(vx, vy)
        base = g if gv is None else min(g, gv)
        ring0.append(len(verts))
        verts.append((vx, vy, max(base - sink, g - 0.135)))
    cz0 = min(verts[v][2] for v in ring0) - 0.015
    cap0 = len(verts)
    verts.append((x, y, cz0))
    for i in range(n):
        i2 = (i + 1) % n
        faces.append((cap0, ring0[i2], ring0[i]))
    # rings up the spine
    if broad:
        zr_list = [0.06] + [Ht * (i / 6.0) ** 1.25 for i in range(1, 7)]
    else:
        zr_list = [0.05] + [Ht * (i / 8.0) ** 1.2 for i in range(1, 9)]
    rings = [ring0]
    for zr in zr_list:
        c = spine(zr / Ht)
        r = radius(zr)
        ring = []
        ao = rng.uniform(0.0, 2.0 * math.pi / n)
        for i in range(n):
            a = ao + 2.0 * math.pi * i / n
            ring.append(len(verts))
            verts.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a),
                          g + zr))
        rings.append(ring)
    for k in range(len(rings) - 1):
        e0, e1 = rings[k], rings[k + 1]
        for i in range(n):
            i2 = (i + 1) % n
            faces.append((e0[i], e0[i2], e1[i2], e1[i]))
    # top cap: fan over the last ring to the spine top
    capt = len(verts)
    verts.append(spine(1.0))
    last = rings[-1]
    for i in range(n):
        i2 = (i + 1) % n
        faces.append((capt, last[i], last[i2]))
    mesh.add(verts, faces, mat, [0.5] * len(verts))


def _add_broad_tree(mesh, rng, site, rec, m_bark, m_leaf):
    x, y, g, H = rec['x'], rec['y'], rec['g'], rec['H']
    cr, ext = rec['cr'], rec['ext']
    Ht = 0.68 * H
    _add_trunk(mesh, rng, site, rec, m_bark)
    spine = _spine_factory(rec, Ht)
    tr0, Rf = rec['tr'], rec['Rf']

    def radius(zr):
        return (tr0 + (0.040 - tr0) * (zr / Ht) ** 1.1) \
            + (Rf - tr0) * math.exp(-zr / 0.16)

    # visible branches, spread around the trunk with the golden angle
    tips = []
    n_br = rec['n_br']
    lim = 0.52 * cr + 0.08
    for k in range(n_br):
        tb = 0.45 + 0.50 * (k + rng.uniform(0.15, 0.85)) / n_br
        a = (rec['bend_a'] + math.pi * 0.5 + k * 2.399963
             + rng.uniform(-0.45, 0.45))
        dx, dy = math.cos(a), math.sin(a)
        p0 = spine(tb)
        r_at = radius(Ht * tb)
        p0 = (p0[0] - dx * r_at * 0.75, p0[1] - dy * r_at * 0.75, p0[2])
        L = H * rng.uniform(0.15, 0.24)
        lat0 = rec['bend_m'] * tb ** 1.7
        L = min(L, max(0.30, (lim - lat0) / 0.95))
        L = max(L, 0.30)
        p1 = (p0[0] + dx * 0.55 * L, p0[1] + dy * 0.55 * L,
              p0[2] + 0.30 * L)
        p2 = (p0[0] + dx * 0.95 * L, p0[1] + dy * 0.95 * L,
              p0[2] + 0.52 * L)
        sc = min(1.2, max(0.7, H / 3.5))
        _add_tube_to(mesh, rng, [p0, p1, p2],
                     [0.050 * sc, 0.030 * sc, 0.013 * sc], 6, m_bark)
        tips.append((p2, a))
    # crown: a top mass over the spine (its fixed top pole lands exactly
    # on H) plus one bumpy mass per branch tip, with leaf cards around
    r_top = cr * rng.uniform(0.42, 0.55)
    top = spine(1.0)
    c_top = (top[0], top[1], g + H - 0.85 * r_top)
    bv, bf, bt = _add_blob(rng, c_top, r_top, (x, y), fix_top=True)
    mesh.add(bv, bf, m_leaf, bt)
    _add_blob_cards(mesh, rng, c_top, r_top, (x, y), m_leaf,
                    rng.randint(15, 20), size_max=0.12, zc_max=0.30)
    for k in range(2):
        t_mid = 0.72 + 0.14 * k
        c_mid = spine(t_mid)
        a = rec['bend_a'] + 1.7 + k * 2.6
        r_m = cr * rng.uniform(0.36, 0.46)
        c_mid = (c_mid[0] + math.cos(a) * 0.30 * cr,
                 c_mid[1] + math.sin(a) * 0.30 * cr,
                 c_mid[2] + 0.10 * cr)
        bv, bf, bt = _add_blob(rng, c_mid, r_m, (x, y))
        mesh.add(bv, bf, m_leaf, bt)
        _add_blob_cards(mesh, rng, c_mid, r_m, (x, y), m_leaf,
                        rng.randint(14, 18), size_max=0.15)
    for (p2, a) in tips:
        r_b = cr * rng.uniform(0.34, 0.42)
        r_b = min(max(r_b, 0.24), 0.52)
        c = (p2[0] + math.cos(a) * 0.04, p2[1] + math.sin(a) * 0.04,
             p2[2] + 0.04)
        d = math.hypot(c[0] - x, c[1] - y)
        if d > lim:
            s = lim / d
            c = (x + (c[0] - x) * s, y + (c[1] - y) * s, c[2])
        bv, bf, bt = _add_blob(rng, c, r_b, (x, y))
        mesh.add(bv, bf, m_leaf, bt)
        _add_blob_cards(mesh, rng, c, r_b, (x, y), m_leaf,
                        rng.randint(18, 24), size_max=0.15)


def _add_conifer(mesh, rng, site, rec, m_bark, m_leaf):
    x, y, g, H = rec['x'], rec['y'], rec['g'], rec['H']
    cr = rec['cr']
    Ht = 0.97 * H
    _add_trunk(mesh, rng, site, rec, m_bark, n=6)
    spine = _spine_factory(rec, Ht)
    # the slim top spike above the trunk cap
    top = spine(1.0)
    base = spine(0.93)
    _add_tube_to(mesh, rng, [base, (top[0], top[1], g + H)],
                 [0.030, 0.004], 5, m_bark)
    # irregular layered branches: every layer a different count, reach,
    # droop and spin, the layers shrinking towards the top
    n_lay = rec['n_br']
    z0, z1 = 0.38 * H, 0.90 * H
    for k in range(n_lay):
        f = k / max(1, n_lay - 1)
        zk = g + z0 + (z1 - z0) * f + rng.uniform(-0.02, 0.02) * H
        taper = 1.0 - 0.55 * f
        a0 = rng.uniform(0.0, 2.0 * math.pi)
        n_b = rng.randint(6, 7)
        sc = min(1.2, max(0.7, H / 3.0))
        for j in range(n_b):
            a = a0 + 2.0 * math.pi * j / n_b + rng.uniform(-0.35, 0.35)
            dx, dy = math.cos(a), math.sin(a)
            L = cr * taper * rng.uniform(0.55, 0.85)
            droop = L * rng.uniform(0.10, 0.35)
            c = spine((zk - g) / Ht)
            p0 = (c[0] - dx * 0.03, c[1] - dy * 0.03, zk)
            p1 = (p0[0] + dx * 0.55 * L, p0[1] + dy * 0.55 * L,
                  p0[2] - 0.35 * droop)
            p2 = (p0[0] + dx * L, p0[1] + dy * L, p0[2] - droop)
            _add_tube_to(mesh, rng, [p0, p1, p2],
                         [0.035 * sc, 0.020 * sc, 0.010 * sc], 5, m_bark)
            # leaf cards hugging the branch, denser towards the tip
            for (s, tone) in ((0.45, 0.50), (0.70, 0.68), (1.0, 0.92)):
                bx = p0[0] + (p2[0] - p0[0]) * s + rng.uniform(-0.025, 0.025)
                by = p0[1] + (p2[1] - p0[1]) * s + rng.uniform(-0.025, 0.025)
                bz = p0[2] + (p2[2] - p0[2]) * s - 0.02
                d = (dx * 0.6 + rng.uniform(-0.6, 0.6),
                     dy * 0.6 + rng.uniform(-0.6, 0.6),
                     rng.uniform(0.3, 1.0))
                dl = math.hypot(*d) or 1.0
                _add_card(mesh, rng, (bx, by, bz),
                          (d[0] / dl, d[1] / dl, d[2] / dl),
                          rng.uniform(0.10, 0.15),
                          _clamp01(tone + rng.uniform(-0.08, 0.08)),
                          m_leaf)
            # and a bumpy mass at most tips, so the layer reads as foliage
            if rng.random() < 0.70:
                r_b = rng.uniform(0.10, 0.16)
                c2 = (p2[0], p2[1], p2[2] + 0.02)
                bv, bf, bt = _add_blob(rng, c2, r_b, (x, y), noise=0.25)
                mesh.add(bv, bf, m_leaf, bt)


def _add_bush(mesh, rng, rec, m_leaf):
    x, y, g = rec['x'], rec['y'], rec['g']
    sink = rec['sink']
    n = rec['n']
    r0 = rec['r0']
    # blob centres: the first over the spot, the others around it
    centers = [(x, y, g + 0.9 * r0)]
    radii = [r0]
    for k in range(1, n):
        a = rec['spin'] + k * 2.399963 + rng.uniform(-0.4, 0.4)
        d = rng.uniform(0.12, 0.22)
        r_k = max(0.18, r0 * (1.0 - 0.18 * k) * rng.uniform(0.8, 1.1))
        centers.append((x + d * math.cos(a), y + d * math.sin(a),
                        g + 0.9 * r_k))
        radii.append(r_k)
    # build every mass, then sink the whole bush until its lowest vertex
    # is 3 to 9 cm below the ground (no part of it floats)
    parts = []
    minz = 1e9
    for (c, r) in zip(centers, radii):
        bv, bf, bt = _add_blob(rng, c, r, (x, y))
        parts.append((bv, bf, bt))
        for v in bv:
            minz = min(minz, v[2])
    dz = (g - sink) - minz
    for (bv, bf, bt) in parts:
        sv = [(v[0], v[1], v[2] + dz) for v in bv]
        mesh.add(sv, bf, m_leaf, bt)
    # leaf cards around the masses, none dipping far below the ground
    for (c, r) in zip(centers, radii):
        cs = (c[0], c[1], c[2] + dz)
        for _ in range(rng.randint(5, 8)):
            zc = rng.uniform(-0.15, 1.0)
            rh = math.sqrt(max(0.0, 1.0 - zc * zc))
            th = rng.uniform(0.0, 2.0 * math.pi)
            d = (rh * math.cos(th), rh * math.sin(th), zc)
            base = (cs[0] + d[0] * r * 0.97, cs[1] + d[1] * r * 0.97,
                    cs[2] + d[2] * r * 0.97)
            size = rng.uniform(0.08, 0.12)
            tone = _tone_around(cs, (x, y), base)
            _add_card(mesh, rng, base, d, size, tone, m_leaf)


def _add_tuft(mesh, rng, rec, m_grass):
    """One grass tuft: 4 to 7 bent blades sharing a single root vertex,
    sunk below the ground."""
    x, y, g = rec['x'], rec['y'], rec['g']
    zr = g - rec['sink']
    n_b = rng.randint(5, 8)
    verts = [(x, y, zr)]
    faces = []
    tones = [0.05]
    for k in range(n_b):
        phi = 2.0 * math.pi * k / n_b + rng.uniform(-0.5, 0.5)
        dx, dy = math.cos(phi), math.sin(phi)
        px, py = -dy, dx
        Lb = rng.uniform(0.14, 0.26)
        w0 = rng.uniform(0.022, 0.032)

        def P(s, sgn):
            reach = Lb * (0.78 * s - 0.16 * s * s)
            h = Lb * (1.05 * s - 0.45 * s * s)
            w = w0 * (1.0 - 0.72 * s)
            return (x + dx * reach + px * w * sgn,
                    y + dy * reach + py * w * sgn,
                    zr + h)

        lv = [(x, y, zr), P(0.45, 1), P(0.45, -1),
              P(0.78, 1), P(0.78, -1), P(1.0, 0)]
        fl = [(0, 1, 2), (1, 3, 4, 2), (2, 4, 5)]
        fl = _sheet_orient(lv, fl, (0.0, 0.0, 1.0))
        base = len(verts)
        verts.extend(lv[1:])
        for f in fl:
            faces.append(tuple(0 if i == 0 else base + i - 1 for i in f))
        tones.extend([0.45, 0.45, 0.72, 0.72, 1.0])
    mesh.add(verts, faces, m_grass, tones)


def _add_flower(mesh, rng, rec, m_stem, m_petal):
    """One flower: a bent stem strip and two rings of petal cards sharing
    the stem-top vertex, so the whole flower is one connected part."""
    x, y, g = rec['x'], rec['y'], rec['g']
    zr = g - rec['sink']
    sh = rng.uniform(0.12, 0.20)
    la = rng.uniform(0.0, 2.0 * math.pi)
    lm = rng.uniform(0.0, 0.045)
    lx, ly = lm * math.cos(la), lm * math.sin(la)
    px, py = -math.sin(la), math.cos(la)
    # stem: two base vertices, two mid, two top, one centre on top
    S0a = (x - px * 0.007, y - py * 0.007, zr)
    S0b = (x + px * 0.007, y + py * 0.007, zr)
    Ma = (x + lx * 0.5 - px * 0.0055, y + ly * 0.5 - py * 0.0055,
          zr + 0.55 * sh)
    Mb = (x + lx * 0.5 + px * 0.0055, y + ly * 0.5 + py * 0.0055,
          zr + 0.55 * sh)
    C = (x + lx, y + ly, zr + sh)
    Ta = (C[0] - px * 0.004, C[1] - py * 0.004, C[2] - 0.006)
    Tb = (C[0] + px * 0.004, C[1] + py * 0.004, C[2] - 0.006)
    stem_v = [S0a, S0b, Ma, Mb, Ta, Tb, C]
    stem_f = [(0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 6)]
    stem_f = _sheet_orient(stem_v, stem_f, (py, -px, 0.0))
    ptone = rng.uniform(0.70, 1.0)
    pverts = []
    pfaces = []
    pr = rng.uniform(0.060, 0.090)
    a0 = rng.uniform(0.0, 2.0 * math.pi)
    for (nr, rr, lift, off) in ((6, pr, 1.0, a0),
                                (5, pr * 0.55, 0.7, a0 + math.pi / 5.0)):
        for k in range(nr):
            th = off + 2.0 * math.pi * k / nr
            th2 = th + 2.0 * math.pi / nr * 0.5
            pa = (C[0] + math.cos(th) * rr * 0.9,
                  C[1] + math.sin(th) * rr * 0.9,
                  C[2] + rng.uniform(0.004, 0.014) * lift)
            pb = (C[0] + math.cos(th2) * rr,
                  C[1] + math.sin(th2) * rr,
                  C[2] + rng.uniform(0.008, 0.020) * lift)
            base = len(pverts)
            pverts.extend([pa, pb])
            pfaces.append((6, 7 + base, 7 + base + 1))  # 6: stem top C
    vlist = stem_v + pverts
    tones = [0.25] * len(stem_v) + [ptone] * len(pverts)
    mesh.add_joint(vlist, [(stem_f, m_stem), (pfaces, m_petal)], tones)


# ------------------------------------------------------------- finalizing
def _signed_volume(verts, faces):
    vol = 0.0
    for f in faces:
        p0 = verts[f[0]]
        for k in range(1, len(f) - 1):
            p1 = verts[f[k]]
            p2 = verts[f[k + 1]]
            vol += (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                    - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
                    + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])) / 6.0
    return vol


def _finalize(name, buf, mats):
    """Weld doubled vertices, drop degenerate and doubled faces, flip every
    closed part so its normals point outward, create the object with its
    materials and the ``nd_tone`` attribute, and unwrap it."""
    key_of = {}
    remap = []
    out_v = []
    out_t = []
    for v, t in zip(buf.verts, buf.vtone):
        k = (_f32(v[0]), _f32(v[1]), _f32(v[2]))
        i = key_of.get(k)
        if i is None:
            i = len(out_v)
            key_of[k] = i
            out_v.append(v)
            out_t.append(t)
        remap.append(i)
    clean = []
    seen = set()
    for f, mi in zip(buf.faces, buf.fmat):
        idx = []
        for vi in f:
            r = remap[vi]
            if not idx or idx[-1] != r:
                idx.append(r)
        if len(idx) > 1 and idx[0] == idx[-1]:
            idx.pop()
        if len(idx) < 3:
            continue
        k = tuple(sorted(idx))
        if k in seen:
            continue
        seen.add(k)
        clean.append((idx, mi))
    faces = [c[0] for c in clean]
    idx_of = {id(m): i for i, m in enumerate(mats)}
    fmat = [idx_of[id(m)] for m in
            (mm for (_f, mm) in clean)]
    # flip every closed component so its signed volume is positive; open
    # sheets (cards, blades, petals) keep the winding they were built with
    parent = list(range(len(faces)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    vface = {}
    for fi, f in enumerate(faces):
        for v in f:
            if v in vface:
                ra, rb = find(vface[v]), find(fi)
                if ra != rb:
                    parent[ra] = rb
            else:
                vface[v] = fi
    comps = {}
    for fi in range(len(faces)):
        comps.setdefault(find(fi), []).append(fi)
    for fl in comps.values():
        edges = set()
        for fi in fl:
            f = faces[fi]
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                key = (a, b) if a < b else (b, a)
                if key in edges:
                    edges.discard(key)
                else:
                    edges.add(key)
        if edges:
            continue                # an open sheet: not a closed volume
        if _signed_volume(out_v, [faces[fi] for fi in fl]) < 0.0:
            for fi in fl:
                faces[fi] = tuple(reversed(faces[fi]))
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(out_v, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for m in mats:
        mesh.materials.append(m)
    for p, mi in zip(mesh.polygons, fmat):
        p.material_index = mi
    a = mesh.attributes.new(_TONE, 'FLOAT', 'POINT')
    for i in range(len(out_v)):
        a.data[i].value = out_t[i]
    unwrap(obj)
    return obj


# -------------------------------------------------------------------- API
def build_plants(island, seed=0):
    """Build the trees and plants of one island; see the module docstring."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    from . import nature_mats
    site = _Site(island)
    rng = random.Random(seed * 6151 + 3)
    plan = _plan_all(site, rng)
    colors = plan['colors']
    m_bark = nature_mats.make('bark', seed=seed)
    m_leaf = nature_mats.make('leaves', seed=seed)
    m_grass = nature_mats.make('grass', seed=seed)
    m_flower = {}
    for f in plan['flowers']:
        if f['ci'] not in m_flower:
            m_flower[f['ci']] = nature_mats.make('flower', seed=seed,
                                                 color=colors[f['ci']])
    mesh_t = _MeshBuf()
    mesh_p = _MeshBuf()
    created = []
    try:
        for rec in plan['trees']:
            if rec['species'] == 'broad':
                _add_broad_tree(mesh_t, rng, site, rec, m_bark, m_leaf)
            else:
                _add_conifer(mesh_t, rng, site, rec, m_bark, m_leaf)
        for rec in plan['bushes']:
            _add_bush(mesh_p, rng, rec, m_leaf)
        for rec in plan['tufts']:
            _add_tuft(mesh_p, rng, rec, m_grass)
        for rec in plan['flowers']:
            _add_flower(mesh_p, rng, rec, m_grass, m_flower[rec['ci']])
        trees = _finalize("Plants_Trees", mesh_t, [m_bark, m_leaf])
        created.append(trees)
        slots = [m_leaf, m_grass]
        for ci in sorted(m_flower):
            slots.append(m_flower[ci])
        plants = _finalize("Plants_Ground", mesh_p, slots)
        created.append(plants)
    except Exception:
        for ob in created:
            m = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if m.users == 0:
                bpy.data.meshes.remove(m)
        raise
    tree_spots = [(rec['x'], rec['y'], rec['Rf']) for rec in plan['trees']]
    return {'trees': trees, 'plants': plants, 'tree_spots': tree_spots}