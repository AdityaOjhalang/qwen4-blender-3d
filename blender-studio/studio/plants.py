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
6 branches and a full crown whose surface is hundreds of small pointed-oval
leaf faces in layers around a dark inner core, pointing outward and a little
down, with a leafy irregular outline (2.5 to 4.5 m high), and a narrow
conifer cone of 7 to 12 tiers of drooping branches, each tier a ragged skirt
of pointed needle fans overlapping the tier below, the trunk showing only at
the bottom (2 to 4 m high).  ``Plants`` holds 5 to 10 low wide leaf crowns
as bushes, at least 150 grass tufts in 4 tuft types of different height and
density, in thick groups with open areas between, blades tapering to a point
with lighter tips, and at least 30 flowers in 2 or 3 colours that grow in
groups, denser at the foot of trees, at stones and around the pond.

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

# leaf palettes per plant kind: (dark, mid, bright) RGB triples passed to
# the ``leaves`` nature material -- broad-leaved fresh yellow-green with
# lighter tips (one tree may turn golden), conifers darker blue-green,
# bushes in between
_LEAF_PAL = {
    'broad': ((0.055, 0.150, 0.030), (0.170, 0.370, 0.075),
              (0.430, 0.610, 0.140)),
    'gold':  ((0.160, 0.120, 0.020), (0.430, 0.330, 0.065),
              (0.730, 0.610, 0.150)),
    'con':   ((0.020, 0.070, 0.055), (0.045, 0.160, 0.115),
              (0.100, 0.280, 0.200)),
    'bush':  ((0.040, 0.125, 0.035), (0.115, 0.295, 0.065),
              (0.340, 0.520, 0.115)),
}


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
        n_br = rng.randint(7, 12)          # tiers of drooping branches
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
    # rings of probe points at several radii: no trunk may touch any stone,
    # even a thin one whose surface slips between single rings
    if site.boulder(x, y):
        return False
    for (r, n) in ((0.25, 6), (0.40, 6), (0.62, 8)):
        if site.boulder_ring(x, y, r, n):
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
    # ---- scatter: fill up the tuft count, on and off the meadow.  Most
    # seeds start a thick group of companions close by, so the grass reads
    # in dense clumps with open areas between them
    target = rng.randint(300, 360)
    tries = 0
    while len(tufts) < target and tries < 8000:
        tries += 1
        a = rng.uniform(0.0, 2.0 * math.pi)
        rho = 0.55 + rng.random() * 6.3
        x, y = rho * math.cos(a), rho * math.sin(a)
        if not ok_site(x, y, 0.30):
            continue
        add_tuft(x, y)
        if rng.random() < 0.85:
            for _ in range(rng.randint(4, 7)):
                aa = rng.uniform(0.0, 2.0 * math.pi)
                rr = rng.uniform(0.10, 0.22)
                x2, y2 = x + rr * math.cos(aa), y + rr * math.sin(aa)
                if ok_site(x2, y2, 0.15):
                    add_tuft(x2, y2)
                if len(tufts) >= target:
                    break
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


def _unit(v):
    nl = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if nl < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / nl, v[1] / nl, v[2] / nl)


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _leaf_geom(base, axis, size, wfac):
    """One leaf: a pointed-oval kite of two triangles, root at ``base``,
    tip along ``axis``, widest at 45 percent of the length and folded
    slightly along its length so it is not a flat card.  Returns the four
    vertices and the one quad face."""
    ax = _unit(axis)
    ref = (0.0, 0.0, 1.0) if abs(ax[2]) < 0.92 else (1.0, 0.0, 0.0)
    w = _unit(_cross3(ref, ax))
    nrm = _cross3(ax, w)
    half = size * wfac
    fold = size * 0.12
    mx = base[0] + ax[0] * 0.45 * size
    my = base[1] + ax[1] * 0.45 * size
    mz = base[2] + ax[2] * 0.45 * size
    pts = [base,
           (mx - w[0] * half + nrm[0] * fold,
            my - w[1] * half + nrm[1] * fold,
            mz - w[2] * half + nrm[2] * fold),
           (mx + w[0] * half + nrm[0] * fold,
            my + w[1] * half + nrm[1] * fold,
            mz + w[2] * half + nrm[2] * fold),
           (base[0] + ax[0] * size,
            base[1] + ax[1] * size,
            base[2] + ax[2] * size)]
    flist = _sheet_orient(pts, [(0, 1, 3, 2)], nrm)
    return pts, flist


def _add_leaf(mesh, base, axis, size, wfac, tone0, tone1, mat):
    """One leaf face with its own two tones (root darker, tip lighter)."""
    pts, flist = _leaf_geom(base, axis, size, wfac)
    tm = tone0 + 0.35 * (tone1 - tone0)
    mesh.add(pts, flist, mat, [tone0, tm, tm, tone1])


def _add_spike(mesh, base, axis, size, halfw, tone0, tone1, mat):
    """One thin needle: a single triangle from the root to a narrow tip,
    so a conifer can carry many of them inside its triangle budget."""
    ax = _unit(axis)
    ref = (0.0, 0.0, 1.0) if abs(ax[2]) < 0.92 else (1.0, 0.0, 0.0)
    w = _unit(_cross3(ref, ax))
    tip = (base[0] + ax[0] * size, base[1] + ax[1] * size,
           base[2] + ax[2] * size)
    mesh.add([(base[0], base[1], base[2]),
              (tip[0] + w[0] * halfw, tip[1] + w[1] * halfw,
               tip[2] + w[2] * halfw),
              (tip[0] - w[0] * halfw, tip[1] - w[1] * halfw,
               tip[2] - w[2] * halfw)],
             [(0, 1, 2)], mat, [tone0, tone1, tone1])


def _add_crown(rng, c, R, zs, axis_xy, n_leaf, size_lo, size_hi, wfac,
              varied=False):
    """Hundreds of leaf faces on a lumpy ellipsoid shell around ``c``, in
    three layers (outer, mid, inner) so no flat face of the inside shows
    from outside.  With ``varied`` the leaves point in mixed directions
    (outward, sideways, up and down) and no sky gaps are cut, which keeps
    a tree crown closed; otherwise every leaf points outward and a little
    down and a few gaps are left where a second noise field peaks.  The
    shell radius is noise-perturbed for a leafy outline.  Returns
    (verts, faces, tones)."""
    verts = []
    faces = []
    tones = []
    lumps = []
    for _ in range(4):
        v = _unit((rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0),
                   rng.gauss(0.0, 1.0)))
        lumps.append((v, rng.uniform(1.6, 3.4), rng.uniform(0.05, 0.09),
                      rng.uniform(0.0, 2.0 * math.pi)))
    gaps = []
    if not varied:
        for _ in range(2):
            gaps.append((_unit((rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0),
                                rng.gauss(0.0, 1.0))),
                         rng.uniform(2.0, 3.0), rng.uniform(0.0, 2.0 * math.pi)))
    n_out = int(n_leaf * 0.55)
    n_mid = int(n_leaf * 0.30)
    shells = ((1.00, n_out, 1.0),
              (0.80, n_mid, 0.78),
              (0.62, n_leaf - n_out - n_mid, 0.60))
    for (sf, cnt, dim) in shells:
        for _ in range(cnt):
            z = rng.uniform(-0.90, 0.88) if varied else \
                rng.uniform(-0.90, 1.0)
            lam = rng.uniform(0.0, 2.0 * math.pi)
            rh = math.sqrt(max(0.0, 1.0 - z * z))
            dx, dy, dz = rh * math.cos(lam), rh * math.sin(lam), z
            lf = 1.0
            for (v, fr, am, ph) in lumps:
                lf += am * math.sin(fr * (dx * v[0] + dy * v[1]
                                          + dz * v[2]) + ph)
            lf = 0.80 if lf < 0.80 else (1.15 if lf > 1.15 else lf)
            gv = 0.0
            for (v, fr, ph) in gaps:
                gv += math.sin(fr * (dx * v[0] + dy * v[1] + dz * v[2])
                               + ph)
            if gv > 1.30 or rng.random() < (0.02 if varied else 0.03):
                continue
            rad = R * lf * sf
            base = (c[0] + dx * rad, c[1] + dy * rad, c[2] + dz * rad * zs)
            if varied:
                tx, ty = -dy, dx
                tq = rng.uniform(-0.75, 0.75)
                axd = _unit((dx + tx * tq + rng.uniform(-0.30, 0.30),
                             dy + ty * tq + rng.uniform(-0.30, 0.30),
                             rng.uniform(-0.70, 0.10)
                             + rng.uniform(-0.15, 0.15)))
            else:
                axd = _unit((dx + rng.uniform(-0.22, 0.22),
                             dy + rng.uniform(-0.22, 0.22),
                             -0.30 + rng.uniform(-0.25, 0.25)))
            size = rng.uniform(size_lo, size_hi)
            t = _tone_around(c, axis_xy, base)
            if sf < 0.9:
                t *= 0.75
            t0 = 0.08 + 0.62 * t
            t1 = min(1.0, t0 + 0.30)
            pts, flist = _leaf_geom(base, axd, size, wfac)
            i0 = len(verts)
            verts.extend(pts)
            for f in flist:
                faces.append(tuple(i0 + i for i in f))
            tm = t0 + 0.35 * (t1 - t0)
            tones.extend([t0 * dim, tm * dim, tm * dim, t1 * dim])
    return verts, faces, tones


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


def _add_trunk(mesh, rng, site, rec, mat, n=7, top_r=0.040):
    """Closed trunk: a bent spine, a root flare that widens at the bottom,
    the bottom ring sunk per-vertex into the ground (no root hangs).  The
    top ring tapers to ``top_r``, so a small top_r ends the trunk in a
    thin point under the cap fan."""
    x, y, g, H = rec['x'], rec['y'], rec['g'], rec['H']
    broad = rec['species'] == 'broad'
    Ht = 0.68 * H if broad else 0.94 * H
    sink = rec['sink']
    tr0, Rf = rec['tr'], rec['Rf']
    spine = _spine_factory(rec, Ht)

    def radius(zr):
        taper = tr0 + (top_r - tr0) * (zr / Ht) ** 1.1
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
    Ht = 0.68 * H
    _add_trunk(mesh, rng, site, rec, m_bark)
    spine = _spine_factory(rec, Ht)
    tr0, Rf = rec['tr'], rec['Rf']

    def radius(zr):
        return (tr0 + (0.040 - tr0) * (zr / Ht) ** 1.1) \
            + (Rf - tr0) * math.exp(-zr / 0.16)

    # crown ellipsoid, sized so the shell top plus the leader leaves reach
    # the planned height H and the shell stays under 4.5 m
    S = min(0.315 * H - 0.13, 0.85)
    R = 0.26 * H
    top = spine(0.97)
    c = (top[0], top[1], g + H - 0.24 - 0.80 * S)
    # branches, spread around the trunk with the golden angle; they start
    # inside the crown band so their tips and leaf clusters stay in leaves
    n_br = rec['n_br']
    tips = []
    for k in range(n_br):
        tb = 0.70 + 0.27 * (k + rng.uniform(0.15, 0.85)) / n_br
        a = (rec['bend_a'] + math.pi * 0.5 + k * 2.399963
             + rng.uniform(-0.45, 0.45))
        dx, dy = math.cos(a), math.sin(a)
        p0 = spine(tb)
        r_at = radius(Ht * tb)
        p0 = (p0[0] - dx * r_at * 0.75, p0[1] - dy * r_at * 0.75, p0[2])
        L = H * rng.uniform(0.15, 0.24)
        lat0 = rec['bend_m'] * tb ** 1.7
        L = min(L, max(0.30, (0.55 * R - lat0) / 0.95))
        L = max(L, 0.30)
        p1 = (p0[0] + dx * 0.55 * L, p0[1] + dy * 0.55 * L,
              p0[2] + 0.30 * L)
        p2 = (p0[0] + dx * 0.95 * L, p0[1] + dy * 0.95 * L,
              p0[2] + 0.52 * L)
        tips.append(p2)
        sc = min(1.2, max(0.7, H / 3.5))
        _add_tube_to(mesh, rng, [p0, p1, p2],
                     [0.050 * sc, 0.030 * sc, 0.013 * sc], 6, m_bark)
    # the crown: a dense shell of leaves in varied directions over a dark
    # inner core, so no pole or lump shows through and the outline stays
    # leafy; a cluster of leaves gathers over every branch tip and leader
    # leaves on the shell top reach the planned height
    n_leaf = int(2600 * R * R)
    bv, bf, bt = _add_crown(rng, c, R, S / R, (x, y), n_leaf,
                            0.15, 0.24, 0.34, varied=True)
    mesh.add(bv, bf, m_leaf, bt)
    cv, cf, ct = _add_blob(rng, c, 0.55 * R, (x, y), nlon=9, nlat=5,
                           noise=0.30)
    mesh.add(cv, cf, m_leaf, [0.05] * len(ct))
    for (tx_, ty_, tz_) in tips:
        for _ in range(50):
            a = rng.uniform(0.0, 2.0 * math.pi)
            rr = 0.11 * math.sqrt(rng.random())
            bx = tx_ + rr * math.cos(a)
            by = ty_ + rr * math.sin(a)
            bz = tz_ + rng.uniform(-0.10, 0.12)
            u = _unit((0.55 * (bx - x) + rng.uniform(-0.8, 0.8),
                       0.55 * (by - y) + rng.uniform(-0.8, 0.8),
                       rng.uniform(-0.7, 0.5)))
            _add_leaf(mesh, (bx, by, bz), u, rng.uniform(0.13, 0.20),
                      0.30, 0.30, 0.85, m_leaf)
    z_top = g + H - 0.24
    for _ in range(10):
        a = rng.uniform(0.0, 2.0 * math.pi)
        dx, dy = math.cos(a), math.sin(a)
        _add_leaf(mesh, (c[0] + dx * 0.35 * R, c[1] + dy * 0.35 * R,
                         z_top),
                  _unit((dx * 0.45, dy * 0.45, 0.89)), 0.26, 0.34,
                  0.55, 1.0, m_leaf)


def _add_conifer(mesh, rng, site, rec, m_bark, m_leaf):
    x, y, g, H = rec['x'], rec['y'], rec['g'], rec['H']
    cr = rec['cr']
    Ht = 0.94 * H      # the trunk ends in a thin point inside the top tuft
    _add_trunk(mesh, rng, site, rec, m_bark, n=6, top_r=0.008)
    spine = _spine_factory(rec, Ht)
    # a narrow cone: 7 to 12 tiers; every tier is a closed drooping
    # whorl band (a revolved ragged skirt) whose top overlaps the tier
    # above and whose rim hangs over the tier below, so the cone reads as
    # one closed mass and the trunk shows only below the lowest tier
    Rmax = 0.85 * cr
    n_t = rec['n_br']
    z0, z1 = 0.36 * H, 0.88 * H
    sc = min(1.2, max(0.7, H / 3.0))
    sides = 13
    for k in range(n_t):
        f = k / max(1, n_t - 1)
        zk = g + z0 + (z1 - z0) * f + rng.uniform(-0.015, 0.015) * H
        taper = (1.0 - f) ** 0.85
        rk = max(0.12, 0.78 * Rmax * taper * rng.uniform(0.85, 1.10))
        c = spine((zk - g) / Ht)
        droop = 0.18 + 0.32 * rk
        # ragged skirt profile in (radius, height) around the tier centre;
        # every side pulls in and out and drops by its own amount so the
        # rim is a ragged leafy edge, not a smooth plate; the top slopes
        # steeply down so no flat shelf catches the light
        jit = [rng.uniform(-0.16, 0.16) for _ in range(sides)]
        djt = [rng.uniform(-0.35, 0.35) for _ in range(sides)]
        prof = ((0.04, 0.12),
                (0.55 * rk, -0.14),
                (rk, -0.55 * droop),
                (rk * 0.78, -0.95 * droop),
                (0.04, -0.60 * droop))
        ptone = (0.14, 0.11, 0.10, 0.05, 0.08)
        verts = []
        faces = []
        tones = []
        a0 = rng.uniform(0.0, 2.0 * math.pi)
        for j in range(sides):
            a = a0 + 2.0 * math.pi * j / sides
            ca, sa = math.cos(a), math.sin(a)
            for pi, (pr, pz) in enumerate(prof):
                if pi == 2:
                    pr = pr * (1.0 + jit[j])
                    pz = pz * (1.0 + djt[j])
                elif pi == 3:
                    pr = pr * (1.0 + jit[j])
                    pz = pz * (1.0 + 0.6 * djt[j])
                else:
                    pr = pr * (1.0 + 0.3 * jit[j])
                verts.append((c[0] + pr * ca, c[1] + pr * sa, zk + pz))
                tones.append(_clamp01(ptone[pi] + 0.18 * f))
        for j in range(sides):
            j2 = (j + 1) % sides
            for pi in range(len(prof)):
                pi2 = (pi + 1) % len(prof)
                faces.append((j * len(prof) + pi, j2 * len(prof) + pi,
                              j2 * len(prof) + pi2, j * len(prof) + pi2))
        mesh.add(verts, faces, m_leaf, tones)
        # branch stubs inside the band and needle spikes on its rim
        a0 = rng.uniform(0.0, 2.0 * math.pi)
        n_s = rng.randint(6, 7)
        for j in range(n_s):
            a = a0 + 2.0 * math.pi * j / n_s + rng.uniform(-0.30, 0.30)
            dx, dy = math.cos(a), math.sin(a)
            p0 = (c[0] - dx * 0.03, c[1] - dy * 0.03, zk)
            p1 = (c[0] + dx * 0.55 * rk, c[1] + dy * 0.55 * rk,
                  zk - 0.50 * droop)
            p2 = (c[0] + dx * rk, c[1] + dy * rk, zk - droop)
            _add_tube_to(mesh, rng, [p0, p1, p2],
                         [0.022 * sc, 0.013 * sc, 0.006 * sc], 4, m_bark)
            n_need = rng.randint(20, 26) + 8
            for q in range(n_need):
                if q < 8:      # ring on the whorl top breaks the flat shelf
                    s = 0.55 + 0.35 * rng.random()
                else:
                    s = 0.70 + 0.35 * (q - 8 + rng.uniform(0.0, 1.0)) \
                        / (n_need - 8)
                bx = p0[0] + (p2[0] - p0[0]) * s + rng.uniform(-0.015, 0.015)
                by = p0[1] + (p2[1] - p0[1]) * s + rng.uniform(-0.015, 0.015)
                bz = p0[2] + (p2[2] - p0[2]) * s + rng.uniform(-0.01, 0.01)
                if q < 8 or bz < g + 0.55:
                    # needles low on the cone point up, so nothing dips
                    # into the 25 cm meadow band around the origin
                    zz = rng.uniform(0.45, 0.90)
                elif rng.random() < 0.30:
                    zz = rng.uniform(0.30, 0.65)
                else:
                    zz = -rng.uniform(0.35, 0.80)
                axd = _unit((dx * 0.85 + rng.uniform(-0.35, 0.35),
                             dy * 0.85 + rng.uniform(-0.35, 0.35),
                             zz + rng.uniform(-0.15, 0.15)))
                size = rng.uniform(0.17, 0.25) * (0.75 + 0.25 * (1.0 - f))
                t = _clamp01(0.20 + 0.45 * (1.0 - f) + 0.25 * s
                             + rng.uniform(-0.06, 0.06))
                _add_spike(mesh, (bx, by, bz), axd, size,
                           rng.uniform(0.024, 0.034),
                           t * 0.75, min(1.0, t + 0.30), m_leaf)
    # the topmost tuft: short needles fanning up and out around the trunk
    # tip, so the thin point ends inside leaves and nothing hangs over it
    # a leader needle straight up from the tuft base lands the mesh
    # height exactly on the planned H, the rest of the tuft around it
    ctop = spine((0.90 * H - g) / Ht)
    _add_leaf(mesh, (ctop[0], ctop[1], g + 0.90 * H), (0.0, 0.0, 1.0),
              0.10 * H + 0.02, 0.14, 0.50, 1.0, m_leaf)
    for _ in range(12):
        a = rng.uniform(0.0, 2.0 * math.pi)
        dx, dy = math.cos(a), math.sin(a)
        zz = g + rng.uniform(0.88, 0.93) * H
        c = spine((zz - g) / Ht)
        r0 = 0.02 + rng.uniform(0.0, 0.03)
        _add_leaf(mesh, (c[0] + dx * r0, c[1] + dy * r0, zz),
                  _unit((dx * 0.55, dy * 0.55, rng.uniform(0.80, 1.0))),
                  rng.uniform(0.14, 0.20), 0.14, 0.45, 0.85, m_leaf)


def _add_bush(mesh, rng, rec, m_leaf):
    x, y, g = rec['x'], rec['y'], rec['g']
    sink = rec['sink']
    # a low wide leaf crown, then sunk until its lowest vertex is 3 to 9
    # cm below the ground (no part of it floats)
    R = 1.35 * rec['r0']
    c = (x, y, g + 0.45 * R + 0.10)
    bv, bf, bt = _add_crown(rng, c, R, 0.70, (x, y),
                            int(1400 * R * R + 200), 0.08, 0.13, 0.34)
    minz = min((v[2] for v in bv), default=g)
    dz = (g - sink) - minz
    mesh.add([(v[0], v[1], v[2] + dz) for v in bv], bf, m_leaf, bt)


def _add_tuft(mesh, rng, rec, m_grass):
    """One grass tuft of 4 to 11 bent blades sharing a single root vertex,
    sunk below the ground.  Four tuft types of different height, blade
    count, width and spread; every blade tapers to a point and bends, and
    its tip carries the lightest tone."""
    x, y, g = rec['x'], rec['y'], rec['g']
    zr = g - rec['sink']
    kind = rng.randint(0, 3)
    if kind == 0:                      # tall and dense
        n_b = rng.randint(9, 11)
        L = rng.uniform(0.20, 0.30)
        w0 = rng.uniform(0.024, 0.032)
        spread = 0.80
    elif kind == 1:                    # medium
        n_b = rng.randint(7, 9)
        L = rng.uniform(0.16, 0.24)
        w0 = rng.uniform(0.022, 0.030)
        spread = 0.95
    elif kind == 2:                    # short and open
        n_b = rng.randint(5, 6)
        L = rng.uniform(0.13, 0.20)
        w0 = rng.uniform(0.020, 0.028)
        spread = 1.15
    else:                              # thin, tall and sparse
        n_b = rng.randint(4, 5)
        L = rng.uniform(0.18, 0.28)
        w0 = rng.uniform(0.015, 0.022)
        spread = 0.70
    verts = [(x, y, zr)]
    faces = []
    tones = [0.05]
    for k in range(n_b):
        phi = 2.0 * math.pi * k / n_b + rng.uniform(-0.5, 0.5)
        dx, dy = math.cos(phi), math.sin(phi)
        px, py = -dy, dx
        Lb = L * rng.uniform(0.80, 1.15)

        def P(s, sgn):
            reach = Lb * spread * (0.70 * s - 0.16 * s * s)
            h = Lb * (1.10 * s - 0.50 * s * s)
            w = w0 * (1.0 - 0.80 * s)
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
    m_leaf = {}
    for key in ('broad', 'gold', 'con', 'bush'):
        m_leaf[key] = nature_mats.make(
            'leaves', seed=seed, name=f"nature_leaves_{key}_{seed}",
            green=_LEAF_PAL[key])
    m_grass = nature_mats.make('grass', seed=seed)
    m_flower = {}
    for f in plan['flowers']:
        if f['ci'] not in m_flower:
            m_flower[f['ci']] = nature_mats.make('flower', seed=seed,
                                                 color=colors[f['ci']])
    # one broad-leaved tree may be turning golden
    broads = [i for i, r in enumerate(plan['trees'])
              if r['species'] == 'broad']
    golden = rng.choice(broads) if (broads and rng.random() < 0.65) else -1
    mesh_t = _MeshBuf()
    mesh_p = _MeshBuf()
    created = []
    try:
        for i, rec in enumerate(plan['trees']):
            if rec['species'] == 'broad':
                _add_broad_tree(mesh_t, rng, site, rec, m_bark,
                                m_leaf['gold' if i == golden else 'broad'])
            else:
                _add_conifer(mesh_t, rng, site, rec, m_bark, m_leaf['con'])
        for rec in plan['bushes']:
            _add_bush(mesh_p, rng, rec, m_leaf['bush'])
        for rec in plan['tufts']:
            _add_tuft(mesh_p, rng, rec, m_grass)
        for rec in plan['flowers']:
            _add_flower(mesh_p, rng, rec, m_grass, m_flower[rec['ci']])
        trees = _finalize("Plants_Trees", mesh_t,
                          [m_bark, m_leaf['broad'], m_leaf['gold'],
                           m_leaf['con']])
        created.append(trees)
        slots = [m_leaf['bush'], m_grass]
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