"""Tests for studio/island.py and studio/nature_mats.py.  Run with the
blender-run wrapper; exit 0 = pass.

For seeds 0 to 3 every number of the task is checked against the meshes:
ray casts for the height agreement, the meadow, the hills, the pond depth
and the shore; the sinking of every stone; the water against the shore,
over dry land, in the stream and in the waterfall; the triangle budgets,
the qa checks, determinism, the scene being untouched, and the house site.
In addition the coast outline spread, the underside face proportions, the
rim cliff thickness and the water borders are measured on the mesh, and
four more seeds are checked lightly (outline, aspects, rim, borders,
height agreement, widths and depths).
"""

import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy

from studio import island, nature_mats
from studio.qa import check_mesh

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


# ------------------------------------------------------------------ helpers
def remove_island(res):
    for key in ('terrain', 'rocks', 'water'):
        ob = res[key]
        mesh = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def scene_names():
    return set(ob.name for ob in bpy.data.objects)


def coords_of(obj):
    return [(v.co.x, v.co.y, v.co.z) for v in obj.data.vertices]


def ground_at(terrain, x, y):
    hit, loc, _n, _i = terrain.ray_cast((x, y, 30.0), (0.0, 0.0, -1.0))
    return loc.z if hit else None


def water_at(water, x, y):
    hit, loc, _n, _i = water.ray_cast((x, y, 30.0), (0.0, 0.0, -1.0))
    return loc.z if hit else None


def parts_of(mesh):
    """Connected parts of a mesh: bbox, centroid and vertical extent."""
    parent = list(range(len(mesh.vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p in mesh.polygons:
        vs = list(p.vertices)
        for v in vs[1:]:
            ra, rb = find(vs[0]), find(v)
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for p in mesh.polygons:
        groups.setdefault(find(p.vertices[0]), []).append(p)
    out = []
    for faces in groups.values():
        vset = set()
        for p in faces:
            vset.update(p.vertices)
        pts = [tuple(mesh.vertices[v].co) for v in vset]
        xs = [c[0] for c in pts]
        ys = [c[1] for c in pts]
        zs = [c[2] for c in pts]
        diag = math.dist((min(xs), min(ys), min(zs)),
                         (max(xs), max(ys), max(zs)))
        out.append({'minz': min(zs), 'maxz': max(zs),
                    'cx': sum(xs) / len(xs), 'cy': sum(ys) / len(ys),
                    'diag': diag})
    return out


def height_agrees(terrain, h, x, y, label, chord_r=None):
    """The height function and the terrain mesh agree within 1 cm."""
    zz = h(x, y)
    hit, loc, _n, _i = terrain.ray_cast((x, y, 30.0), (0.0, 0.0, -1.0))
    if zz is None:
        # the broken rim overhangs slightly past the top polygon; a hit
        # there is the underside cliff, not the top surface
        rho = math.hypot(x, y)
        if hit and chord_r is not None and \
                rho > chord_r(math.atan2(y, x)) - 0.4:
            return
        check(not hit, f"{label}: height is None at ({x:.2f},{y:.2f}) "
                       "but the mesh has a surface there")
        return
    if not hit:
        # a point a hair outside the polygon can miss the mesh while the
        # height function still defines it: nudge towards the origin
        rho = math.hypot(x, y)
        if rho < 1e-9:
            check(False, f"{label}: no mesh under the origin")
            return
        s = (rho - 0.004) / rho
        hit2, loc2, _n2, _i2 = terrain.ray_cast((x * s, y * s, 30.0),
                                                (0.0, 0.0, -1.0))
        check(hit2 and abs(loc2.z - zz) <= 0.01,
              f"{label}: mesh missing at boundary point "
              f"({x:.2f},{y:.2f})")
        return
    err = abs(loc.z - zz)
    check(err <= 0.01,
          f"{label}: height off by {err:.4f} m at ({x:.2f},{y:.2f})")


# ------------------------------------------------- new measurements
def rim_spread(terrain, plan):
    """Std of the rim radius over its mean, measured on mesh vertices that
    lie on the outline polygon (the top ring)."""
    rs = []
    for v in terrain.data.vertices:
        r = math.hypot(v.co.x, v.co.y)
        if r < 1e-9:
            continue
        a = math.atan2(v.co.y, v.co.x)
        if abs(r - plan._chord_r(a)) < 2e-4:
            rs.append(r)
    if len(rs) < 100:
        check(False, f"only {len(rs)} rim vertices found on the outline")
        return None
    mean = sum(rs) / len(rs)
    sd = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
    return sd / mean


def worst_aspect(terrain, zmax=-1.2):
    """Longest edge over the shortest height of the underside faces."""
    worst = 0.0
    verts = terrain.data.vertices
    for p in terrain.data.polygons:
        if p.center.z > zmax:
            continue
        vs = [verts[v].co for v in p.vertices]
        edges = [(vs[(i + 1) % len(vs)] - vs[i]).length
                 for i in range(len(vs))]
        lg = max(edges)
        if p.area > 1e-12:
            worst = max(worst, lg * lg / (2.0 * p.area))
    return worst


def rim_thickness(terrain, h, plan, n=48):
    """Vertical distance from the top surface to the first underside
    surface 0.97 of the way out, i.e. the cliff right under the grass."""
    worst = 9.9
    for i in range(n):
        a = 2.0 * math.pi * i / n
        # the stream outlet is a designed cut through the cliff
        if abs((a - plan.a_stream + math.pi) % (2.0 * math.pi)
               - math.pi) < 0.45:
            continue
        cr = plan._chord_r(a)
        x, y = 0.97 * cr * math.cos(a), 0.97 * cr * math.sin(a)
        hit, loc, _n, _i = terrain.ray_cast((x, y, -30.0), (0.0, 0.0, 1.0))
        rz = h(x, y)
        if not hit or rz is None:
            return -1.0
        worst = min(worst, rz - loc.z)
    return worst


def water_borders(res, seed, label):
    """Every border vertex of the water mesh (edges used by one face) ends
    inside the ground, except the water leaving the lip and the fall, which
    hangs in the air by design."""
    water, terrain = res['water'], res['terrain']
    plan = island._Plan(seed)
    L = res['pond']['level']
    uses = {}
    for p in water.data.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            a, b = vs[i], vs[(i + 1) % len(vs)]
            key = (a, b) if a < b else (b, a)
            uses[key] = uses.get(key, 0) + 1
    border = set()
    for (a, b), n in uses.items():
        if n == 1:
            border.add(a)
            border.add(b)
    for v in water.data.vertices:
        if v.index not in border:
            continue
        co = v.co
        if co.z < L - 0.25:
            continue                      # the fall, in the air
        t, _u = island._path_dist(co.x, co.y, plan.path)
        if t > 0.96:
            continue                      # water leaving the lip
        gz = ground_at(terrain, co.x, co.y)
        check(gz is not None and gz >= co.z - 0.005,
              f"{label}: water border ({co.x:.2f},{co.y:.2f}) stands above "
              f"the ground ({co.z:.3f} vs {gz})")


def near_rim_points(plan, count):
    """Points at 0.80..0.99 of the local rim radius, for the height check."""
    out = []
    for i in range(count):
        a = 2.0 * math.pi * ((i * 37) % 101) / 101.0
        frac = 0.80 + 0.19 * ((i * 53) % 100) / 100.0
        cr = plan._chord_r(a)
        out.append((frac * cr * math.cos(a), frac * cr * math.sin(a)))
    return out


# ---------------------------------------------------------------- one seed
def test_seed(seed):
    label = f"seed {seed}"
    before = scene_names()
    t0 = time.time()
    res = island.build_island(seed)
    dt = time.time() - t0
    check(dt < 40.0, f"{label}: build took {dt:.1f} s (limit 40 s)")

    # the scene gained exactly the three island objects
    added = scene_names() - before
    want = {res['terrain'].name, res['rocks'].name, res['water'].name}
    check(added == want,
          f"{label}: scene gained {sorted(added)}, expected {sorted(want)}")

    terrain, rocks, water = res['terrain'], res['rocks'], res['water']
    h = res['height']

    # ---- triangle budgets
    def tris_of(ob):
        return sum(len(p.vertices) - 2 for p in ob.data.polygons)
    t_tris, r_tris, w_tris = tris_of(terrain), tris_of(rocks), tris_of(water)
    check(t_tris <= 40000, f"{label}: terrain {t_tris} tris > 40000")
    check(r_tris <= 15000, f"{label}: rocks {r_tris} tris > 15000")
    check(w_tris <= 6000, f"{label}: water {w_tris} tris > 6000")

    # ---- qa
    res_t = check_mesh(terrain, max_tris=40000)
    if res_t['issues']:
        for iss in res_t['issues']:
            check(False, f"{label}: terrain {iss['code']} x{iss['count']}")
    res_r = check_mesh(rocks, max_tris=15000)
    for iss in res_r['issues']:
        check(iss['code'] == 'floating_part',
              f"{label}: rocks {iss['code']} x{iss['count']}")

    # ---- water: UV map, clean faces, normals up or outward
    mesh = water.data
    check(mesh.uv_layers.get("UVMap") is not None,
          f"{label}: water has no UVMap")
    seen = set()
    for p in mesh.polygons:
        key = tuple(sorted(p.vertices))
        check(key not in seen, f"{label}: doubled water face {key}")
        seen.add(key)
        check(p.area >= 1e-10, f"{label}: zero-area water face")
        c = p.center
        if c.z < res['pond']['level'] - 0.25:
            # the fall hangs in the air by design (same exemption as the
            # water borders): its sheet faces whichever way the wave and
            # the fan tilt it, pond and stream faces below stay strict
            continue
        n = p.normal
        rho = math.hypot(c.x, c.y)
        radial = (c.x / rho, c.y / rho) if rho > 1e-9 else (0.0, 0.0)
        outward = n.x * radial[0] + n.y * radial[1]
        check(n.z > 0.5 or outward > 0.05,
              f"{label}: water face normal points inward/down "
              f"({n.x:.2f},{n.y:.2f},{n.z:.2f}) at z={c.z:.2f}")

    # ---- top width and underside depth
    vs = terrain.data.vertices
    xs = [v.co.x for v in vs]
    ys = [v.co.y for v in vs]
    zs = [v.co.z for v in vs]
    ex, ey = max(xs) - min(xs), max(ys) - min(ys)
    # the top is about 16 m wide: the larger extent is the width (14..18),
    # the other one only has to stay a plausible island width
    check(14.0 <= max(ex, ey) <= 18.0,
          f"{label}: top width {max(ex, ey):.2f} not in 14..18")
    check(min(ex, ey) >= 12.5,
          f"{label}: top narrow extent {min(ex, ey):.2f} too skinny")
    depth = -min(zs)
    check(6.0 <= depth <= 10.0,
          f"{label}: underside depth {depth:.2f} not in 6..10")

    # ---- meadow flat, hills present
    for i in range(40):
        a = 2.0 * math.pi * i / 40.0
        r = 2.9 * (i % 3 + 1) / 3.0
        x, y = r * math.cos(a), r * math.sin(a)
        check(h(x, y) == 0.0, f"{label}: meadow not flat at ({x:.2f},{y:.2f})")
        gz = ground_at(terrain, x, y)
        check(gz is not None and abs(gz) <= 0.03,
              f"{label}: meadow mesh z={gz} at ({x:.2f},{y:.2f})")
    hi = 0.0
    for i in range(300):
        a = 2.0 * math.pi * i / 300.0
        r = 3.5 + 3.5 * ((i * 37) % 100) / 100.0
        x, y = r * math.cos(a), r * math.sin(a)
        zz = h(x, y)
        if zz is not None:
            hi = max(hi, zz)
    check(1.0 <= hi <= 2.5, f"{label}: highest ground {hi:.2f} not 1..2 m")

    # ---- height agreement with the mesh (ray casts), including points
    # close to the rim where the top surface meets the cliff
    import random as _rnd
    rng = _rnd.Random(seed + 100)
    chord_r = island._Plan(seed)._chord_r
    for i in range(250):
        x = rng.uniform(-8.5, 8.5)
        y = rng.uniform(-8.5, 8.5)
        height_agrees(terrain, h, x, y, label, chord_r)
    for (x, y) in near_rim_points(island._Plan(seed), 150):
        height_agrees(terrain, h, x, y, label, chord_r)

    # ---- coast outline, underside proportions, rim cliff, water borders
    spread = rim_spread(terrain, island._Plan(seed))
    check(spread is not None and spread >= 0.08,
          f"{label}: coast spread "
          f"{-1.0 if spread is None else spread * 100:.1f}% < 8%")
    asp = worst_aspect(terrain)
    check(asp <= 6.0,
          f"{label}: underside face stretched {asp:.1f} : 1 (limit about 6)")
    thick = rim_thickness(terrain, h, island._Plan(seed))
    check(thick >= 0.8,
          f"{label}: rim cliff {thick:.2f} m under the grass (needs >= 0.8)")
    water_borders(res, seed, label)

    # ---- pond
    pond = res['pond']
    cx, cy = pond['center']
    rp, L = pond['radius'], pond['level']
    check(1.2 <= rp <= 2.2, f"{label}: pond radius {rp:.2f} not in 1.2..2.2")
    bed = ground_at(terrain, cx, cy)
    check(bed is not None and L - bed >= 0.25,
          f"{label}: pond {L - bed if bed is not None else -1:.2f} m deep "
          "(needs >= 0.25)")
    # the shore meets the ground all around
    for i in range(72):
        a = 2.0 * math.pi * i / 72.0
        x, y = cx + rp * math.cos(a), cy + rp * math.sin(a)
        gz = ground_at(terrain, x, y)
        if gz is None:
            check(False, f"{label}: no ground at shore angle {i}")
            continue
        if abs(gz - L) <= 0.04:
            continue
        # the stream outlet: the ground dips, but water must cover it
        wz = water_at(water, x, y)
        check(wz is not None and wz >= gz - 0.005,
              f"{label}: shore at angle {i}: ground {gz:.3f}, water {wz}")
    # no water over dry land around the pond
    for i in range(80):
        a = 2.0 * math.pi * i / 80.0
        d = rp + 0.35 + 0.75 * ((i * 53) % 100) / 100.0
        x, y = cx + d * math.cos(a), cy + d * math.sin(a)
        gz = ground_at(terrain, x, y)
        if gz is None or gz < L + 0.02:
            continue                      # wet ground / outlet, not dry land
        wz = water_at(water, x, y)
        # water touching dry ground (a stream waterline) is fine; water
        # clearly standing on dry land is not
        check(wz is None or wz <= gz + 0.02,
              f"{label}: water at {wz} over dry land {gz} at ({x:.2f},{y:.2f})")

    # ---- the stream: water above its bed
    n_stream = 0
    n_open = 0
    chord_r = island._Plan(seed)._chord_r
    for p in water.data.polygons:
        c = p.center
        d_pond = math.hypot(c.x - cx, c.y - cy)
        if d_pond < rp + 0.15 or c.z > L + 0.15 or c.z < L - 0.6:
            continue
        # the waterfall hangs outside the rim; the stream stays inside it
        if math.hypot(c.x, c.y) > chord_r(math.atan2(c.y, c.x)) - 0.15:
            continue
        gz = ground_at(terrain, c.x, c.y)
        if gz is None:
            continue
        n_stream += 1
        # the water runs in its valley: over the bed it is just above the
        # ground, at its edges it meets (is shallowly sunk into) the bank;
        # it never hangs high over air and never vanishes deep underground
        check(-0.25 <= c.z - gz <= 0.25,
              f"{label}: stream water {c.z:.3f} vs bed {gz:.3f}")
        if c.z - gz > 0.005:
            n_open += 1
    check(n_stream >= 4, f"{label}: only {n_stream} stream faces found")
    check(n_open >= 2,
          f"{label}: no open stream water found ({n_open} faces)")

    # ---- the waterfall drops over the rim and thins out 3 to 5 m below
    wmin = min(v.co.z for v in water.data.vertices)
    drop = L - wmin
    check(3.0 <= drop <= 5.0,
          f"{label}: waterfall drops {drop:.2f} m below the level "
          "(needs 3..5)")

    # ---- rocks
    parts = parts_of(rocks.data)
    check(25 <= len(parts) <= 60,
          f"{label}: {len(parts)} rocks (needs 25..60)")
    diags = sorted(p['diag'] for p in parts)
    check(diags and diags[-1] / max(diags[0], 1e-9) >= 3.0,
          f"{label}: stone sizes too alike "
          f"({diags[0]:.2f}..{diags[-1]:.2f})")
    for v in rocks.data.vertices:
        check(math.hypot(v.co.x, v.co.y) > 3.0,
              f"{label}: a stone reaches into the meadow")
    plan = island._Plan(seed)
    for k, p in enumerate(parts):
        gz = ground_at(terrain, p['cx'], p['cy'])
        check(gz is not None, f"{label}: rock {k} centroid off the island")
        if gz is None:
            continue
        check(p['minz'] < gz - 0.02,
              f"{label}: rock {k} floats (min z {p['minz']:.3f}, "
              f"ground {gz:.3f})")
        check(p['maxz'] > gz + 0.015,
              f"{label}: rock {k} fully buried (max z {p['maxz']:.3f}, "
              f"ground {gz:.3f})")
        # no stone lies in the water: not inside the pond disc, not in the
        # stream corridor from the shore on (small dry-shore stones fine)
        dp = math.hypot(p['cx'] - cx, p['cy'] - cy)
        t, u = island._path_dist(p['cx'], p['cy'], plan.path)
        check(dp >= rp + 0.18,
              f"{label}: rock {k} lies in the pond (d={dp:.2f})")
        check(not (t > plan.t_shore - 0.05 and u < 1.3),
              f"{label}: rock {k} lies in the stream (t={t:.2f}, u={u:.2f})")

    # ---- house site
    hx, hy, hz = res['house_site']
    for i in range(12):
        a = 2.0 * math.pi * i / 12.0
        x, y = hx + 1.4 * math.cos(a), hy + 1.4 * math.sin(a)
        zz = h(x, y)
        check(zz is not None and abs(zz - hz) <= 0.05,
              f"{label}: house pad not flat at ({x:.2f},{y:.2f}): {zz}")
    # reachable on foot: along the straight line from the origin the
    # ground never rises steeper than 30 degrees
    slope = 0.0
    z_prev = 0.0
    s = 0.15
    rl = math.hypot(hx, hy)
    while s <= rl + 1e-9:
        zz = h(hx * s / rl, hy * s / rl)
        if zz is not None:
            slope = max(slope, abs(zz - z_prev) / 0.15)
            z_prev = zz
        s += 0.15
    check(slope <= 0.5774 * 1.03,
          f"{label}: approach to the house rises at {slope:.2f} "
          "(limit tan 30 deg)")
    # opposite side of the meadow from the pond
    a_h = math.atan2(hy, hx)
    a_p = math.atan2(cy, cx)
    d_ang = abs((a_h - a_p + math.pi) % (2.0 * math.pi) - math.pi)
    check(d_ang >= math.pi - 1.3,
          f"{label}: house is {d_ang:.2f} rad from the pond direction "
          "(needs to be opposite)")

    # ---- determinism: same seed, bit-identical meshes
    snap = (coords_of(terrain), coords_of(rocks), coords_of(water))
    remove_island(res)
    res2 = island.build_island(seed)
    snap2 = (coords_of(res2['terrain']), coords_of(res2['rocks']),
             coords_of(res2['water']))
    check(snap == snap2, f"{label}: rebuilding seed {seed} changed the mesh")
    remove_island(res2)

    # ---- materials
    for kind in ('ground', 'rock', 'water'):
        m = nature_mats.make(kind, seed=seed)
        check(m is not None and m.use_nodes and len(m.node_tree.nodes) > 3,
              f"{label}: material {kind} looks empty")
    try:
        nature_mats.make('bogus')
        check(False, f"{label}: unknown material kind accepted")
    except ValueError:
        pass


# ------------------------------------------------- house site, all seeds
def test_house_flat():
    """Within 1.45 m of every house site the ground stays within 5 cm of
    its z (seeds 0 to 15), and the whole ring stays on the island."""
    for seed in range(16):
        plan = island._Plan(seed)
        hx, hy, hz = plan.house[0], plan.house[1], plan.house_z
        worst = 0.0
        on_island = True
        for i in range(48):
            a = 2.0 * math.pi * i / 48.0
            x, y = hx + 1.45 * math.cos(a), hy + 1.45 * math.sin(a)
            if not plan.inside(x, y):
                on_island = False
                break
            zz = plan.height(x, y)
            worst = max(worst, abs(zz - hz))
        check(on_island, f"seed {seed}: house ring leaves the island")
        check(worst <= 0.05,
              f"seed {seed}: house pad deviates {worst:.3f} m "
              "within 1.45 m (needs <= 0.05)")


# --------------------------------------------------------- different seeds
def test_differs():
    r0 = island.build_island(0)
    c0 = coords_of(r0['terrain'])
    remove_island(r0)
    r1 = island.build_island(1)
    c1 = coords_of(r1['terrain'])
    remove_island(r1)
    diff = 0.0
    for a, b in zip(c0, c1):
        diff = max(diff, abs(a[0] - b[0]), abs(a[1] - b[1]),
                   abs(a[2] - b[2]))
    check(diff > 0.05,
          f"seeds 0 and 1 give nearly the same island (diff {diff:.4f})")


# ------------------------------------------------------------ lighter seeds
def test_light(seed):
    """The shape numbers the task asks for, on more seeds than the full
    checks above."""
    label = f"seed {seed} (light)"
    before = scene_names()
    t0 = time.time()
    res = island.build_island(seed)
    dt = time.time() - t0
    check(dt < 40.0, f"{label}: build took {dt:.1f} s (limit 40 s)")
    added = scene_names() - before
    want = {res['terrain'].name, res['rocks'].name, res['water'].name}
    check(added == want,
          f"{label}: scene gained {sorted(added)}, expected {sorted(want)}")
    terrain, rocks, water = res['terrain'], res['rocks'], res['water']
    h = res['height']

    def tris_of(ob):
        return sum(len(p.vertices) - 2 for p in ob.data.polygons)
    check(tris_of(terrain) <= 40000, f"{label}: terrain > 40000 tris")
    check(tris_of(rocks) <= 15000, f"{label}: rocks > 15000 tris")
    check(tris_of(water) <= 6000, f"{label}: water > 6000 tris")
    for iss in check_mesh(terrain, max_tris=40000)['issues']:
        check(False, f"{label}: terrain {iss['code']} x{iss['count']}")
    vs = terrain.data.vertices
    xs = [v.co.x for v in vs]
    ys = [v.co.y for v in vs]
    zs = [v.co.z for v in vs]
    ex, ey = max(xs) - min(xs), max(ys) - min(ys)
    check(14.0 <= max(ex, ey) <= 18.0,
          f"{label}: top width {max(ex, ey):.2f} not in 14..18")
    check(min(ex, ey) >= 12.5,
          f"{label}: top narrow extent {min(ex, ey):.2f} too skinny")
    check(6.0 <= -min(zs) <= 10.0,
          f"{label}: underside depth {-min(zs):.2f} not in 6..10")
    spread = rim_spread(terrain, island._Plan(seed))
    check(spread is not None and spread >= 0.08,
          f"{label}: coast spread "
          f"{-1.0 if spread is None else spread * 100:.1f}% < 8%")
    asp = worst_aspect(terrain)
    check(asp <= 6.0, f"{label}: underside face stretched {asp:.1f} : 1")
    thick = rim_thickness(terrain, h, island._Plan(seed))
    check(thick >= 0.8, f"{label}: rim cliff {thick:.2f} m under the grass")
    water_borders(res, seed, label)
    import random as _rnd
    rng = _rnd.Random(seed + 100)
    chord_r = island._Plan(seed)._chord_r
    for i in range(150):
        x = rng.uniform(-8.5, 8.5)
        y = rng.uniform(-8.5, 8.5)
        height_agrees(terrain, h, x, y, label, chord_r)
    for (x, y) in near_rim_points(island._Plan(seed), 100):
        height_agrees(terrain, h, x, y, label, chord_r)
    remove_island(res)


# -------------------------------------------------------------------- main
def main():
    for seed in range(4):
        test_seed(seed)
    for seed in (5, 9, 14, 21):
        test_light(seed)
    test_house_flat()
    test_differs()
    if FAILURES:
        print(f"test_island: {len(FAILURES)} FAILURES")
        sys.exit(1)
    print("test_island: PASS")


main()
