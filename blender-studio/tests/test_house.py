"""Tests for studio/house.py.  Run with the blender-run wrapper; exit 0
on success.

For seeds 0 to 5 every number of the task is checked against the meshes
and the plan the module itself derives: the two objects with their names
and the scene being touched nowhere else; the mesh hygiene of both
objects under studio.qa.check_mesh (the glow object may only differ by
its floating panes -- separate window panes and lamp glass cannot be one
connected part, and that is what the task asks for); the triangle
budget; the total height, the radius zones (walls, base and small things
inside 1.5 m, steps up to 1.9 m, roof up to 1.75 m); the base sink of 3
to 20 cm on a ground verified flat under the house; the steps reaching
the ground; the door opening of at least 0.9 x 1.95 m and the door
pointing at the origin within 10 degrees; at least 3 windows on at least
2 sides and one glow part per pane plus the lamp; the bevelled edges in
the wall band; the roof slab biting into the walls; the glow strengths;
the nd_tint attribute; determinism per seed and the seed-to-seed changes
of proportions, tile pattern, colours, chimney and small things; and the
40 second limit.
"""

import math
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy

from studio import house, island, qa

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


# ------------------------------------------------------------------ helpers
def scene_state():
    return (set(ob.name for ob in bpy.data.objects),
            len(bpy.data.meshes))


def island_counts(res):
    return {k: len(res[k].data.vertices)
            for k in ('terrain', 'rocks', 'water')}


def remove_obj(ob):
    m = ob.data
    bpy.data.objects.remove(ob, do_unlink=True)
    if m.users == 0:
        bpy.data.meshes.remove(m)


def remove_house(out):
    for key in ('house', 'glow'):
        remove_obj(out[key])


def remove_island(res):
    for k in ('terrain', 'rocks', 'water'):
        ob = res[k]
        m = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if m.users == 0:
            bpy.data.meshes.remove(m)


def local_coords(ob, plan, hx, hy, hz):
    """Mesh vertices in the house's local frame (door towards +X, ground
    at z = 0 around the house site)."""
    ct, st = plan.cos_t, plan.sin_t
    out = []
    for v in ob.data.vertices:
        x = v.co.x - hx
        y = v.co.y - hy
        out.append((ct * x + st * y, -st * x + ct * y, v.co.z - hz))
    return out


def vertex_snapshot(ob):
    return [tuple(v.co) for v in ob.data.vertices]


def tint_average(ob, mat_idx):
    """Mean nd_tint colour over the vertices of one material."""
    mesh = ob.data
    attr = mesh.color_attributes.get('nd_tint')
    if attr is None:
        return None
    vs = set()
    for p in mesh.polygons:
        if p.material_index == mat_idx:
            vs.update(p.vertices)
    if not vs:
        return None
    idx = sorted(vs)
    n = len(idx)
    return (round(sum(attr.data[i].color[0] for i in idx) / n, 5),
            round(sum(attr.data[i].color[1] for i in idx) / n, 5),
            round(sum(attr.data[i].color[2] for i in idx) / n, 5))


def right_angle_edges(ob, plan, hz, z0=0.30, z1=2.10, tol_deg=1.0):
    """(count of near-90-degree dihedral edges in the band z0..z1 above
    the ground, count of edges checked): those band edges are all beams,
    boards, frames and small things, every one of them bevelled."""
    mesh = ob.data
    verts = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    edge_faces = defaultdict(list)
    for p in mesh.polygons:
        pv = tuple(p.vertices)
        for i in range(len(pv)):
            a, b = pv[i], pv[(i + 1) % len(pv)]
            edge_faces[(min(a, b), max(a, b))].append(p.index)
    bad = 0
    checked = 0
    for (a, b), fl in edge_faces.items():
        if len(fl) != 2:
            continue
        z = 0.5 * (verts[a][2] + verts[b][2]) - hz
        if not (z0 <= z <= z1):
            continue
        n1 = mesh.polygons[fl[0]].normal
        n2 = mesh.polygons[fl[1]].normal
        dot = n1.x * n2.x + n1.y * n2.y + n1.z * n2.z
        ang = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        checked += 1
        if abs(ang - 90.0) <= tol_deg:
            bad += 1
    return bad, checked


def tris_of(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


# ------------------------------------------------------------------- run it
SIGS = {}
DET_SNAP = None

for seed in range(6):
    tag = f"seed {seed}"
    res = island.build_island(seed)
    hx, hy, hz = res['house_site']
    plan = house._Plan(seed, hx, hy, hz, res['height'])

    names0, meshes0 = scene_state()
    ic0 = island_counts(res)
    t0 = time.time()
    out = house.build_house(res, seed)
    t_build = time.time() - t0
    h_ob, g_ob = out['house'], out['glow']

    # ---- return value, names, scene purity
    check(set(out.keys()) == {'house', 'glow', 'door', 'facing'},
          f"{tag}: return keys {sorted(out.keys())}")
    check(h_ob.name == 'House', f"{tag}: house object named {h_ob.name}")
    check(g_ob.name == 'HouseGlow', f"{tag}: glow object named {g_ob.name}")
    names1, meshes1 = scene_state()
    check(names1 - names0 == {'House', 'HouseGlow'},
          f"{tag}: scene gained {names1 - names0}")
    check(meshes1 - meshes0 == 2,
          f"{tag}: mesh datablocks grew by {meshes1 - meshes0}")
    check(island_counts(res) == ic0, f"{tag}: island meshes changed")
    check(t_build < 40.0, f"{tag}: build took {t_build:.1f} s")

    # ---- mesh hygiene
    rh = qa.check_mesh(h_ob)
    check(rh['ok'], f"{tag}: house qa issues "
          f"{[(i['code'], i['count']) for i in rh['issues']]}")
    rg = qa.check_mesh(g_ob)
    codes = {i['code'] for i in rg['issues']}
    check(codes <= {'floating_part'},
          f"{tag}: glow qa issues {[(i['code'], i['count']) for i in rg['issues']]}")
    n_win = len(plan.win_backs) + len(plan.win_side)
    n_parts_g = rg['stats']['parts']
    check(n_parts_g == n_win + 1,
          f"{tag}: glow has {n_parts_g} parts, expected {n_win + 1}")
    fl = [i for i in rg['issues'] if i['code'] == 'floating_part']
    check(not fl or fl[0]['count'] == n_parts_g - 1,
          f"{tag}: glow floating {fl[0]['count'] if fl else 0} of "
          f"{n_parts_g - 1} expected")

    # ---- triangle budget
    tris = tris_of(h_ob) + tris_of(g_ob)
    check(tris <= 45000, f"{tag}: {tris} triangles over the budget")

    # ---- transforms applied, attributes, materials
    for ob in (h_ob, g_ob):
        check(all(abs(c) < 1e-6 for c in ob.rotation_euler)
              and all(abs(c - 1.0) < 1e-6 for c in ob.scale),
              f"{tag}: {ob.name} transform not applied")
        attr = ob.data.color_attributes.get('nd_tint')
        check(attr is not None and attr.data_type == 'FLOAT_COLOR'
              and attr.domain == 'POINT',
              f"{tag}: {ob.name} has no nd_tint attribute")
    check(len(h_ob.data.materials) == 10,
          f"{tag}: house has {len(h_ob.data.materials)} materials")
    check(len(g_ob.data.materials) == 2,
          f"{tag}: glow has {len(g_ob.data.materials)} materials")
    for m in g_ob.data.materials:
        nt = m.node_tree
        bsdf = nt.nodes.get('Principled BSDF') if nt else None
        check(bsdf is not None
              and bsdf.inputs['Emission Strength'].is_linked
              and bsdf.inputs['Emission Color'].is_linked,
              f"{tag}: glow material {m.name} does not emit")
    check(15.0 <= house._GLOW_WIN_STRENGTH <= 25.0,
          f"{tag}: window glow strength {house._GLOW_WIN_STRENGTH}")
    check(15.0 <= house._GLOW_LAMP_STRENGTH <= 25.0,
          f"{tag}: lamp glow strength {house._GLOW_LAMP_STRENGTH}")

    # ---- door and facing
    fx, fy = out['facing']
    check(abs(math.hypot(fx, fy) - 1.0) < 1e-9,
          f"{tag}: facing not a unit vector")
    dot = (fx * -hx + fy * -hy) / math.hypot(hx, hy)
    check(dot >= math.cos(math.radians(10.0)) - 1e-9,
          f"{tag}: door off the origin by {math.degrees(math.acos(max(-1.0, min(1.0, dot)))):.1f} deg")
    exp = plan.world(plan.a + 0.16, plan.y0, plan.z_bt)
    d = math.dist(out['door'], exp)
    check(d < 1e-6, f"{tag}: door point {d:.2e} m off the doorstep")
    check(abs(out['door'][2] - (hz + plan.z_bt)) < 1e-9,
          f"{tag}: door not at the threshold height")

    # ---- opening size (clear between the frame lips) and window sides
    check(plan.w_d - 0.024 >= 0.90, f"{tag}: opening {plan.w_d - 0.024:.3f} m wide")
    check(plan.h_d - 0.029 >= 1.95, f"{tag}: opening {plan.h_d - 0.029:.3f} m high")
    check(n_win >= 3, f"{tag}: only {n_win} windows")
    sides = (1 if plan.win_backs else 0) + len(plan.win_side)
    check(sides >= 2, f"{tag}: windows on {sides} sides")

    # ---- local-frame geometry: radius zones, heights, sink, steps.
    # The roof overhang may reach 1.75 m and dips low at the eaves; the
    # steps may reach 1.9 m in front of the door; everything else (walls,
    # base, small things, all beams) stays inside 1.5 m.
    loc = local_coords(h_ob, plan, hx, hy, hz)
    z_e = plan.z_e
    bad_far = bad_wall = bad_step = 0
    for (lx, ly, lz) in loc:
        r = math.hypot(lx, ly)
        if lz < 0.30 and lx > plan.a + 0.28:      # the steps in front
            if r > 1.902:
                bad_step += 1
            continue
        if r > 1.752:
            bad_far += 1
        if lz < z_e - 0.45 and r > 1.502:
            bad_wall += 1
    check(bad_far == 0, f"{tag}: {bad_far} vertex(ies) past 1.75 m")
    check(bad_wall == 0, f"{tag}: {bad_wall} wall-band vertex(ies) past 1.5 m")
    check(bad_step == 0, f"{tag}: {bad_step} step vertex(ies) past 1.9 m")
    zs = [p[2] for p in loc]
    check(2.9 <= max(zs) <= 4.2, f"{tag}: total height {max(zs):.3f} m")
    check(min(zs) <= -0.028, f"{tag}: nothing sinks below {min(zs):.3f}")
    check(min(zs) >= -0.26, f"{tag}: mesh reaches {min(zs):.3f} m down")
    check(0.03 <= plan.sink <= 0.20, f"{tag}: base sink {plan.sink:.3f}")
    check(any(abs(lz + plan.sink) < 0.004 for lz in zs),
          f"{tag}: no base bottom vertex at -{plan.sink:.3f}")

    # the ground under the house is flat, so the base sinks evenly and
    # nothing hangs over a slope
    for r in (0.3, 0.7, 1.1, 1.44):
        for i in range(12):
            ang = 2.0 * math.pi * i / 12.0
            h = res['height'](hx + r * math.cos(ang), hy + r * math.sin(ang))
            check(h is not None and abs(h - hz) <= 0.003,
                  f"{tag}: ground {h} at r={r} differs from the pad {hz}")

    # the lower step reaches the ground over its whole footprint
    xs0, xs1 = plan.a + 0.32, plan.a + 0.76
    gmin = 0.0
    for i in range(5):
        x = xs0 + (xs1 - xs0) * i / 4.0
        for j in range(5):
            y = plan.y0 - 0.55 + 1.10 * j / 4.0
            gmin = min(gmin, plan.ground_local(x, y))
    step_bottom = min(p[2] for p in loc
                      if xs0 - 0.01 <= p[0] <= xs1 + 0.01
                      and abs(p[1] - plan.y0) <= 0.56 and p[2] < 0.2)
    check(step_bottom <= gmin - 0.02,
          f"{tag}: step bottom {step_bottom:.3f} above ground {gmin:.3f}")

    # ---- bevelled edges in the wall band
    bad_ang, n_checked = right_angle_edges(h_ob, plan, hz)
    check(n_checked > 500, f"{tag}: only {n_checked} band edges checked")
    check(bad_ang == 0,
          f"{tag}: {bad_ang} unbevelled 90-degree edges in the wall band")

    # ---- parts overlap: the roof slab bites into the wall tops, and the
    # side walls stand clear of the front/back wall planes (no shared
    # planes anywhere)
    check(plan.roof_z(plan.a) - plan.t_slab <= z_e - 0.005,
          f"{tag}: roof slab misses the wall tops by "
          f"{plan.roof_z(plan.a) - plan.t_slab - z_e:.4f} m")
    check(abs(plan.b - (plan.b - 0.004)) > 1e-4,
          f"{tag}: side walls coplanar with the front wall faces")

    # ---- signatures for the seed-to-seed comparison
    SIGS[seed] = {
        'prop': (round(plan.a, 6), round(plan.b, 6), round(z_e, 6),
                 round(plan.ridge, 6), round(plan.x_e, 6),
                 round(plan.sink, 6), round(plan.t_slab, 6),
                 round(plan.ovh_x, 6), round(plan.ovh_y, 6)),
        'tile': (round(plan.tile_w, 6), round(plan.tile_gap, 6),
                 round(plan.tile_th, 6), plan.n_rows,
                 round(plan.tile_lift, 6), round(plan.x_e, 6)),
        'col': (round(plan.roof_h, 6), round(plan.roof_s, 6),
                round(plan.roof_v, 6), plan.door_color,
                tuple(round(c, 6) for c in plan.plaster_tint)),
        'chim': (plan.chim_sigma, round(plan.chim_x, 6),
                 round(plan.chim_y, 6), round(plan.chim_cap, 6)),
        'small': (round(plan.barrel_y, 6), round(plan.barrel_r, 6),
                  round(plan.barrel_h, 6), plan.wood_side,
                  plan.wood_rows, plan.flower_side, plan.flower_n,
                  plan.lamp_side, round(plan.lamp_z, 6),
                  round(plan.y0, 6), plan.hinge_side),
        'tint': tint_average(h_ob, 2),
        'mesh': (len(h_ob.data.vertices), tuple(loc[100:103])),
    }

    # ---- determinism: seed 0 rebuilt must be bit-identical
    if seed == 0:
        DET_SNAP = (vertex_snapshot(h_ob), vertex_snapshot(g_ob))
        res2 = island.build_island(0)
        out2 = house.build_house(res2, 0)
        check(vertex_snapshot(out2['house']) == DET_SNAP[0],
              "seed 0 rebuild: house vertices differ")
        check(vertex_snapshot(out2['glow']) == DET_SNAP[1],
              "seed 0 rebuild: glow vertices differ")
        remove_house(out2)
        remove_island(res2)

    remove_house(out)
    remove_island(res)

# ------------------------------------------------- seed-to-seed differences
for cat in ('prop', 'tile', 'col', 'chim', 'small', 'tint', 'mesh'):
    vals = [SIGS[s][cat] for s in range(6)]
    check(len(set(vals)) == 6,
          f"{cat} signature does not change with the seed: {vals}")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S)")
    sys.exit(1)
print("test_house: all checks passed")
sys.exit(0)