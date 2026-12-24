"""Tests for studio/scene.py.  Run with the blender-run wrapper; exit 0
= pass.  No rendering: for every seed 0..5 the hero is checked with
numbers (the new hero rules: at least 80 percent of the house front and
95 percent of the robot visible, the complete island inside the picture
with a margin of at least 2 percent), for every seed 0..3 and every shot
the built scene is checked with numbers -- the robot stands on the
ground (its lowest sole point within 1 cm of island['height']), touches
no tree, stone, water or house, the robot or the island fills the
allowed share of the picture and stays completely inside it, at least 95
percent of the robot is visible in wave and walk, the camera is above
the ground and inside nothing, the sun, world and colour settings are
present, at most 6 CPU threads are used, and the same seed gives the
same positions.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from bpy_extras.object_utils import world_to_camera_view

from studio import scene as scene_mod

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def check_range(value, lo, hi, msg):
    check(lo <= value <= hi, f"{msg}: {value:.4f} not in [{lo}, {hi}]")


_FORBIDDEN = ('Water', 'Rocks', 'House', 'HouseGlow', 'Plants_Trees')


def _robot_pts(mesh, n=150):
    """Up to ``n`` world-space vertices of the deformed robot, evenly
    spread over its vertices."""
    dg = bpy.context.evaluated_depsgraph_get()
    em = mesh.evaluated_get(dg)
    mw = em.matrix_world
    all_pts = [mw @ v.co for v in em.data.vertices]
    step = max(1, len(all_pts) // n)
    return all_pts[::step], em, mw


def _foot_min(mesh):
    """(min z, point at the min z) of the sole vertices, world space."""
    dg = bpy.context.evaluated_depsgraph_get()
    em = mesh.evaluated_get(dg)
    mw = em.matrix_world
    md = mesh.data
    idx = set()
    for gname in ('foot.L', 'foot.R'):
        gi = mesh.vertex_groups[gname].index
        for v in md.vertices:
            for g in v.groups:
                if g.group == gi:
                    idx.add(v.index)
    best = None
    for i in idx:
        p = mw @ em.data.vertices[i].co
        if best is None or p.z < best[0]:
            best = (p.z, p)
    return best


def _check_scene(tag, res):
    seed = res['seed']
    shot = res['shot']
    scene = bpy.context.scene
    isl = res['island']
    pl = res['plants']
    rig = res['rig']
    mesh = res['robot']['mesh']
    cam = res['camera']
    dg = bpy.context.evaluated_depsgraph_get()

    # ---- the returned dict
    for key in ('island', 'plants', 'house', 'rig', 'robot', 'camera',
                'sun', 'shot'):
        check(key in res, f"{tag}: result missing '{key}'")

    # ---- feet on the ground
    rz = rig.location.z
    g = isl['height'](rig.location.x, rig.location.y)
    check(g is not None, f"{tag}: robot off the island")
    minz, pmin = _foot_min(mesh)
    check(abs(minz - g) <= 0.01,
          f"{tag}: soles at {minz:.4f}, ground at {g:.4f}")
    gp = isl['height'](pmin.x, pmin.y)
    check(gp is not None and abs(minz - gp) <= 0.01,
          f"{tag}: lowest sole point not on the ground "
          f"({minz:.4f} vs {gp})")

    # ---- no contact with trees, stones, water, house
    for i in range(10):
        a = 2.0 * math.pi * i / 10.0
        px = rig.location.x + 0.5 * math.cos(a)
        py = rig.location.y + 0.5 * math.sin(a)
        hit, loc, _n, _i, o, _m = scene.ray_cast(dg, (px, py, rz + 2.5),
                                                 (0.0, 0.0, -1.0))
        if hit and o is not None and o.original.name in _FORBIDDEN:
            check(False, f"{tag}: robot touches {o.original.name}")
            break
    for (tx, ty, trf) in pl['tree_spots']:
        d = math.hypot(rig.location.x - tx, rig.location.y - ty)
        check(d >= trf + 0.45,
              f"{tag}: robot {d:.2f} m from a trunk (r {trf:.2f})")
    hx, hy, _hz = isl['house_site']
    d = math.hypot(rig.location.x - hx, rig.location.y - hy)
    check(d >= 2.3, f"{tag}: robot {d:.2f} m from the house")

    # ---- size in the picture, completely inside it
    if shot == 'hero':
        tv = list(isl['terrain'].data.vertices)
        wv = list(isl['water'].data.vertices)
        pts = [isl['terrain'].matrix_world @ v.co for v in tv[::23]]
        pts += [isl['water'].matrix_world @ v.co for v in wv[::3]]
        us, vs = [], []
        for p in pts:
            c = world_to_camera_view(scene, cam, p)
            us.append(c.x)
            vs.append(c.y)
        check_range(max(us) - min(us), 0.60, 0.90,
                    f"{tag}: island width share")
        check(min(us) >= 0.0 and max(us) <= 1.0 and
              min(vs) >= 0.0 and max(vs) <= 1.0,
              f"{tag}: island not completely inside the picture")
    else:
        lo, hi = (0.45, 0.70) if shot == 'wave' else (0.40, 0.70)
        pts, _em, _mw = _robot_pts(mesh, n=100000)
        corners = []
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        for x in (min(xs), max(xs)):
            for y in (min(ys), max(ys)):
                for z in (min(zs), max(zs)):
                    corners.append(Vector((x, y, z)))
        us, vs = [], []
        for p in corners:
            c = world_to_camera_view(scene, cam, p)
            us.append(c.x)
            vs.append(c.y)
        check_range(max(vs) - min(vs), lo, hi,
                    f"{tag}: robot height share")
        check(min(us) >= 0.0 and max(us) <= 1.0 and
              min(vs) >= 0.0 and max(vs) <= 1.0,
              f"{tag}: robot not completely inside the picture")
        # ---- share of the robot visible from the camera
        cam_loc = cam.matrix_world.translation
        vis = 0
        tot = 0
        for p in pts[::max(1, len(pts) // 150)]:
            d = p - cam_loc
            L = d.length
            tot += 1
            if L < 1e-6:
                vis += 1
                continue
            hit, loc, _n, _i, iobj, _m = scene.ray_cast(
                dg, cam_loc, d / L, distance=L + 0.6)
            if hit and iobj is not None and iobj.original is not mesh:
                if (loc - cam_loc).length < L - 0.05:
                    continue
            vis += 1
        check(vis / tot >= 0.95,
              f"{tag}: only {vis / tot:.3f} of the robot visible")

    # ---- camera above the ground, inside nothing
    loc = cam.matrix_world.translation
    cg = isl['height'](loc.x, loc.y)
    if cg is not None:
        check(loc.z > cg + 0.3,
              f"{tag}: camera at {loc.z:.2f} over ground {cg:.2f}")
    else:
        check(loc.z > 0.5, f"{tag}: camera outside the island too low")
    for d in scene_mod._ray_dirs():
        hit, _l, _n, _i, _o, _m = scene.ray_cast(dg, loc, d,
                                                 distance=0.5)
        if hit:
            check(False, f"{tag}: camera inside something")
            break

    # ---- sun, world and colour settings
    sun = res['sun']
    check(sun.data.type == 'SUN', f"{tag}: no sun light")
    check(sun.data.energy > 0.0, f"{tag}: sun energy")
    d = -(sun.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0)))
    el = math.degrees(math.atan2(-d.z, math.hypot(d.x, d.y)))
    check_range(el, 5.0, 40.0, f"{tag}: sun elevation")
    world = scene.world
    check(world is not None and world.use_nodes,
          f"{tag}: no node world")
    check(world is not None and any(
              n.bl_idname == 'ShaderNodeBackground'
              for n in world.node_tree.nodes),
          f"{tag}: world has no background node")
    sky = res.get('sky')
    check(sky is not None and sky.type == 'MESH',
          f"{tag}: no sky dome")
    check(scene.view_settings.view_transform in ('AgX', 'Filmic'),
          f"{tag}: view transform {scene.view_settings.view_transform}")
    check(scene.render.threads_mode == 'FIXED' and
          scene.render.threads <= 6,
          f"{tag}: render threads {scene.render.threads}")
    check(scene.cycles.device == 'CPU', f"{tag}: not CPU")
    if shot in ('wave', 'walk'):
        check(cam.data.dof.use_dof, f"{tag}: no depth of field")
    else:
        check(not cam.data.dof.use_dof, f"{tag}: hero has depth of field")


def _check_hero_new(tag, res):
    """The new hero rules, with numbers: at least 80 percent of the house
    front and 95 percent of the robot visible from the camera, the
    complete island (terrain, water, trees, house, rocks) inside the
    picture with a margin of at least 2 percent, and the island still
    filling 60 to 90 percent of its width."""
    scene = bpy.context.scene
    isl = res['island']
    pl = res['plants']
    hs = res['house']
    cam = res['camera']
    mesh = res['robot']['mesh']
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for obj, stride in ((isl['terrain'], 23), (isl['water'], 3),
                        (pl['trees'], 37), (hs['house'], 17),
                        (isl['rocks'], 11)):
        pts += [obj.matrix_world @ v.co
                for v in list(obj.data.vertices)[::stride]]
    us, vs = [], []
    for p in pts:
        c = world_to_camera_view(scene, cam, p)
        us.append(c.x)
        vs.append(c.y)
    margin = min(min(us), 1.0 - max(us), min(vs), 1.0 - max(vs))
    check(margin >= 0.02, f"{tag}: hero margin {margin:.3f} below 0.02")
    # the house front face
    fpts = scene_mod.front_points(hs)
    fac = Vector((hs['facing'][0], hs['facing'][1], 0.0))
    cam_loc = cam.matrix_world.translation
    vis = 0
    for p in fpts:
        d = p - cam_loc
        L = d.length
        hit, loc, nrm, _i, o, _m = scene.ray_cast(
            dg, cam_loc, d / L, distance=L + 0.5)
        if hit and o is not None:
            if (o.original.name in ('House', 'HouseGlow') and
                    (nrm.dot(fac) > 0.3 or (loc - p).length < 0.15)):
                vis += 1
        else:
            vis += 1
    check(vis / len(fpts) >= 0.80,
          f"{tag}: house front share {vis / len(fpts):.3f}")
    # the robot
    rpts, _em, _mw = _robot_pts(mesh, n=150)
    vis = 0
    tot = 0
    for p in rpts:
        d = p - cam_loc
        L = d.length
        tot += 1
        if L < 1e-6:
            vis += 1
            continue
        hit, loc, _n, _i, iobj, _m = scene.ray_cast(
            dg, cam_loc, d / L, distance=L + 0.6)
        if hit and iobj is not None and iobj.original is not mesh:
            if (loc - cam_loc).length < L - 0.05:
                continue
        vis += 1
    check(vis / tot >= 0.95, f"{tag}: hero robot share {vis / tot:.3f}")


def _positions(res):
    rig = res['rig']
    cam = res['camera']
    sun = res['sun']
    return (tuple(rig.location), tuple(rig.rotation_euler),
            tuple(cam.matrix_world.translation),
            tuple(cam.rotation_euler), tuple(sun.rotation_euler))


def main():
    for seed in range(6):
        tag = f"seed {seed} hero"
        print(tag, "...")
        res = scene_mod.build_scene(seed=seed, shot='hero')
        _check_scene(tag, res)
        _check_hero_new(tag, res)
    for seed in range(4):
        for shot in ('wave', 'walk'):
            tag = f"seed {seed} {shot}"
            print(tag, "...")
            res = scene_mod.build_scene(seed=seed, shot=shot)
            _check_scene(tag, res)
    # ---- the same seed gives the same positions (the positions are
    # snapshotted before the second build clears the first scene)
    pa = _positions(scene_mod.build_scene(seed=0, shot='wave'))
    pb = _positions(scene_mod.build_scene(seed=0, shot='wave'))
    check(pa == pb, "seed 0 wave: positions differ between builds")
    pa = _positions(scene_mod.build_scene(seed=0, shot='hero'))
    pb = _positions(scene_mod.build_scene(seed=0, shot='hero'))
    check(pa == pb, "seed 0 hero: positions differ between builds")

    if FAILURES:
        print(f"{len(FAILURES)} FAILURES")
        sys.exit(1)
    print("all scene tests passed")
    sys.exit(0)


main()