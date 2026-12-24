"""One complete studio scene: the island, plants, house and the rigged
robot under a late golden sun, with a node sky (colour gradient, soft
clouds, horizon haze), far islands for depth in ``hero``, and three
computed cameras (Blender 4.5, bpy/bmesh/mathutils only, no image files).

``build_scene(seed=0, shot='hero', quality='draft')`` clears the open
scene of objects, builds everything with the seeded generators and sets
light, sky, camera and render settings.  It returns::

    {'island', 'plants', 'house', 'rig', 'robot', 'camera', 'sun',
     'shot', 'seed', 'actions', 'world', 'frame', 'far'}

The three shots:

``hero``    a wide picture of the whole floating island from slightly
            above: rock underside, waterfall, house, trees and robot all
            recognisable, the complete island inside the picture with a
            margin of at least 2 percent and filling 60 to 90 percent of
            its width.  The camera direction is chosen by calculation
            around the whole island (every azimuth, three heights) and
            scored on the house front, the robot, the pond, the
            waterfall and the spread of the trees; the sky is a full
            story of its own (gradient, sunlit clouds, a sea of clouds
            below and small far islands behind).
``wave``    the robot on the meadow waves at the camera (the Wave action
            at the frame where the hand is highest), house and trees
            behind it; the robot fills 45 to 70 percent of the picture
            height and is completely visible.
``walk``    the robot in the middle of a step (the Walk action) on the
            way between the meadow and the house, seen low from the side
            or three quarters, sky and pond or trees behind it; the robot
            fills 40 to 70 percent of the picture height.

Rules held for every seed: the robot stands on the ground (the lowest
point of its soles within 1 cm of ``island['height'](x, y)``, never
touching a tree, bush, stone, water or the house -- found by ray casts
and distance checks against the scene, not by fixed numbers); at least
95 percent of the robot is visible from the camera in wave and walk; the
camera is above the ground and never inside anything.  All randomness
comes from ``random.Random(seed)``-derived streams, so the same seed
gives the same positions.
"""

import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from bpy_extras.object_utils import world_to_camera_view

from . import anim, geo, house, island, nature_mats, plants, robot, rig

__all__ = ["build_scene", "SHOTS", "front_points"]

SHOTS = ("hero", "wave", "walk")

# ---- framing targets (shares of the picture) ----------------------------
_FILL_HERO = 0.78          # island width as a share of the picture width
_FILL_WAVE = 0.57          # robot height share (allowed 0.45 .. 0.70)
_FILL_WALK = 0.55          # robot height share (allowed 0.40 .. 0.70)
_MIN_VIS = 0.95            # minimum share of the robot visible
_HERO_MARGIN = 0.95        # biggest allowed span of everything in the picture
_HERO_FILL_MIN = 0.60      # the island must keep at least this width share
_SUN_AZ_HERO = 1.85        # side sun: lit and dark side of the rock

# ---- camera and light geometry ------------------------------------------
_SUN_EL = math.radians(16.0)     # late golden sun: long soft shadows
_WAVE_Z = 1.25                   # wave camera height above the ground
_WALK_Z = 1.15                   # walk camera: low
_CAM_CLEAR = 0.7                 # nothing closer than this to the camera
_LENS = {'hero': 32.0, 'wave': 50.0, 'walk': 45.0}
_DOF_FSTOP = 4.5                 # light depth of field, wave and walk only
_EXPOSURE = 0.35

# the footprint check keeps the robot's disc clear of these objects
_FORBIDDEN = ('Water', 'Rocks', 'House', 'HouseGlow', 'Plants_Trees')

_FOOT_GROUPS = ('foot.L', 'foot.R')


# --------------------------------------------------------------------------
# scene clearing and render settings
# --------------------------------------------------------------------------
def _clear_scene():
    """Remove every object, action and world and purge the orphaned
    geometry and light/camera data they leave behind.  Materials stay:
    studio.nature_mats and studio.mats cache them by seed on purpose,
    and a purged material would leave a dead reference in their cache.
    The open scene belongs to the caller."""
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    for w in list(bpy.data.worlds):
        bpy.data.worlds.remove(w)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.lights,
                 bpy.data.cameras, bpy.data.curves):
        for x in list(coll):
            if x.users == 0:
                coll.remove(x)


def _render_settings(scene, quality):
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 6
    scene.cycles.use_denoising = True
    if quality == 'final':
        scene.render.resolution_x = 1920
        scene.render.resolution_y = 1080
        scene.cycles.samples = 128
        scene.cycles.time_limit = 590.0
    else:
        scene.render.resolution_x = 640
        scene.render.resolution_y = 360
        scene.cycles.samples = 24
        scene.cycles.time_limit = 0.0
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = _EXPOSURE


# --------------------------------------------------------------------------
# small geometry helpers
# --------------------------------------------------------------------------
def _obj_corners(obj):
    """The eight world-space corners of an object's bounding box."""
    mw = obj.matrix_world
    return [mw @ Vector(c) for c in obj.bound_box]


def _aabb_corners(pts):
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    out = []
    for x in (min(xs), max(xs)):
        for y in (min(ys), max(ys)):
            for z in (min(zs), max(zs)):
                out.append(Vector((x, y, z)))
    return out


def _set_cam(cam, loc, aim):
    """Point the camera from ``loc`` at ``aim`` by setting its matrix
    directly (no depsgraph update needed for the projection maths)."""
    q = (Vector(aim) - Vector(loc)).to_track_quat('-Z', 'Y')
    cam.matrix_world = Matrix.LocRotScale(Vector(loc), q,
                                          Vector((1.0, 1.0, 1.0)))


def _extent(scene, cam, pts):
    """(umin, umax, vmin, vmax) of the points in camera view."""
    us, vs = [], []
    for p in pts:
        c = world_to_camera_view(scene, cam, p)
        us.append(c.x)
        vs.append(c.y)
    return min(us), max(us), min(vs), max(vs)


def _fit_dist(scene, cam, pts, target, dirv, fill, axis):
    """Binary-search the camera distance at which ``pts`` span ``fill``
    of the picture along ``axis`` ('u' width or 'v' height)."""
    lo, hi = 1.5, 140.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        _set_cam(cam, Vector(target) + dirv * mid, target)
        umin, umax, vmin, vmax = _extent(scene, cam, pts)
        e = (umax - umin) if axis == 'u' else (vmax - vmin)
        if e < fill:
            hi = mid          # too far: the span is too small
        else:
            lo = mid
    d = 0.5 * (lo + hi)
    _set_cam(cam, Vector(target) + dirv * d, target)
    return d


def _center_camera(scene, cam, pts, target, dirv, d):
    """Slide the aim point in the camera plane until the points are
    centred in the picture.  Returns the final aim point."""
    target = Vector(target)
    for _ in range(4):
        _set_cam(cam, target + dirv * d, target)
        umin, umax, vmin, vmax = _extent(scene, cam, pts)
        mu = 0.5 * (umin + umax)
        mv = 0.5 * (vmin + vmax)
        if abs(mu - 0.5) < 0.004 and abs(mv - 0.5) < 0.004:
            break
        m3 = cam.matrix_world.to_3x3()
        right = m3 @ Vector((1.0, 0.0, 0.0))
        up = m3 @ Vector((0.0, 1.0, 0.0))
        c0 = world_to_camera_view(scene, cam, target)
        cx = world_to_camera_view(scene, cam, target + right * 0.5)
        cy = world_to_camera_view(scene, cam, target + up * 0.5)
        # du/dv are the view shifts of a point that moves WITH the aim
        # point; fixed content moves the opposite way, so to bring the
        # content centre to 0.5 the aim moves by (m - 0.5) per unit shift
        du = (cx.x - c0.x) / 0.5
        dv = (cy.y - c0.y) / 0.5
        if abs(du) < 1e-9 or abs(dv) < 1e-9:
            break
        target = target + right * ((mu - 0.5) / du) + \
            up * ((mv - 0.5) / dv)
    _set_cam(cam, target + dirv * d, target)
    return target


def _ray_dirs(n=14):
    """Unit directions spread over the sphere (for the camera clearance)."""
    dirs = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        a = i * ga
        dirs.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    return dirs


# --------------------------------------------------------------------------
# fast numpy projection (the hero camera search scores ~80 candidates)
# --------------------------------------------------------------------------
def _obj_pts(obj, stride):
    """World-space vertices of an object, every ``stride``-th one, as an
    (n, 3) numpy array (these objects all sit at the origin)."""
    n = len(obj.data.vertices)
    flat = np.empty(n * 3, dtype=float)
    obj.data.vertices.foreach_get('co', flat)
    return flat.reshape(n, 3)[::stride]


def _np_basis(fwd):
    """(forward, right, up) unit vectors of a camera looking along ``fwd``
    with the world Z as up."""
    f = np.asarray(fwd, dtype=float)
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u


def _np_proj(pts, loc, basis, lens):
    """(us, vs) in picture coordinates (0..1) of the points ``pts`` from
    the camera at ``loc`` looking along ``-dirv`` with the given basis.
    The sensor is 36 mm wide, so the picture is 16:9 with 20.25 mm height."""
    f, r, u = basis
    d = pts - loc
    zc = np.maximum(d @ f, 1e-6)
    us = 0.5 + (d @ r) / zc * (lens / 36.0)
    vs = 0.5 + (d @ u) / zc * (lens / 20.25)
    return us, vs


def _np_fit(sil, target, dirv, basis, lens, fill):
    """Distance at which the silhouette points span ``fill`` of the width."""
    lo, hi = 1.5, 140.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        us, _vs = _np_proj(sil, target + dirv * mid, basis, lens)
        if us.max() - us.min() < fill:
            hi = mid          # too far: the span is too small
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _np_margin_fit(allp, target, dirv, basis, lens, d):
    """Zoom out until every point of the island spans at most _HERO_MARGIN
    of the picture on both axes, so nothing is cut off."""
    for _ in range(10):
        us, vs = _np_proj(allp, target + dirv * d, basis, lens)
        su = us.max() - us.min()
        sv = vs.max() - vs.min()
        if su <= _HERO_MARGIN and sv <= _HERO_MARGIN:
            break
        d *= max(su, sv) / _HERO_MARGIN * 1.01
    return d


def _fit_cam(allp, sil, target, dirv, lens):
    """The hero camera geometry: fit the distance on the silhouette, zoom
    out until nothing is cut off, then turn the view around the fixed
    camera position until the island is centred (turning keeps the spans,
    sliding the camera would shrink the width).  Returns (pos, aim, d,
    ok) with ok False when the width share fell below its floor."""
    basis0 = _np_basis(-dirv)
    d = _np_fit(sil, target, dirv, basis0, lens, _FILL_HERO)
    d = _np_margin_fit(allp, target, dirv, basis0, lens, d)
    pos = target + dirv * d
    aim = target.copy()
    for _ in range(6):
        basis = _np_basis(aim - pos)
        us, vs = _np_proj(allp, pos, basis, lens)
        mu = 0.5 * (us.min() + us.max())
        mv = 0.5 * (vs.min() + vs.max())
        if abs(mu - 0.5) < 0.003 and abs(mv - 0.5) < 0.003:
            break
        L = float(np.linalg.norm(aim - pos))
        # turning the view towards the content centre by delta moves the
        # content back by delta * lens / sensor, so delta has the sign of
        # (m - 0.5)
        aim = aim + basis[1] * ((mu - 0.5) * L * 36.0 / lens) \
            + basis[2] * ((mv - 0.5) * L * 20.25 / lens)
    basis = _np_basis(aim - pos)
    us, vs = _np_proj(sil, pos, basis, lens)
    ok = (us.max() - us.min()) >= _HERO_FILL_MIN + 0.005
    return pos, aim, d, ok


def front_points(hs):
    """16 sample points on the front face of the house (the wall the door
    is in): across the door and the wall beside it, from the threshold to
    below the upper girder, clear of the corner posts and the girder
    bands so the trim never fakes an occlusion.  Used by the camera
    search and by the tests to measure how much of the house front the
    camera sees."""
    dx, dy, dz = hs['door']
    fx, fy = hs['facing']
    lat = Vector((-fy, fx, 0.0))
    base = Vector((dx, dy, dz))
    pts = []
    for u in (-0.70, -0.25, 0.25, 0.70):
        for z in (0.20, 0.70, 1.20, 1.90):
            pts.append(base + lat * u + Vector((0.0, 0.0, z)))
    return pts


# --------------------------------------------------------------------------
# robot evaluation helpers
# --------------------------------------------------------------------------
def _foot_indices(mesh):
    md = mesh.data
    idx = set()
    for gname in _FOOT_GROUPS:
        gi = mesh.vertex_groups[gname].index
        for v in md.vertices:
            for g in v.groups:
                if g.group == gi:
                    idx.add(v.index)
    return sorted(idx)


def _sole_min_z(mesh):
    """Lowest sole point of the deformed robot, in mesh-local z (which is
    world z while the rig stands at the origin)."""
    dg = bpy.context.evaluated_depsgraph_get()
    em = mesh.evaluated_get(dg)
    idx = _foot_indices(mesh)
    return min(em.data.vertices[i].co.z for i in idx)


def _robot_world_pts(mesh, stride=1):
    """World-space vertices of the deformed robot."""
    dg = bpy.context.evaluated_depsgraph_get()
    em = mesh.evaluated_get(dg)
    mw = em.matrix_world
    pts = [mw @ v.co for v in em.data.vertices]
    return pts[::stride]


def _assign_action(scene, rig_obj, action, frame):
    ad = rig_obj.animation_data
    if ad is None:
        ad = rig_obj.animation_data_create()
    ad.action = action
    if ad.action_slot is None and len(action.slots) == 1:
        ad.action_slot = action.slots[0]
    scene.frame_set(frame)


def _place_robot(scene, rig_obj, mesh, x, y, ground, theta):
    """Move and turn the armature so the robot stands at (x, y) on the
    ground with its soles touching it, facing direction ``theta``."""
    rig_obj.rotation_euler = (0.0, 0.0, theta)
    rig_obj.location = (x, y, 0.0)
    scene.frame_set(scene.frame_current)
    bpy.context.view_layer.update()
    s = _sole_min_z(mesh)
    rig_obj.location = (x, y, ground - s)
    bpy.context.view_layer.update()


def _visible_share(scene, dg, cam_loc, pts, robot_obj):
    """Share of the robot's sampled points the camera sees: a point is
    visible when the first hit on the ray from the camera is the robot
    itself (or the ray misses everything past it)."""
    vis = 0
    tot = 0
    for p in pts:
        d = p - cam_loc
        L = d.length
        tot += 1
        if L < 1e-6:
            vis += 1
            continue
        dn = d / L
        hit, loc, _n, _i, iobj, _m = scene.ray_cast(dg, cam_loc, dn,
                                                    distance=L + 0.6)
        if hit and iobj is not None and iobj.original is not robot_obj:
            if (loc - cam_loc).length < L - 0.05:
                continue
        vis += 1
    return vis / tot


def _spot_clear(scene, dg, isl, pl, x, y):
    """True when the disc of radius 0.55 around (x, y) holds nothing but
    ground: no water, stone, tree, bush or house near it, and the ground
    flat enough under the feet (the height spread across the footprint)."""
    h = isl['height']
    g = h(x, y)
    if g is None:
        return False
    pts = [(x, y)]
    for i in range(10):
        a = 2.0 * math.pi * i / 10.0
        pts.append((x + 0.55 * math.cos(a), y + 0.55 * math.sin(a)))
    for (px, py) in pts:
        gp = h(px, py)
        if gp is None or abs(gp - g) > 0.012:
            return False
        hit, loc, _n, _i, o, _m = scene.ray_cast(dg, (px, py, g + 3.0),
                                                 (0.0, 0.0, -1.0))
        if hit and o is not None and o.original.name in _FORBIDDEN:
            return False
    for (tx, ty, trf) in pl['tree_spots']:
        if math.hypot(x - tx, y - ty) < trf + 1.2:
            return False
    hx, hy, _hz = isl['house_site']
    if math.hypot(x - hx, y - hy) < 2.6:
        return False
    return True


def _cam_clear(scene, dg, isl, loc):
    """True when the camera stands above the ground with nothing within
    0.7 m of it."""
    g = isl['height'](loc.x, loc.y)
    if g is not None and loc.z < g + 0.4:
        return False
    if g is None and loc.z < 0.5:
        return False
    for d in _ray_dirs():
        hit, _l, _n, _i, _o, _m = scene.ray_cast(dg, loc, d,
                                                 distance=_CAM_CLEAR)
        if hit:
            return False
    return True


# --------------------------------------------------------------------------
# world, sun and extra lights
# --------------------------------------------------------------------------
def _make_world(seed):
    """A uniform cool ambient world.  The visible sky -- colour
    gradient, soft clouds and horizon haze, all from nodes -- lives on
    the camera-only dome of :func:`_sky_dome`, because the direction
    coordinates of the world shader evaluate constant in Cycles here."""
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    out.location = (400, 0)
    bg = nt.nodes.new('ShaderNodeBackground')
    bg.location = (200, 0)
    bg.inputs['Color'].default_value = (0.42, 0.55, 0.80, 1.0)
    bg.inputs['Strength'].default_value = 0.55
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    return world


def _sky_dome(scene, hero=False, sun_az=0.0):
    """The visible sky: a huge dome around the whole scene whose node
    material paints a colour gradient over the height on the dome, soft
    noise clouds above the horizon and a warm horizon haze for depth.
    The dome sees camera rays only, so it never blocks the sun and adds
    no light of its own.  With ``hero`` the picture gets the full sky of
    the wide shot: a deeper gradient, large sunlit clouds, a glow around
    the sun near the horizon and a sea of clouds below the island."""
    for old in (bpy.data.meshes.get("SkyDome_mesh"),
                bpy.data.materials.get("SkyDome_mat")):
        if old is not None:
            coll = (bpy.data.meshes if isinstance(old, bpy.types.Mesh)
                    else bpy.data.materials)
            coll.remove(old)
    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=5, radius=300.0)
    finally:
        me = bpy.data.meshes.new("SkyDome_mesh")
        bm.to_mesh(me)
        bm.free()
    ob = bpy.data.objects.new("SkyDome", me)
    scene.collection.objects.link(ob)
    ob.visible_camera = True
    ob.visible_shadow = False
    ob.visible_diffuse = False
    ob.visible_glossy = False
    ob.visible_transmission = False
    ob.visible_volume_scatter = False
    geo.shade_smooth(ob, 80.0)
    mat = bpy.data.materials.new("SkyDome_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (900, 0)
    emit = nt.nodes.new('ShaderNodeEmission')
    emit.location = (700, 0)
    emit.inputs['Strength'].default_value = 1.15
    nt.links.new(emit.outputs['Emission'], out.inputs['Surface'])
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (-800, 0)
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    sep.location = (-600, 0)
    nt.links.new(tc.outputs['Generated'], sep.inputs['Vector'])
    # height over the dome; 0.5 of the generated coordinate is the
    # horizon line of the sphere
    sky = nt.nodes.new('ShaderNodeMapRange')
    sky.location = (-400, 100)
    sky.inputs['From Min'].default_value = 0.50
    sky.inputs['From Max'].default_value = 0.58
    sky.clamp = True
    nt.links.new(sep.outputs['Z'], sky.inputs['Value'])
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.location = (-200, 100)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1.00, 0.55, 0.26, 1.0)
    ramp.color_ramp.elements[1].position = 0.40
    ramp.color_ramp.elements[1].color = (0.42, 0.52, 0.68, 1.0)
    e = ramp.color_ramp.elements.new(1.0)
    e.color = (0.08, 0.22, 0.52, 1.0)
    nt.links.new(sky.outputs['Result'], ramp.inputs['Fac'])
    # soft clouds: noise over the dome position, only above the horizon
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.location = (-400, -200)
    noise.inputs['Scale'].default_value = 22.0
    noise.inputs['Detail'].default_value = 6.0
    noise.inputs['Roughness'].default_value = 0.55
    nt.links.new(tc.outputs['Generated'], noise.inputs['Vector'])
    cmask = nt.nodes.new('ShaderNodeMapRange')
    cmask.location = (-200, -200)
    cmask.inputs['From Min'].default_value = 0.58
    cmask.inputs['From Max'].default_value = 0.75
    cmask.clamp = True
    nt.links.new(noise.outputs['Fac'], cmask.inputs['Value'])
    zmask = nt.nodes.new('ShaderNodeMapRange')
    zmask.location = (-200, -420)
    zmask.inputs['From Min'].default_value = 0.53 if not hero else 0.51
    zmask.inputs['From Max'].default_value = 0.60 if not hero else 0.57
    zmask.clamp = True
    nt.links.new(sep.outputs['Z'], zmask.inputs['Value'])
    cmul = nt.nodes.new('ShaderNodeMath')
    cmul.location = (0, -300)
    cmul.operation = 'MULTIPLY'
    nt.links.new(cmask.outputs['Result'], cmul.inputs[0])
    nt.links.new(zmask.outputs['Result'], cmul.inputs[1])
    if not hero:
        cloud = nt.nodes.new('ShaderNodeMixRGB')
        cloud.location = (200, 0)
        nt.links.new(ramp.outputs['Color'], cloud.inputs['Color1'])
        nt.links.new(cmul.outputs['Value'], cloud.inputs['Fac'])
        cloud.inputs['Color2'].default_value = (1.00, 0.95, 0.88, 1.0)
        # warm horizon haze for depth, strongest at the horizon line
        hm = nt.nodes.new('ShaderNodeMapRange')
        hm.location = (0, -420)
        hm.inputs['From Min'].default_value = 0.52
        hm.inputs['From Max'].default_value = 0.46
        hm.clamp = True
        nt.links.new(sep.outputs['Z'], hm.inputs['Value'])
        haze = nt.nodes.new('ShaderNodeMixRGB')
        haze.location = (450, 0)
        nt.links.new(hm.outputs['Result'], haze.inputs['Fac'])
        # MixRGB picks Color1 at Fac 0, so the sky goes in Color1 and the
        # warm haze in Color2 (Fac 1 below the horizon)
        haze.inputs['Color2'].default_value = (0.92, 0.72, 0.55, 1.0)
        nt.links.new(cloud.outputs['Color'], haze.inputs['Color1'])
        nt.links.new(haze.outputs['Color'], emit.inputs['Color'])
        me.materials.append(mat)
        return ob
    # ---- the hero sky: a deeper gradient, big sunlit clouds, a glow
    # around the sun near the horizon and a sea of clouds below.  The
    # warm band is thin: the camera looks along a low band of sky, so the
    # blue has to arrive just above the horizon to not read as a wall
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (1.00, 0.60, 0.30, 1.0)
    ramp.color_ramp.elements[1].position = 0.10
    ramp.color_ramp.elements[1].color = (0.45, 0.58, 0.78, 1.0)
    e.position = 0.70
    e.color = (0.04, 0.12, 0.40, 1.0)
    sky.inputs['From Min'].default_value = 0.50
    sky.inputs['From Max'].default_value = 0.72
    # large soft cloud shapes, lit from one side: the noise mask covers
    # the sky, a second noise lights the cloud tops warm and leaves the
    # undersides cool grey.  The generated coordinate spans the whole
    # 600 m dome, so the scale has to be high for cloud-sized shapes
    noise.inputs['Scale'].default_value = 28.0
    noise.inputs['Detail'].default_value = 8.0
    noise.inputs['Roughness'].default_value = 0.50
    cmask.inputs['From Min'].default_value = 0.54
    cmask.inputs['From Max'].default_value = 0.72
    lit = nt.nodes.new('ShaderNodeTexNoise')
    lit.location = (-400, -620)
    lit.inputs['Scale'].default_value = 14.0
    lit.inputs['Detail'].default_value = 5.0
    nt.links.new(tc.outputs['Generated'], lit.inputs['Vector'])
    lmap = nt.nodes.new('ShaderNodeMapRange')
    lmap.location = (-200, -620)
    lmap.inputs['From Min'].default_value = 0.36
    lmap.inputs['From Max'].default_value = 0.72
    lmap.clamp = True
    nt.links.new(lit.outputs['Fac'], lmap.inputs['Value'])
    ccol = nt.nodes.new('ShaderNodeMixRGB')
    ccol.location = (0, -620)
    nt.links.new(lmap.outputs['Result'], ccol.inputs['Fac'])
    ccol.inputs['Color1'].default_value = (0.52, 0.58, 0.70, 1.0)
    ccol.inputs['Color2'].default_value = (1.00, 0.94, 0.82, 1.0)
    cmul2 = nt.nodes.new('ShaderNodeMath')
    cmul2.location = (0, -300)
    cmul2.operation = 'MULTIPLY'
    nt.links.new(cmul.outputs['Value'], cmul2.inputs[0])
    cmul2.inputs[1].default_value = 0.92
    cloud2 = nt.nodes.new('ShaderNodeMixRGB')
    cloud2.location = (200, 0)
    nt.links.new(ramp.outputs['Color'], cloud2.inputs['Color1'])
    nt.links.new(cmul2.outputs['Value'], cloud2.inputs['Fac'])
    nt.links.new(ccol.outputs['Color'], cloud2.inputs['Color2'])
    # the glow around the sun: warm where the sky direction points at the
    # sun azimuth, strongest in the band above the horizon
    dx = nt.nodes.new('ShaderNodeMath')
    dx.location = (-600, -820)
    dx.operation = 'MULTIPLY_ADD'
    nt.links.new(sep.outputs['X'], dx.inputs[0])
    dx.inputs[1].default_value = 2.0
    dx.inputs[2].default_value = -1.0
    dy = nt.nodes.new('ShaderNodeMath')
    dy.location = (-600, -940)
    dy.operation = 'MULTIPLY_ADD'
    nt.links.new(sep.outputs['Y'], dy.inputs[0])
    dy.inputs[1].default_value = 2.0
    dy.inputs[2].default_value = -1.0
    # dot of the sky direction with the sun azimuth: dx*cos + dy*sin
    m1 = nt.nodes.new('ShaderNodeMath')
    m1.location = (-400, -860)
    m1.operation = 'MULTIPLY_ADD'
    nt.links.new(dx.outputs['Value'], m1.inputs[0])
    m1.inputs[1].default_value = math.cos(sun_az)
    m2 = nt.nodes.new('ShaderNodeMath')
    m2.location = (-400, -980)
    m2.operation = 'MULTIPLY_ADD'
    nt.links.new(dy.outputs['Value'], m2.inputs[0])
    nt.links.new(m1.outputs['Value'], m2.inputs[2])
    m2.inputs[1].default_value = math.sin(sun_az)
    gmap = nt.nodes.new('ShaderNodeMapRange')
    gmap.location = (-200, -860)
    gmap.inputs['From Min'].default_value = 0.45
    gmap.inputs['From Max'].default_value = 0.95
    gmap.clamp = True
    nt.links.new(m2.outputs['Value'], gmap.inputs['Value'])
    band = nt.nodes.new('ShaderNodeMapRange')
    band.location = (-200, -1060)
    band.inputs['From Min'].default_value = 0.52
    band.inputs['From Max'].default_value = 0.66
    band.inputs['To Min'].default_value = 1.0
    band.inputs['To Max'].default_value = 0.0
    band.clamp = True
    nt.links.new(sep.outputs['Z'], band.inputs['Value'])
    gmul = nt.nodes.new('ShaderNodeMath')
    gmul.location = (0, -900)
    gmul.operation = 'MULTIPLY'
    nt.links.new(gmap.outputs['Result'], gmul.inputs[0])
    nt.links.new(band.outputs['Result'], gmul.inputs[1])
    glow = nt.nodes.new('ShaderNodeMixRGB')
    glow.location = (400, 0)
    nt.links.new(cloud2.outputs['Color'], glow.inputs['Color1'])
    nt.links.new(gmul.outputs['Value'], glow.inputs['Fac'])
    glow.inputs['Color2'].default_value = (1.00, 0.72, 0.40, 1.0)
    # a sea of clouds below the island: soft white banks under the
    # horizon, thinning downwards
    sea_n = nt.nodes.new('ShaderNodeTexNoise')
    sea_n.location = (-400, -1260)
    sea_n.inputs['Scale'].default_value = 40.0
    sea_n.inputs['Detail'].default_value = 7.0
    sea_n.inputs['Roughness'].default_value = 0.55
    nt.links.new(tc.outputs['Generated'], sea_n.inputs['Vector'])
    sea_m = nt.nodes.new('ShaderNodeMapRange')
    sea_m.location = (-200, -1260)
    sea_m.inputs['From Min'].default_value = 0.30
    sea_m.inputs['From Max'].default_value = 0.52
    sea_m.clamp = True
    nt.links.new(sea_n.outputs['Fac'], sea_m.inputs['Value'])
    # the sea covers everything below the horizon line, thinning a little
    # with depth so the far cloud tops stay brighter than the near ones
    below = nt.nodes.new('ShaderNodeMapRange')
    below.location = (-200, -1460)
    below.inputs['From Min'].default_value = 0.50
    below.inputs['From Max'].default_value = 0.47
    below.clamp = True
    nt.links.new(sep.outputs['Z'], below.inputs['Value'])
    depth = nt.nodes.new('ShaderNodeMapRange')
    depth.location = (-200, -1620)
    depth.inputs['From Min'].default_value = 0.47
    depth.inputs['From Max'].default_value = 0.20
    depth.inputs['To Min'].default_value = 1.0
    depth.inputs['To Max'].default_value = 0.85
    depth.clamp = True
    nt.links.new(sep.outputs['Z'], depth.inputs['Value'])
    sea_mul = nt.nodes.new('ShaderNodeMath')
    sea_mul.location = (0, -1300)
    sea_mul.operation = 'MULTIPLY'
    nt.links.new(sea_m.outputs['Result'], sea_mul.inputs[0])
    nt.links.new(below.outputs['Result'], sea_mul.inputs[1])
    sea_mul2 = nt.nodes.new('ShaderNodeMath')
    sea_mul2.location = (0, -1460)
    sea_mul2.operation = 'MULTIPLY'
    nt.links.new(sea_mul.outputs['Value'], sea_mul2.inputs[0])
    nt.links.new(depth.outputs['Result'], sea_mul2.inputs[1])
    sea = nt.nodes.new('ShaderNodeMixRGB')
    sea.location = (600, 0)
    nt.links.new(glow.outputs['Color'], sea.inputs['Color1'])
    nt.links.new(sea_mul2.outputs['Value'], sea.inputs['Fac'])
    sea.inputs['Color2'].default_value = (0.96, 0.93, 0.90, 1.0)
    nt.links.new(sea.outputs['Color'], emit.inputs['Color'])
    me.materials.append(mat)
    return ob


def _make_sun(scene, az):
    """The late golden sun: low, warm, a little soft, with a clear
    direction from the camera's left or right front."""
    data = bpy.data.lights.new("Sun", 'SUN')
    data.energy = 6.5
    data.color = (1.0, 0.86, 0.68)
    data.angle = 0.045
    ob = bpy.data.objects.new("Sun", data)
    scene.collection.objects.link(ob)
    el = _SUN_EL
    ob.location = (18.0 * math.cos(el) * math.cos(az),
                   18.0 * math.cos(el) * math.sin(az),
                   18.0 * math.sin(el))
    d = -Vector(ob.location).normalized()
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return ob


def _fill_lights(scene, cam_az, shot='wave', rob=None):
    """Cool sky fill from the side opposite the sun and a warm bounce
    from below, so the rock underside never reads grey.  In the hero the
    fill is softer (the rock keeps a clear dark side) and a small warm
    key light puts light on the robot."""
    hero = shot == 'hero'
    a = cam_az + (0.6 if hero else 2.4)
    fill_data = bpy.data.lights.new("SkyFill", 'AREA')
    fill_data.energy = 300.0 if hero else 90.0
    fill_data.size = 14.0
    fill_data.color = (0.68, 0.80, 1.0)
    fill = bpy.data.objects.new("SkyFill", fill_data)
    scene.collection.objects.link(fill)
    fill.location = (16.0 * math.cos(a), 16.0 * math.sin(a), 9.0)
    d = Vector((0.0, 0.0, -1.0)) - fill.location
    fill.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    bounce_data = bpy.data.lights.new("Bounce", 'AREA')
    bounce_data.energy = 1500.0 if hero else 250.0
    bounce_data.size = 22.0
    bounce_data.color = (1.0, 0.88, 0.74)
    bounce = bpy.data.objects.new("Bounce", bounce_data)
    scene.collection.objects.link(bounce)
    bounce.location = (0.0, 0.0, -13.0)
    bounce.rotation_euler = (math.pi, 0.0, 0.0)
    if hero:
        # a warm rim from behind the island: the silhouette edges of the
        # rock glow against the sky
        rim_data = bpy.data.lights.new("Rim", 'AREA')
        rim_data.energy = 3000.0
        rim_data.size = 9.0
        rim_data.color = (1.0, 0.72, 0.45)
        rim = bpy.data.objects.new("Rim", rim_data)
        scene.collection.objects.link(rim)
        ra = cam_az + math.pi
        rim.location = (14.0 * math.cos(ra), 14.0 * math.sin(ra), 4.0)
        d = Vector((0.0, 0.0, -1.0)) - rim.location
        rim.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    if rob is not None:
        key_data = bpy.data.lights.new("RobotKey", 'AREA')
        key_data.energy = 70.0
        key_data.size = 1.8
        key_data.color = (1.0, 0.88, 0.72)
        key = bpy.data.objects.new("RobotKey", key_data)
        scene.collection.objects.link(key)
        ka = cam_az - 0.5
        key.location = (rob[0] + 2.6 * math.cos(ka),
                        rob[1] + 2.6 * math.sin(ka), 2.6)
        d = Vector((rob[0], rob[1], 0.9)) - key.location
        key.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


# flat colours of the far islands, mixed towards the haze by distance so
# they read paler the further away they are
_FAR_COLORS = ((0.44, 0.385, 0.315),   # rock
               (0.160, 0.340, 0.090),  # grass
               (0.300, 0.215, 0.140),  # bark
               (0.090, 0.240, 0.060))  # leaves
_FAR_HAZE = (0.87, 0.79, 0.72)


def _pale_mat(name, color, pale):
    """A flat material of ``color`` mixed ``pale`` towards the haze."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = tuple(
        c * (1.0 - pale) + h * pale for c, h in zip(color, _FAR_HAZE)) + (1.0,)
    bsdf.inputs['Roughness'].default_value = 0.9
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _far_islands(scene, cam_az, seed):
    """A few small floating islands far below and behind the main one:
    rock, a grass cap and a conifer or two, paler the further away."""
    for m in list(bpy.data.materials):
        if m.name.startswith("FarMat_"):
            bpy.data.materials.remove(m)
    rng = random.Random(seed * 7717 + 5)
    back = cam_az + math.pi
    objs = []
    for i in range(5):
        a = back + rng.uniform(-1.1, 1.1)
        dist = rng.uniform(30.0, 52.0)
        z = rng.uniform(-22.0, -10.0)
        r = rng.uniform(1.6, 3.2)
        pale = min(0.8, max(0.2, 0.2 + (dist - 30.0) / 45.0))
        mats = [_pale_mat(f"FarMat_{seed}_{i}_{s}", c, pale)
                for s, c in enumerate(_FAR_COLORS)]
        bm = bmesh.new()
        try:
            n0 = len(bm.faces)
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
            for v in bm.verts:
                v.co *= 1.0 + rng.uniform(-0.30, 0.30)
                v.co.z *= 0.72
                if v.co.z > 0.0:
                    v.co.z *= 0.38
            for f in bm.faces:
                f.material_index = 0
            n0 = len(bm.faces)
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=12,
                                        radius1=0.92, radius2=0.70,
                                        depth=0.25)
            bmesh.ops.translate(bm, verts=ret['verts'], vec=(0.0, 0.0, 0.30))
            for f in bm.faces[n0:]:
                f.material_index = 1
            n_trees = rng.randint(1, 2)
            for t in range(n_trees):
                ta = rng.uniform(0.0, 2.0 * math.pi)
                tr = rng.uniform(0.0, 0.45)
                tx, ty = tr * math.cos(ta), tr * math.sin(ta)
                n0 = len(bm.faces)
                ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8,
                                            radius1=0.05, radius2=0.04,
                                            depth=0.35)
                bmesh.ops.translate(bm, verts=ret['verts'],
                                    vec=(tx, ty, 0.55))
                for f in bm.faces[n0:]:
                    f.material_index = 2
                n0 = len(bm.faces)
                ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=9,
                                            radius1=0.34, radius2=0.0,
                                            depth=0.95)
                bmesh.ops.translate(bm, verts=ret['verts'],
                                    vec=(tx, ty, 1.05))
                for f in bm.faces[n0:]:
                    f.material_index = 3
        finally:
            me = bpy.data.meshes.new(f"FarIsland_{i}_mesh")
            bm.to_mesh(me)
            bm.free()
        ob = bpy.data.objects.new(f"FarIsland_{i}", me)
        scene.collection.objects.link(ob)
        for m in mats:
            me.materials.append(m)
        ob.scale = (r, r, r)
        ob.location = (dist * math.cos(a), dist * math.sin(a), z)
        objs.append(ob)
    return objs


# --------------------------------------------------------------------------
# the three shots
# --------------------------------------------------------------------------
def _new_camera(scene, lens):
    data = bpy.data.cameras.new("Camera")
    data.lens = lens
    cam = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def _robot_theta(cam_xy, rob_xy):
    """Z rotation that turns the robot (rest: facing -Y) to face the
    point ``cam_xy`` from ``rob_xy``."""
    fx = cam_xy[0] - rob_xy[0]
    fy = cam_xy[1] - rob_xy[1]
    return math.atan2(fx, -fy)


def _hero_spots(scene, dg, isl, pl, rng, n=12):
    """Up to ``n`` clear standing spots on the ground for the robot,
    found by ray casts and distance checks against the scene."""
    spots = []
    for _ in range(260):
        if len(spots) >= n:
            break
        a = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(0.8, 3.4)
        x, y = r * math.cos(a), r * math.sin(a)
        if not _spot_clear(scene, dg, isl, pl, x, y):
            continue
        spots.append((x, y))
    return spots


def _geo_vis(scene, dg, cam_loc, spot, g):
    """Share of the robot's body as the camera sees it from far away:
    six rays to points around the body, blocked by trees, stones, water,
    house or the island itself."""
    vis = 0
    tot = 0
    for hz in (0.35, 0.9, 1.5):
        for lat in (-0.22, 0.22):
            tot += 1
            p = Vector((spot[0] + lat, spot[1], g + hz))
            d = p - cam_loc
            L = d.length
            hit, loc, _n, _i, o, _m = scene.ray_cast(
                dg, cam_loc, d / L, distance=L + 0.4)
            if hit and o is not None:
                nm = o.original.name
                if nm in _FORBIDDEN or (nm == 'Island' and
                                        (loc - cam_loc).length < L - 0.25):
                    continue
            vis += 1
    return vis / tot


def _blocked(scene, dg, cam_loc, p):
    """True when something stands between the camera and the point ``p``."""
    d = p - cam_loc
    L = d.length
    hit, loc, _n, _i, o, _m = scene.ray_cast(
        dg, cam_loc, d / L, distance=L + 0.3)
    if hit and o is not None:
        nm = o.original.name
        return nm in _FORBIDDEN or (nm == 'Island' and
                                    (loc - cam_loc).length < L - 0.25)
    return False


def _house_share(scene, dg, cam_loc, fpts, facing):
    """Share of the house front face points the camera sees.  A point is
    visible when nothing but the house stands in front of it: a hit on the
    house counts when its normal faces the camera or the hit lands at the
    sample point, a hit on the back wall (normal away) or on a tree, a
    stone or the robot does not."""
    vis = 0
    for p in fpts:
        d = p - cam_loc
        L = d.length
        hit, loc, nrm, _i, o, _m = scene.ray_cast(
            dg, cam_loc, d / L, distance=L + 0.5)
        if hit and o is not None:
            if (o.original.name in ('House', 'HouseGlow') and
                    (nrm.dot(facing) > 0.3 or
                     (loc - p).length < 0.15)):
                vis += 1
        else:
            vis += 1
    return vis / len(fpts)


def _hero(scene, seed, isl, pl, hs, rb, rg, acts):
    """The wide picture: the camera direction is chosen by calculation
    around the whole island (every azimuth, three heights), scored on the
    house front, the robot, the pond, the waterfall and the spread of the
    trees; the robot then stands on the freest spot the camera sees."""
    mesh = rb['mesh']
    wat = isl['water']
    wz = min(v.co.z for v in wat.data.vertices)
    fall = [v.co for v in wat.data.vertices if v.co.z < wz + 0.2]
    n_f = len(fall)
    fall_c = Vector((sum(v.x for v in fall) / n_f,
                     sum(v.y for v in fall) / n_f, wz + 1.2))
    pond = isl['pond']
    pond_pt = Vector((pond['center'][0], pond['center'][1],
                      pond['level'] + 0.05))
    sil = np.concatenate([_obj_pts(isl['terrain'], 23), _obj_pts(wat, 3)])
    allp = np.concatenate([sil, _obj_pts(pl['trees'], 37),
                           _obj_pts(hs['house'], 17),
                           _obj_pts(isl['rocks'], 11)])
    fpts = front_points(hs)
    door = Vector(hs['door'])
    facing = Vector((hs['facing'][0], hs['facing'][1], 0.0))
    dg = bpy.context.evaluated_depsgraph_get()
    rng = random.Random(seed * 97 + 3)
    spots = _hero_spots(scene, dg, isl, pl, rng)
    if not spots:
        raise RuntimeError("no clear meadow spot for the hero robot")
    opens = []
    for (x, y) in spots:
        m = 9.9
        for (tx, ty, trf) in pl['tree_spots']:
            m = min(m, math.hypot(x - tx, y - ty) - trf)
        m = min(m, math.hypot(x - isl['house_site'][0],
                              y - isl['house_site'][1]) - 2.6)
        opens.append(min(m, 3.0) / 3.0)
    tree_arr = np.array([[tx, ty, isl['height'](tx, ty) + 1.5]
                         for (tx, ty, _r) in pl['tree_spots']])
    pond_arr = np.array([[pond_pt.x, pond_pt.y, pond_pt.z]])
    door_arr = np.array([[door.x, door.y, door.z]])
    fall_arr = np.array([[fall_c.x, fall_c.y, fall_c.z]])
    lens = _LENS['hero']
    target = np.array([0.0, 0.0, -1.0])

    def candidate(az, el):
        dirv = np.array([math.cos(el) * math.cos(az),
                         math.cos(el) * math.sin(az), math.sin(el)])
        pos, aim, d, ok = _fit_cam(allp, sil, target, dirv, lens)
        if pos[2] < 0.9:
            return -10.0, (az, el, d, 0)   # the camera must stay low-ish
        basis = _np_basis(aim - pos)
        locv = Vector((float(pos[0]), float(pos[1]), float(pos[2])))
        h_share = _house_share(scene, dg, locv, fpts, facing)
        pu, pv = _np_proj(pond_arr, pos, basis, lens)
        fu, fv = _np_proj(fall_arr, pos, basis, lens)
        pond_ok = (0.03 < pu[0] < 0.97 and 0.03 < pv[0] < 0.97 and
                   not _blocked(scene, dg, locv, pond_pt))
        fall_ok = (0.03 < fu[0] < 0.97 and 0.03 < fv[0] < 0.97 and
                   not _blocked(scene, dg, locv, fall_c))
        tu, _tv = _np_proj(tree_arr, pos, basis, lens)
        bins = len({int(min(4, max(0, u * 5.0))) for u in tu}) / 5.0
        spot_u = _np_proj(
            np.array([[sp[0], sp[1], 1.0] for sp in spots]),
            pos, basis, lens)[0]
        # a spot whose picture column holds a tree trunk or the house door
        # hides the robot or the door
        du = _np_proj(door_arr, pos, basis, lens)[0][0]
        near_tree = [bool(min(abs(u - t) for t in tu) < 0.045)
                     for u in spot_u]
        pens = [0.6 * near_tree[k] +
                (1.0 if abs(spot_u[k] - du) < 0.05 else 0.0)
                for k in range(len(spots))]
        # the robot spot this camera sees best: free space around it and
        # nothing important in its picture column
        best_k, best_sc = 0, -1.0
        for k, sp in enumerate(spots):
            g = isl['height'](sp[0], sp[1])
            sc = _geo_vis(scene, dg, locv, sp, g) + 0.25 * opens[k] \
                - pens[k]
            if sc > best_sc:
                best_sc, best_k = sc, k
        robot_vis = best_sc + pens[best_k] - 0.25 * opens[best_k]
        pen = 0.25 * sum(1.0 for u in tu if abs(u - spot_u[best_k]) < 0.06)
        spread = max(0.0, bins - pen)
        score = (2.5 * h_share + 2.0 * robot_vis + 0.8 * pond_ok +
                 0.8 * fall_ok + 1.0 * spread
                 + 0.15 * (el - math.radians(5.0)) / math.radians(12.0))
        # the house front must stay above its 80 percent floor: a deficit
        # there outweighs every other point
        score -= 4.0 * max(0.0, 0.80 - h_share)
        if not ok:
            score -= 5.0
        return score, (az, el, d, best_k)

    n_az = 24
    best = None
    for i in range(n_az):
        az = 2.0 * math.pi * i / n_az
        for el in (math.radians(5.0), math.radians(8.0),
                   math.radians(12.0), math.radians(17.0)):
            sc, cand = candidate(az, el)
            if best is None or sc > best[0]:
                best = (sc, cand)
    step = 2.0 * math.pi / n_az
    for daz in [x * step for x in (-0.5, -0.25, 0.25, 0.5)]:
        sc, cand = candidate(best[1][0] + daz, best[1][1])
        if sc > best[0]:
            best = (sc, cand)
    for de in (-0.05, 0.05):
        el = min(max(best[1][1] + de, math.radians(5.0)),
                 math.radians(25.0))
        sc, cand = candidate(best[1][0], el)
        if sc > best[0]:
            best = (sc, cand)
    _sc, (az, el, _d, sp_k) = best
    # the real camera at the found geometry
    cam = _new_camera(scene, lens)
    dirv = np.array([math.cos(el) * math.cos(az),
                     math.cos(el) * math.sin(az), math.sin(el)])
    pos, aim, _d2, _ok = _fit_cam(allp, sil, target, dirv, lens)
    _set_cam(cam, Vector((float(pos[0]), float(pos[1]), float(pos[2]))),
             Vector((float(aim[0]), float(aim[1]), float(aim[2]))))
    cam_loc = cam.matrix_world.translation
    # the robot on the freest spot the camera sees, waving or standing:
    # checked with the real mesh so the visible share is exact
    fb = _np_basis(np.asarray(aim) - np.asarray(pos))
    tu2, _tv2 = _np_proj(tree_arr, pos, fb, lens)
    su2 = _np_proj(np.array([[sp[0], sp[1], 1.0] for sp in spots]),
                   pos, fb, lens)[0]
    du2 = _np_proj(door_arr, pos, fb, lens)[0][0]
    order = []
    for k, sp in enumerate(spots):
        g = isl['height'](sp[0], sp[1])
        pen = 0.6 * (len(tu2) > 0 and
                     min(abs(su2[k] - t) for t in tu2) < 0.045) \
            + (1.0 if abs(su2[k] - du2) < 0.05 else 0.0)
        order.append((-(_geo_vis(scene, dg, cam_loc, sp, g)
                        + 0.25 * opens[k] - pen), sp))
    ranked = [sp for _s, sp in sorted(order)]
    _assign_action(scene, rg, acts['Idle'], 61)
    spot = spots[sp_k]
    for sp in ranked:
        g = isl['height'](sp[0], sp[1])
        theta = _robot_theta((cam_loc.x, cam_loc.y), sp)
        _place_robot(scene, rg, mesh, sp[0], sp[1], g, theta)
        dg = bpy.context.evaluated_depsgraph_get()
        share = _visible_share(scene, dg, cam_loc,
                               _robot_world_pts(mesh, 3), mesh)
        if share >= 0.96:
            spot = sp
            break
    g = isl['height'](spot[0], spot[1])
    theta = _robot_theta((cam_loc.x, cam_loc.y), spot)
    _place_robot(scene, rg, mesh, spot[0], spot[1], g, theta)
    return cam, az, spot


def _wave_shot(scene, seed, isl, pl, hs, rb, rg, acts):
    mesh = rb['mesh']
    hx, hy, hz = isl['house_site']
    L = math.hypot(hx, hy)
    ux, uy = hx / L, hy / L
    # the clearest wave moment: the frame where the left hand is highest
    _assign_action(scene, rg, acts['Wave'], 40)
    best_f, best_z = 40, -9.0
    for f in range(20, 88, 2):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        z = rg.pose.bones['hand.L'].matrix.translation.z
        if z > best_z:
            best_z, best_f = z, f
    scene.frame_set(best_f)
    rng = random.Random(seed * 131 + 11)
    dg = bpy.context.evaluated_depsgraph_get()
    cam = _new_camera(scene, _LENS['wave'])
    best = None
    for _ in range(6):
        # a spot on the meadow between the origin and the house side
        r = rng.uniform(1.1, 2.2)
        lat = rng.uniform(-0.8, 0.8)
        rx = -ux * r - uy * lat * 0.6
        ry = -uy * r + ux * lat * 0.6
        if math.hypot(rx, ry) > 2.3:
            continue
        if not _spot_clear(scene, dg, isl, pl, rx, ry):
            continue
        for j in (-0.45, -0.12, 0.20, 0.52):
            # camera behind the robot, looking towards the house
            a_view = math.atan2(hy - ry, hx - rx)
            a_cam = a_view + math.pi + j
            dirv = Vector((math.cos(a_cam), math.sin(a_cam), 0.0))
            g = isl['height'](rx, ry)
            aim = Vector((rx, ry, g + 1.0))
            theta = _robot_theta((rx + dirv.x * 6.0, ry + dirv.y * 6.0),
                                 (rx, ry))
            _place_robot(scene, rg, mesh, rx, ry, g, theta)
            pts = _robot_world_pts(mesh, stride=3)
            corners = _aabb_corners(pts)
            d = _fit_dist(scene, cam, pts, aim, dirv, _FILL_WAVE, 'v')
            dirv2 = Vector((dirv.x, dirv.y,
                            (_WAVE_Z - aim.z) / max(d, 1.0))).normalized()
            _center_camera(scene, cam, corners,
                           Vector((rx, ry, g + 0.95)), dirv2, d)
            loc = cam.matrix_world.translation
            if not _cam_clear(scene, dg, isl, loc):
                continue
            share = _visible_share(scene, dg, loc, pts, mesh)
            umin, umax, vmin, vmax = _extent(scene, cam, corners)
            inside = (umin > 0.01 and umax < 0.99 and
                      vmin > 0.01 and vmax < 0.99)
            if share < _MIN_VIS or not inside:
                continue
            score = share - 0.3 * abs(d - 6.0) / 6.0
            if best is None or score > best[0]:
                best = (score, cam.matrix_world.copy(), rx, ry, g,
                        theta, a_cam)
    if best is None:
        raise RuntimeError("no clear wave camera found")
    _score, mat, rx, ry, g, theta, a_cam = best
    _place_robot(scene, rg, mesh, rx, ry, g, theta)
    cam.matrix_world = mat
    bpy.context.view_layer.update()
    # depth of field: focus on the robot, light
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = \
        (cam.matrix_world.translation -
         Vector((rx, ry, g + 1.0))).length
    cam.data.dof.aperture_fstop = _DOF_FSTOP
    return cam, a_cam


def _walk_shot(scene, seed, isl, pl, hs, rb, rg, acts):
    mesh = rb['mesh']
    hx, hy, hz = isl['house_site']
    # the middle of a step: the frame where the swing foot is highest
    _assign_action(scene, rg, acts['Walk'], 10)
    idx = _foot_indices(mesh)
    best = None
    for f in range(4, 28):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        em = mesh.evaluated_get(dg)
        zs = [em.data.vertices[i].co.z for i in idx]
        lo, hi = min(zs), max(zs)
        if lo < -0.004:
            continue
        if best is None or hi > best[0]:
            best = (hi, f)
    if best is None:
        raise RuntimeError("no walk frame found")
    _, best_f = best
    scene.frame_set(best_f)
    # a spot on the way between the meadow and the house
    dg = bpy.context.evaluated_depsgraph_get()
    spot = None
    for t in (0.40, 0.34, 0.46, 0.30, 0.50, 0.38, 0.43):
        x, y = hx * t, hy * t
        if math.hypot(x, y) > 2.9:
            continue
        if not _spot_clear(scene, dg, isl, pl, x, y):
            continue
        spot = (x, y)
        break
    if spot is None:
        raise RuntimeError("no clear spot on the way to the house")
    # the robot walks along the path towards the house; the rest pose
    # faces -Y, so facing (wdx, wdy) needs a turn of w_ang + pi/2
    wdx, wdy = hx - spot[0], hy - spot[1]
    wl = math.hypot(wdx, wdy)
    wdx, wdy = wdx / wl, wdy / wl
    w_ang = math.atan2(wdy, wdx)
    theta = w_ang + math.pi / 2.0
    g = isl['height'](spot[0], spot[1])
    rng = random.Random(seed * 553 + 17)
    cam = _new_camera(scene, _LENS['walk'])
    best = None
    cands = []
    for sgn in (1.0, -1.0):
        for j in (-0.6, -0.3, 0.0, 0.3, 0.6):
            cands.append(w_ang + sgn * math.pi / 2.0 + j +
                         rng.uniform(-0.08, 0.08))
    for a_cam in cands:
        dirv = Vector((math.cos(a_cam), math.sin(a_cam), 0.0))
        aim = Vector((spot[0], spot[1], g + 0.9))
        _place_robot(scene, rg, mesh, spot[0], spot[1], g, theta)
        pts = _robot_world_pts(mesh, stride=3)
        corners = _aabb_corners(pts)
        d = _fit_dist(scene, cam, pts, aim, dirv, _FILL_WALK, 'v')
        dirv2 = Vector((dirv.x, dirv.y,
                        (_WALK_Z - aim.z) / max(d, 1.0))).normalized()
        _center_camera(scene, cam, corners, aim, dirv2, d)
        loc = cam.matrix_world.translation
        if not _cam_clear(scene, dg, isl, loc):
            continue
        share = _visible_share(scene, dg, loc, pts, mesh)
        umin, umax, vmin, vmax = _extent(scene, cam, corners)
        inside = (umin > 0.01 and umax < 0.99 and
                  vmin > 0.01 and vmax < 0.99)
        if share < _MIN_VIS or not inside:
            continue
        score = share - 0.3 * abs(d - 5.5) / 5.5
        if best is None or score > best[0]:
            best = (score, cam.matrix_world.copy(), a_cam)
    if best is None:
        raise RuntimeError("no clear walk camera found")
    _score, mat, a_cam = best
    cam.matrix_world = mat
    bpy.context.view_layer.update()
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = \
        (cam.matrix_world.translation -
         Vector((spot[0], spot[1], g + 0.9))).length
    cam.data.dof.aperture_fstop = _DOF_FSTOP
    return cam, a_cam


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
def build_scene(seed=0, shot='hero', quality='draft'):
    """Build one complete scene; see the module docstring."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if shot not in SHOTS:
        raise ValueError(f"shot must be one of {SHOTS}, got {shot!r}")
    if quality not in ('draft', 'final'):
        raise ValueError(f"quality must be 'draft' or 'final', "
                         f"got {quality!r}")
    scene = bpy.context.scene
    _clear_scene()
    _render_settings(scene, quality)
    isl = island.build_island(seed)
    pl = plants.build_plants(isl, seed)
    hs = house.build_house(isl, seed)
    geo.shade_smooth(isl['terrain'], 18.0)
    geo.shade_smooth(isl['rocks'], 24.0)
    geo.shade_smooth(isl['water'], 50.0)
    rb = robot.build_robot(seed)
    rg = rig.build_rig(rb)
    acts = anim.make_actions(rg, rb['mesh'])
    bpy.context.view_layer.update()
    rob = None
    if shot == 'hero':
        cam, cam_az, rob = _hero(scene, seed, isl, pl, hs, rb, rg, acts)
    elif shot == 'wave':
        cam, cam_az = _wave_shot(scene, seed, isl, pl, hs, rb, rg, acts)
    else:
        cam, cam_az = _walk_shot(scene, seed, isl, pl, hs, rb, rg, acts)
    far = _far_islands(scene, cam_az, seed) if shot == 'hero' else []
    world = _make_world(seed)
    scene.world = world
    sun_az = cam_az + (_SUN_AZ_HERO if shot == 'hero' else
                       (0.8 if shot != 'walk' else -0.85))
    sky = _sky_dome(scene, hero=(shot == 'hero'), sun_az=sun_az)
    sun = _make_sun(scene, sun_az)
    _fill_lights(scene, cam_az, shot=shot, rob=rob)
    return {'island': isl, 'plants': pl, 'house': hs, 'rig': rg,
            'robot': rb, 'camera': cam, 'sun': sun, 'shot': shot,
            'seed': seed, 'actions': acts, 'world': world, 'sky': sky,
            'frame': scene.frame_current, 'far': far}