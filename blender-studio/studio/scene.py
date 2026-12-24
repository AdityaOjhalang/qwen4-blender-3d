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
            recognisable, the complete island inside the picture and
            filling 60 to 90 percent of its width.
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
from mathutils import Matrix, Vector

from bpy_extras.object_utils import world_to_camera_view

from . import anim, geo, house, island, nature_mats, plants, robot, rig

__all__ = ["build_scene", "SHOTS"]

SHOTS = ("hero", "wave", "walk")

# ---- framing targets (shares of the picture) ----------------------------
_FILL_HERO = 0.75          # island width as a share of the picture width
_FILL_WAVE = 0.57          # robot height share (allowed 0.45 .. 0.70)
_FILL_WALK = 0.55          # robot height share (allowed 0.40 .. 0.70)
_MIN_VIS = 0.95            # minimum share of the robot visible

# ---- camera and light geometry ------------------------------------------
_SUN_EL = math.radians(16.0)     # late golden sun: long soft shadows
_HERO_EL = math.radians(12.0)    # hero camera slightly above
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


def _sky_dome(scene):
    """The visible sky: a huge dome around the whole scene whose node
    material paints a colour gradient over the height on the dome, soft
    noise clouds above the horizon and a warm horizon haze for depth.
    The dome sees camera rays only, so it never blocks the sun and adds
    no light of its own."""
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
    zmask.inputs['From Min'].default_value = 0.53
    zmask.inputs['From Max'].default_value = 0.60
    zmask.clamp = True
    nt.links.new(sep.outputs['Z'], zmask.inputs['Value'])
    cmul = nt.nodes.new('ShaderNodeMath')
    cmul.location = (0, -300)
    cmul.operation = 'MULTIPLY'
    nt.links.new(cmask.outputs['Result'], cmul.inputs[0])
    nt.links.new(zmask.outputs['Result'], cmul.inputs[1])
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


def _fill_lights(scene, cam_az):
    """Cool sky fill from the side opposite the sun and a warm bounce
    from below, so the rock underside never reads grey."""
    a = cam_az + 2.4
    fill_data = bpy.data.lights.new("SkyFill", 'AREA')
    fill_data.energy = 90.0
    fill_data.size = 14.0
    fill_data.color = (0.68, 0.80, 1.0)
    fill = bpy.data.objects.new("SkyFill", fill_data)
    scene.collection.objects.link(fill)
    fill.location = (16.0 * math.cos(a), 16.0 * math.sin(a), 9.0)
    d = Vector((0.0, 0.0, -1.0)) - fill.location
    fill.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    bounce_data = bpy.data.lights.new("Bounce", 'AREA')
    bounce_data.energy = 250.0
    bounce_data.size = 22.0
    bounce_data.color = (1.0, 0.88, 0.74)
    bounce = bpy.data.objects.new("Bounce", bounce_data)
    scene.collection.objects.link(bounce)
    bounce.location = (0.0, 0.0, -13.0)
    bounce.rotation_euler = (math.pi, 0.0, 0.0)


def _far_islands(scene, cam_az, seed):
    """A few small rock islands far below and behind the main one, so the
    hero picture does not hang in an empty grey room."""
    rng = random.Random(seed * 7717 + 5)
    mat = nature_mats.make('rock', seed=seed)
    back = cam_az + math.pi
    objs = []
    for i in range(4):
        a = back + (1.0 if rng.random() < 0.5 else -1.0) \
            * rng.uniform(0.5, 1.0)
        dist = rng.uniform(28.0, 45.0)
        z = rng.uniform(-20.0, -12.0)
        r = rng.uniform(1.4, 3.0)
        bm = bmesh.new()
        try:
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
            for v in bm.verts:
                v.co *= 1.0 + rng.uniform(-0.30, 0.30)
                v.co.z *= 0.72
                if v.co.z > 0.0:
                    v.co.z *= 0.38
        finally:
            me = bpy.data.meshes.new(f"FarIsland_{i}_mesh")
            bm.to_mesh(me)
            bm.free()
        ob = bpy.data.objects.new(f"FarIsland_{i}", me)
        scene.collection.objects.link(ob)
        me.materials.append(mat)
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


def _hero(scene, seed, isl, pl, hs, rb, rg, acts):
    mesh = rb['mesh']
    # camera azimuth: from the waterfall side, so the fall reads
    wat = isl['water']
    wz = min(v.co.z for v in wat.data.vertices)
    fall = [v.co for v in wat.data.vertices if v.co.z < wz + 0.2]
    fx = sum(v.x for v in fall) / len(fall)
    fy = sum(v.y for v in fall) / len(fall)
    cam_az = math.atan2(fy, fx) + 0.8
    rng = random.Random(seed * 97 + 3)
    dg = bpy.context.evaluated_depsgraph_get()
    cam = _new_camera(scene, _LENS['hero'])
    # frame the whole island: the real silhouette of terrain and water,
    # sampled so the fit follows the shape and not the empty box corners
    tv = list(isl['terrain'].data.vertices)
    pts = [isl['terrain'].matrix_world @ v.co for v in tv[::23]]
    wv = list(isl['water'].data.vertices)
    pts += [isl['water'].matrix_world @ v.co for v in wv[::3]]
    # the trees and the house stand above the terrain: keep them in the
    # picture too, or they would be cut off at the top
    pv = list(pl['trees'].data.vertices)
    pts += [pl['trees'].matrix_world @ v.co for v in pv[::37]]
    hv = list(hs['house'].data.vertices)
    pts += [hs['house'].matrix_world @ v.co for v in hv[::17]]
    el = _HERO_EL
    dirv = Vector((math.cos(el) * math.cos(cam_az),
                   math.cos(el) * math.sin(cam_az), math.sin(el)))
    target = Vector((0.0, 0.0, -2.6))
    d = _fit_dist(scene, cam, pts, target, dirv, _FILL_HERO, 'u')
    target = _center_camera(scene, cam, pts, target, dirv, d)
    cam_loc = cam.matrix_world.translation
    # the robot: relaxed on the meadow side facing the camera, on a spot
    # whose view from the camera is not blocked by trees or stones
    spot = None
    for k in range(80):
        a = cam_az + rng.uniform(-1.0, 1.0)
        r = rng.uniform(0.9, 2.2)
        x, y = r * math.cos(a), r * math.sin(a)
        if not _spot_clear(scene, dg, isl, pl, x, y):
            continue
        g0 = isl['height'](x, y)
        blocked = False
        for hz in (1.55, 1.0, 0.35):
            tgt = Vector((x, y, g0 + hz))
            dv = tgt - cam_loc
            hit, _l, _n, _i, o, _m = scene.ray_cast(
                dg, cam_loc, dv.normalized(), distance=dv.length + 0.3)
            if hit and o is not None and o.original.name in _FORBIDDEN:
                blocked = True
                break
        if not blocked:
            spot = (x, y)
            break
    if spot is None:
        raise RuntimeError("no clear meadow spot for the hero robot")
    g = isl['height'](spot[0], spot[1])
    _assign_action(scene, rg, acts['Idle'], 61)
    theta = _robot_theta((cam_loc.x, cam_loc.y), spot)
    _place_robot(scene, rg, mesh, spot[0], spot[1], g, theta)
    return cam, cam_az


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
    if shot == 'hero':
        cam, cam_az = _hero(scene, seed, isl, pl, hs, rb, rg, acts)
    elif shot == 'wave':
        cam, cam_az = _wave_shot(scene, seed, isl, pl, hs, rb, rg, acts)
    else:
        cam, cam_az = _walk_shot(scene, seed, isl, pl, hs, rb, rg, acts)
    far = _far_islands(scene, cam_az, seed) if shot == 'hero' else []
    world = _make_world(seed)
    scene.world = world
    sky = _sky_dome(scene)
    sun = _make_sun(scene, cam_az + (0.8 if shot != 'walk' else -0.85))
    _fill_lights(scene, cam_az)
    return {'island': isl, 'plants': pl, 'house': hs, 'rig': rg,
            'robot': rb, 'camera': cam, 'sun': sun, 'shot': shot,
            'seed': seed, 'actions': acts, 'world': world, 'sky': sky,
            'frame': scene.frame_current, 'far': far}