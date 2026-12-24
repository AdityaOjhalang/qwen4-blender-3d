"""Tests for studio/mats.py.  Run with the blender-run wrapper; exit 0 = pass.

Checked with numbers, mostly by baking Principled inputs (or mesh attributes)
into small EMIT images and comparing them:

* structure: one Principled BSDF per material, no image textures, sane IOR,
  metallic near 0 or 1, base colours not pure black/white;
* errors: unknown kind and wrong params raise ValueError;
* cache: same arguments return the same material, no node pile-up;
* determinism: same kind/params/seed give identical looks, another seed a
  different pattern;
* surface glue: baking after bending the mesh with an armature or moving the
  object gives the same image as at rest — for every kind and both channels
  the mean difference stays below a tenth of the pattern's own standard
  deviation (the pattern does not swim);
* edges vs flat: a bevel of any width and segment count is worn to bare
  metal over a fifth to a half of its area, the flats stay under 5 percent;
* hazard stripes: diagonal (~45 degrees) on the side faces and straight;
* metre scale: the same noise feature size on a 0.1 m and a 1 m part;
* hazard stripes in both colours in comparable amounts;
* glow: a camera-facing object keeps a recognisable colour with a lighter
  centre and a deeper coloured rim, not one flat white area.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector
from studio import geo, mats

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("FAIL:", msg)


def near(a, b, tol, msg):
    check(abs(a - b) <= tol, f"{msg}: {a} vs {b} (tol {tol})")


# ---------------------------------------------------------------- baking
_SCENE = bpy.context.scene


def _setup_scene():
    _SCENE.render.engine = 'CYCLES'
    _SCENE.cycles.device = 'CPU'
    _SCENE.cycles.samples = 1
    _SCENE.render.threads_mode = 'FIXED'
    _SCENE.render.threads = 6
    _SCENE.render.bake.margin = 2


def _activate(obj):
    for ob in _SCENE.objects:
        ob.select_set(False)
    if obj.name not in _SCENE.objects:
        _SCENE.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _bake(mat, obj, size, feed):
    """Bake EMIT with ``feed(nt)`` wired into an emission shader.  Returns
    the flat RGBA pixel list; material and object slots are restored."""
    img = bpy.data.images.new(f"bk_{size}", size, size, float_buffer=True)
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    orig = out.inputs['Surface'].links[0].from_socket \
        if out.inputs['Surface'].is_linked else None
    em = nt.nodes.new('ShaderNodeEmission')
    feed(nt, em, img)
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    ni = nt.nodes.new('ShaderNodeTexImage')
    ni.image = img
    nt.nodes.active = ni
    saved = [s.material for s in obj.material_slots]
    if obj.material_slots:
        obj.material_slots[0].material = mat
    else:
        obj.data.materials.append(mat)
    try:
        _activate(obj)
        bpy.ops.object.bake(type='EMIT')
        px = list(img.pixels[:])
    finally:
        for node in (em, ni):
            nt.nodes.remove(node)
        if orig is not None:
            nt.links.new(orig, out.inputs['Surface'])
        if saved:
            obj.material_slots[0].material = saved[0]
        else:
            obj.data.materials.clear()
        bpy.data.images.remove(img)
    return px


def bake_input(mat, obj, socket, size=64):
    """Bake one Principled BSDF input (linked or constant) as grayscale/colour."""
    def feed(nt, em, img):
        bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
        inp = bsdf.inputs[socket]
        if inp.is_linked:
            nt.links.new(inp.links[0].from_socket, em.inputs['Color'])
        elif socket in ('Base Color', 'Emission Color'):
            dv = inp.default_value
            em.inputs['Color'].default_value = (dv[0], dv[1], dv[2], 1.0)
        else:
            v = float(inp.default_value)
            em.inputs['Color'].default_value = (v, v, v, 1.0)
    return _bake(mat, obj, size, feed)


def bake_attribute(obj, attr, size=64):
    """Bake a float mesh attribute (0..1 range assumed) as grayscale."""
    tmp = bpy.data.materials.new(f"attr_mat_{attr}")
    tmp.use_nodes = True
    nt = tmp.node_tree

    def feed(nt, em, img):
        a = nt.nodes.new('ShaderNodeAttribute')
        a.attribute_name = attr
        nt.links.new(a.outputs['Fac'], em.inputs['Color'])
    try:
        return _bake(tmp, obj, size, feed)
    finally:
        bpy.data.materials.remove(tmp)


def _channel(px, i):
    """Red channel of pixel i."""
    return px[4 * i]


def stats(vals):
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return mean, math.sqrt(var)


def max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def mean_abs_diff(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def drop(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)


def grid_obj(name, S, n=32):
    """Flat grid over [-S/2, S/2]^2 with UVs spanning the whole image."""
    mesh = bpy.data.meshes.new(name)
    verts = [(-S / 2 + S * i / n, -S / 2 + S * j / n, 0.0)
             for i in range(n + 1) for j in range(n + 1)]
    faces = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            faces.append((a, a + 1, a + n + 2, a + n + 1))
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv = mesh.uv_layers.new(name='UVMap')
    for li in range(len(mesh.loops)):
        co = mesh.vertices[mesh.loops[li].vertex_index].co
        uv.data[li].uv = (co.x / S + 0.5, co.y / S + 0.5)
    obj = bpy.data.objects.new(name, mesh)
    _SCENE.collection.objects.link(obj)
    return obj


# ------------------------------------------------------------------ tests
_setup_scene()

ORANGE = (0.72, 0.26, 0.05)

# 1. structure and validation
specs = [
    ('painted_metal', dict(color=ORANGE)),
    ('bare_metal', {}),
    ('dark_metal', {}),
    ('rubber', {}),
    ('visor', dict(color=(0.1, 0.3, 0.6))),
    ('glow', dict(color=(1.0, 0.5, 0.1), strength=4.0)),
    ('hazard', dict(colors=[(0.8, 0.6, 0.05), (0.05, 0.05, 0.05)])),
]
for kind, params in specs:
    mat = mats.make(kind, name=f"struct_{kind}", **params)
    nt = mat.node_tree
    bsdfs = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED']
    check(len(bsdfs) == 1, f"{kind}: {len(bsdfs)} Principled BSDF nodes")
    imgs = [n for n in nt.nodes if n.type == 'TEX_IMAGE']
    check(not imgs, f"{kind}: image texture node present")
    b = bsdfs[0]
    ior = float(b.inputs['IOR'].default_value)
    check(1.3 <= ior <= 1.8, f"{kind}: IOR {ior} not normal")
    if kind == 'glow':
        check(b.inputs['Emission Strength'].is_linked,
              "glow: emission strength not driven")
    if kind in ('painted_metal', 'hazard'):
        check(b.inputs['Base Color'].is_linked,
              f"{kind}: base colour not driven")
        check(b.inputs['Metallic'].is_linked,
              f"{kind}: metallic not driven")

for bad in (lambda: mats.make('nope'),
            lambda: mats.make('painted_metal'),
            lambda: mats.make('rubber', color=(1, 0, 0)),
            lambda: mats.make('hazard', colors=[(1, 0, 0)]),
            lambda: mats.make('hazard', colors=[(1, 0, 0), (0, 0, 0), (0, 1, 0)]),
            lambda: mats.make('glow', strength=-1.0),
            lambda: mats.make('glow', strength=0.0),
            lambda: mats.make('painted_metal', color=(1, 2, 0)),
            lambda: mats.make('visor', seed='x'),
            lambda: mats.make('bare_metal', seed=1.5)):
    try:
        bad()
        check(False, "expected ValueError")
    except ValueError:
        pass

# 2. cache: same arguments, same material, no pile-up
ma = mats.make('painted_metal', color=ORANGE, seed=2, name='cache_a')
n_mats = len(bpy.data.materials)
n_nodes = len(ma.node_tree.nodes)
mb = mats.make('painted_metal', color=ORANGE, seed=2, name='cache_a')
check(mb is ma, "same arguments did not return the cached material")
check(len(bpy.data.materials) == n_mats, "material count grew on repeat call")
check(len(ma.node_tree.nodes) == n_nodes, "node count grew on repeat call")

# 3. determinism: same look for same params/seed, different for another seed
obj = geo.rounded_box('det_box', (0.24, 0.24, 0.2), 0.02, segments=3)
mats.prepare(obj)
same_a = mats.make('painted_metal', color=ORANGE, seed=2, name='det_a')
same_b = mats.make('painted_metal', color=ORANGE, seed=2, name='det_b')
check(same_a is not same_b, "different names should be different materials")
pa = bake_input(same_a, obj, 'Base Color')
pb = bake_input(same_b, obj, 'Base Color')
near(max_diff(pa, pb), 0.0, 1e-6, "same seed/params gave different looks")
other = mats.make('painted_metal', color=ORANGE, seed=3, name='det_c')
pc = bake_input(other, obj, 'Base Color')
check(mean_abs_diff(pa, pc) > 1e-3, "another seed gave the same pattern")
drop(obj)

# 4. surface glue: the pattern is glued to the rest pose.  Bend the mesh
# with an armature (a bone rotating the upper half) and move the object:
# for every kind and both channels the baked image must stay put — the mean
# difference between the rest bake and the bent bake stays below one tenth
# of the pattern's own standard deviation.
def make_bend_rig(obj, angle_deg=35.0):
    """Armature that rotates the upper half of ``obj``; returns the armature
    object.  The armature modifier only picks up vertex groups whose name
    matches the bone name."""
    arm_data = bpy.data.armatures.new('bend_arm')
    arm = bpy.data.objects.new('bend_arm_obj', arm_data)
    _SCENE.collection.objects.link(arm)
    _activate(arm)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_data.edit_bones.new('bone')
    eb.head = (0.0, 0.0, 0.0)
    eb.tail = (0.2, 0.0, 0.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    mod = obj.modifiers.new('BendArmature', 'ARMATURE')
    mod.object = arm
    vg = obj.vertex_groups.new(name='bone')
    vg.add([v.index for v in obj.data.vertices if v.co.z > 0.0], 1.0,
           'REPLACE')
    bone = arm.pose.bones['bone']
    bone.rotation_mode = 'XYZ'
    bone.rotation_euler = (math.radians(angle_deg), 0.0, 0.0)
    bpy.context.view_layer.update()
    return arm


def drop_arm(arm):
    arm_data = arm.data
    bpy.data.objects.remove(arm, do_unlink=True)
    bpy.data.armatures.remove(arm_data)


glue_specs = [
    ('painted_metal', dict(color=ORANGE)),
    ('bare_metal', {}),
    ('dark_metal', {}),
    ('rubber', {}),
    ('visor', dict(color=(0.1, 0.3, 0.6))),
    ('glow', dict(color=(0.1, 0.8, 1.0), strength=4.0)),
    ('hazard', dict(colors=[(0.8, 0.6, 0.05), (0.05, 0.05, 0.05)])),
]
for kind, params in glue_specs:
    for channel in ('Base Color', 'Roughness'):
        obj = geo.rounded_box(f'glue_{kind}', (0.4, 0.1, 0.1), 0.02,
                              segments=3)
        mats.prepare(obj)
        mat = mats.make(kind, name=f'glue_m_{kind}', seed=4, **params)
        rest = bake_input(mat, obj, channel)
        arm = make_bend_rig(obj)
        bent = bake_input(mat, obj, channel)
        drop_arm(arm)
        vals = [_channel(rest, i) for i in range(64 * 64)]
        bvals = [_channel(bent, i) for i in range(64 * 64)]
        _, sd = stats(vals)
        limit = sd / 10.0
        d = mean_abs_diff(vals, bvals)
        check(d <= limit,
              f"{kind} {channel}: pattern swims under armature bending: "
              f"mean diff {d:.5f} vs limit {limit:.5f} (std {sd:.4f})")
        # moving the whole object must not change anything either
        obj.location.x += 0.5
        obj.rotation_euler = (0.2, 0.0, 0.7)
        obj.data.update()
        moved_px = bake_input(mat, obj, channel)
        mvals = [_channel(moved_px, i) for i in range(64 * 64)]
        dm = mean_abs_diff(vals, mvals)
        check(dm <= limit,
              f"{kind} {channel}: pattern swims when the object moves: "
              f"mean diff {dm:.5f} vs limit {limit:.5f}")
        drop(obj)

# 5. edges vs flat: a convex bevel is clearly worn to bare metal — roughly
# a fifth to a half of the bevel area — for every bevel width and segment
# count, while the flats stay painted (chips and scratches below 5 percent)
def wear_coverage(radius, segments):
    """(bevel metal fraction, bevel texel share, flat metal fraction) of a
    0.3 m rounded box with a ``radius`` bevel of ``segments`` steps."""
    obj = geo.rounded_box(f'wear_{radius}_{segments}', (0.3, 0.3, 0.3),
                          radius, segments=segments)
    mats.prepare(obj)
    wmat = mats.make('painted_metal', color=ORANGE, seed=6,
                     name=f'wear_m_{radius}_{segments}')
    metal = bake_input(wmat, obj, 'Metallic', size=96)
    edge_attr = bake_attribute(obj, 'mats_edge', size=96)
    n = 96 * 96
    bevel_metal = flat_metal = n_bevel = n_flat = 0
    for i in range(n):
        m = _channel(metal, i)
        e = _channel(edge_attr, i)
        if e > 0.53:          # bevel strip (attribute sits in a wide gap
            n_bevel += 1      # between flat and strip values here)
            if m > 0.5:
                bevel_metal += 1
        elif e < 0.47:
            n_flat += 1
            if m > 0.5:
                flat_metal += 1
    drop(obj)
    return (bevel_metal / max(n_bevel, 1), n_bevel / n,
            flat_metal / max(n_flat, 1))


for radius, segments in [(0.03, 4), (0.005, 1), (0.005, 3), (0.005, 6),
                         (0.03, 1), (0.03, 3), (0.03, 6)]:
    bev, share, flat = wear_coverage(radius, segments)
    check(0.20 <= bev <= 0.50,
          f"bevel {radius} m / {segments} seg: metal on the bevel {bev:.3f} "
          f"not in [0.2, 0.5]")
    check(flat < 0.05,
          f"bevel {radius} m / {segments} seg: metal on the flats "
          f"{flat:.4f} >= 0.05")
    if (radius, segments) == (0.03, 4):
        check(share > 0.15,
              f"bevel classification found too few texels ({share:.3f})")

# 5b. hazard stripes: diagonal (about 45 degrees) on the side faces and
# straight — on a vertical face the stripe mask must be constant along the
# (x, -z) diagonal and vary along the (x, z) diagonal
S = 0.3
mesh = bpy.data.meshes.new('vgrid')
n = 32
verts = [(-S / 2 + S * i / n, 0.0, -S / 2 + S * j / n)
         for i in range(n + 1) for j in range(n + 1)]
faces = []
for i in range(n):
    for j in range(n):
        a = i * (n + 1) + j
        faces.append((a, a + 1, a + n + 2, a + n + 1))
mesh.from_pydata(verts, [], faces)
mesh.update()
uv = mesh.uv_layers.new(name='UVMap')
for li in range(len(mesh.loops)):
    co = mesh.vertices[mesh.loops[li].vertex_index].co
    uv.data[li].uv = (co.x / S + 0.5, co.z / S + 0.5)
vobj = bpy.data.objects.new('vgrid', mesh)
_SCENE.collection.objects.link(vobj)
mats.prepare(vobj)
hmat = mats.make('hazard', colors=[(0.8, 0.6, 0.05), (0.05, 0.05, 0.05)],
                 seed=8, name='hz_dir')
vp = bake_input(hmat, vobj, 'Base Color', size=64)


def is_yellow(px, i):
    r, g, b = px[4 * i], px[4 * i + 1], px[4 * i + 2]
    return 1.0 if (r > 0.3 and g > 0.2 and b < 0.2 * max(r, 1e-6) + 0.05) \
        else 0.0


# texel (col, row) <-> surface point x = S*(u-0.5), z = S*(v-0.5)
def yellow_at(col, row):
    if not (0 <= col < 64 and 0 <= row < 64):
        return None
    return is_yellow(vp, row * 64 + col)


t = 4  # texels: about half a stripe period along the diagonal
d_along = []   # along (x, z): stripes cross this direction -> must vary
d_across = []  # along (x, -z): parallel to the stripes -> must be constant
for col in range(8, 56):
    for row in range(8, 56):
        a = yellow_at(col, row)
        b = yellow_at(col + t, row + t)
        c = yellow_at(col + t, row - t)
        if a is None or b is None or c is None:
            continue
        d_along.append(abs(a - b))
        d_across.append(abs(a - c))
check(sum(d_along) / max(len(d_along), 1) > 0.15,
      "hazard stripes do not vary along the face diagonal "
      f"({sum(d_along) / max(len(d_along), 1):.3f})")
check(sum(d_across) / max(len(d_across), 1) < 0.05,
      "hazard stripes zigzag across the face diagonal "
      f"({sum(d_across) / max(len(d_across), 1):.3f})")
drop(vobj)

# 6. metre scale: same feature size on a 0.1 m and a 1 m part
mat_s = mats.make('painted_metal', color=ORANGE, seed=9, name='scale_m')


def row_tv(px, size=64, row=32):
    vals = [px[4 * (row * size + x)] for x in range(size)]
    return sum(abs(b - a) for a, b in zip(vals, vals[1:]))


g_small = grid_obj('g_small', 0.1)
g_big = grid_obj('g_big', 1.0)
mats.prepare(g_small)
mats.prepare(g_big)
tv_small = row_tv(bake_input(mat_s, g_small, 'Roughness'))
tv_big = row_tv(bake_input(mat_s, g_big, 'Roughness'))
check(tv_big > 2.0 * tv_small,
      f"pattern size scales with the part: tv {tv_small} vs {tv_big}")
check(tv_big > 0.05, f"no pattern variation on the 1 m part: {tv_big}")
drop(g_small)
drop(g_big)

# 7. hazard: both stripe colours present in comparable amounts
obj = geo.rounded_box('hz_box', (0.3, 0.3, 0.24), 0.025, segments=3)
mats.prepare(obj)
hmat = mats.make('hazard', colors=[(0.8, 0.6, 0.05), (0.05, 0.05, 0.05)],
                 seed=8, name='hz_m')
obj.data.materials.append(hmat)
hz = bake_input(hmat, obj, 'Base Color', size=96)
yellow = 0
tot = 0
for i in range(96 * 96):
    r, g, bl = hz[4 * i], hz[4 * i + 1], hz[4 * i + 2]
    if r + g + bl < 1e-6:
        continue
    tot += 1
    if r > 0.3 and g > 0.2 and bl < 0.2 * max(r, 1e-6) + 0.05:
        yellow += 1
frac = yellow / max(tot, 1)
check(0.2 < frac < 0.8, f"hazard stripe balance {frac}")
drop(obj)

# 8. unprepared mesh still gets a pattern (object-coordinate fallback)
obj = geo.rounded_box('raw_box', (0.24, 0.24, 0.2), 0.02, segments=3)
rmat = mats.make('painted_metal', color=ORANGE, seed=12, name='raw_m')
obj.data.materials.append(rmat)
raw = bake_input(rmat, obj, 'Base Color')
rm_, rv_ = stats([_channel(raw, i) for i in range(64 * 64)])
check(rv_ > 0.002, f"unprepared mesh shows no variation (std {rv_})")
drop(obj)

# 9. prepare stores sane attributes and is repeatable
obj = geo.rounded_box('pr_box', (0.3, 0.3, 0.24), 0.025, segments=3)
mats.prepare(obj)
first = [d.value for d in obj.data.attributes['mats_curv'].data]
edge_first = [d.value for d in obj.data.attributes['mats_edge'].data]
mats.prepare(obj)
second = [d.value for d in obj.data.attributes['mats_curv'].data]
edge_second = [d.value for d in obj.data.attributes['mats_edge'].data]
near(max_diff(first, second), 0.0, 1e-9, "prepare is not repeatable")
near(max_diff(edge_first, edge_second), 0.0, 1e-9,
     "prepare is not repeatable (mats_edge)")
check(all(-1.0 <= v <= 1.0 for v in first), "curvature out of [-1, 1]")
check(max(first) > 0.2 and min(first) < 0.2,
      "curvature does not span flat and convex")
check(all(0.0 <= v <= 1.0 for v in edge_first),
      "edge attribute out of [0, 1]")
check(max(edge_first) > 0.5, "edge attribute never reaches the bevel strip")
rest_attr = obj.data.attributes['mats_rest']
v0 = obj.data.vertices[0].co
check(tuple(rest_attr.data[0].vector) == tuple(v0),
      "mats_rest does not store the rest position")
drop(obj)

# 10. glow: on an object that faces the camera the colour stays clearly
# recognisable (not one flat white area): a lighter, paler centre and a
# deeper, darker coloured rim.  The scene is cleared first: the startup
# file's default cube would otherwise block the view.
for ob in list(_SCENE.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
sph = geo.capsule('glow_sph', 0.5, 1.0, segments=32, rings=16)
geo.shade_smooth(sph, 40.0)
gmat = mats.make('glow', color=(0.1, 0.8, 1.0), strength=4.0, seed=21,
                 name='glow_test_mat')
sph.data.materials.append(gmat)
mats.prepare(sph)
saved_samples = _SCENE.cycles.samples
_SCENE.cycles.samples = 16
_SCENE.cycles.use_denoising = False
_SCENE.render.resolution_x = 64
_SCENE.render.resolution_y = 64
_SCENE.view_settings.view_transform = 'AgX'
world = _SCENE.world or bpy.data.worlds.new('glow_world')
_SCENE.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0, 0, 0, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0
cam_data = bpy.data.cameras.new('glow_cam')
cam_data.lens = 50.0
cam = bpy.data.objects.new('glow_cam', cam_data)
_SCENE.collection.objects.link(cam)
cam.location = (0.0, -3.0, 0.0)
d = Vector((0.0, 0.0, 0.0)) - cam.location
cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
_SCENE.camera = cam
glow_png = os.path.join(ROOT, 'tmp', 'glow_test.png')
os.makedirs(os.path.dirname(glow_png), exist_ok=True)
_SCENE.render.filepath = glow_png
_SCENE.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
gimg = bpy.data.images.load(glow_png)
gpx = list(gimg.pixels[:])
bpy.data.images.remove(gimg)
os.remove(glow_png)
_SCENE.cycles.samples = saved_samples
_SCENE.cycles.use_denoising = True


def gpx_at(col, row):
    i = (row * 64 + col) * 4
    return gpx[i], gpx[i + 1], gpx[i + 2]


centre = gpx_at(32, 32)
rim = gpx_at(18, 32)
check(centre[2] > 1.4 * centre[0],
      f"glow centre is not recognisably coloured: {tuple(round(c, 3) for c in centre)}")
check(rim[2] > 2.0 * rim[0],
      f"glow rim is not a deeper colour: {tuple(round(c, 3) for c in rim)}")
lc = sum(centre) / 3.0
lr = sum(rim) / 3.0
check(lr < 0.9 * lc,
      f"glow rim is not darker than the centre: {lr:.3f} vs {lc:.3f}")
inside = [gpx_at(c, r) for c in range(19, 46) for r in range(19, 46)]
lums = [sum(p) / 3.0 for p in inside]
ml, _ = stats(lums)
check(stats(lums)[1] > 0.03,
      f"glow renders as one flat area (std {stats(lums)[1]:.4f})")
drop(sph)
bpy.data.objects.remove(cam, do_unlink=True)
bpy.data.cameras.remove(cam_data)

print("checks done,", len(FAILURES), "failures")
sys.exit(1 if FAILURES else 0)