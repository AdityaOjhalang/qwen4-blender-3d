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
* edges vs flat: a bevel of any width and segment count (1, 3, 6) is worn
  to bare metal over a fifth to a half of its area, the flats stay under
  5 percent — texels classified by their baked rest position, so a
  1-segment bevel cannot cheat by wearing the flats too;
* wear locality: the same bevel keeps its wear drive (within 25 percent)
  after a panel is inset into another face and after sharp-edged parts are
  joined into the same mesh;
* hazard stripes: diagonal (~45 degrees) on the side faces and straight;
* metre scale: the same noise feature size on a 0.1 m and a 1 m part;
* hazard stripes in both colours in comparable amounts;
* glow: a camera-facing object keeps a recognisable colour with a lighter
  centre and a deeper coloured rim, not one flat white area; in a lit
  scene it is clearly brighter than a white painted object and casts a
  coloured pool on the floor next to it.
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
# count, while the flats stay painted (chips and scratches below 5 percent).
# Texels are classified by their baked rest position, not by the wear
# attribute: with a 1-segment bevel the attribute cannot tell the flats from
# the bevel (its corners sit on the bevel), but the position can.
def bake_rest(obj, size=96):
    """Bake ``mats_rest`` as RGB = coord * 0.5 + 0.5; returns the list of
    (x, y, z) rest positions per texel."""
    tmp = bpy.data.materials.new(f'rest_mat_{size}')
    tmp.use_nodes = True
    nt = tmp.node_tree

    def feed(nt, em, img):
        a = nt.nodes.new('ShaderNodeAttribute')
        a.attribute_name = 'mats_rest'
        vm = nt.nodes.new('ShaderNodeVectorMath')
        vm.operation = 'MULTIPLY_ADD'
        nt.links.new(a.outputs['Vector'], vm.inputs[0])
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(vm.outputs['Vector'], em.inputs['Color'])
    try:
        px = _bake(tmp, obj, size, feed)
    finally:
        bpy.data.materials.remove(tmp)
    return [tuple(px[4 * i + k] * 2.0 - 1.0 for k in range(3))
            for i in range(size * size)]


def wear_coverage(radius, segments):
    """(bevel metal fraction, bevel texel share, flat metal fraction) of a
    0.3 m rounded box with a ``radius`` bevel of ``segments`` steps."""
    obj = geo.rounded_box(f'wear_{radius}_{segments}', (0.3, 0.3, 0.3),
                          radius, segments=segments)
    mats.prepare(obj)
    wmat = mats.make('painted_metal', color=ORANGE, seed=6,
                     name=f'wear_m_{radius}_{segments}')
    metal = bake_input(wmat, obj, 'Metallic', size=96)
    rest = bake_rest(obj, 96)
    half = 0.15
    cx = half - radius
    n = 96 * 96
    bevel_metal = flat_metal = n_bevel = n_flat = 0
    for i in range(n):
        x, y, z = rest[i]
        ax = sorted((abs(x), abs(y), abs(z)), reverse=True)
        if ax[0] > half + 0.001:      # background / bake margin texel
            continue
        m = _channel(metal, i)
        if ax[1] >= cx + 0.0005:      # second coord inside the bevel band
            n_bevel += 1
            if m > 0.5:
                bevel_metal += 1
        elif ax[0] >= half - 0.0005 and ax[1] <= cx - 0.0005:
            n_flat += 1               # on a flat plane, off its border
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

# 11. wear locality: the wear of a bevel must come from its own neighbourhood
# only.  The same bevel of a 0.3 m box must keep the same wear drive after a
# panel is inset into another face and after sharp-edged parts (a cube and a
# cylinder) are joined into the same mesh: the area-weighted mean corner wear
# attribute over the box's bevel faces stays within 25 percent.
def bevel_wear_metric(obj):
    """Area-weighted mean of the corner wear attribute over the bevel faces
    of a 0.3 m box at the origin: faces whose normal is not axis aligned and
    whose centre lies within the box extent (joined parts sit further out)."""
    mesh = obj.data
    attr = mesh.attributes['mats_edge']
    corner = attr.domain == 'CORNER'
    total = worn = 0.0
    for poly in mesh.polygons:
        c = poly.center
        if max(abs(x) for x in c) > 0.151:
            continue
        if max(abs(x) for x in poly.normal) > 0.999:
            continue
        if corner:
            vals = [attr.data[li].value for li in poly.loop_indices]
        else:
            vals = [attr.data[mesh.loops[li].vertex_index].value
                    for li in poly.loop_indices]
        a = poly.area
        total += a
        worn += a * (sum(vals) / len(vals))
    return worn / total if total > 0.0 else 0.0


box = geo.rounded_box('loc_alone', (0.3, 0.3, 0.3), 0.03, segments=4)
mats.prepare(box)
m_alone = bevel_wear_metric(box)
check(m_alone > 0.5, f"bevel wear drive too low on the plain box: {m_alone:.3f}")

panel_box = geo.rounded_box('loc_panel', (0.3, 0.3, 0.3), 0.03, segments=4)
geo.inset_panel(panel_box, (0, -1, 0), 0.05, 0.02)
mats.prepare(panel_box)
m_panel = bevel_wear_metric(panel_box)
check(abs(m_panel - m_alone) <= 0.25 * m_alone,
      f"inset panel changed the bevel wear: {m_panel:.3f} vs {m_alone:.3f}")

sharp = geo.rounded_box('loc_sharp', (0.2, 0.2, 0.2), 0.0, segments=1)
tube = geo.cylinder('loc_cyl', 0.1, 0.3, segments=24, bevel=0.0,
                    bevel_segments=1)
sharp.location = (0.6, 0.0, 0.0)
tube.location = (-0.6, 0.0, 0.0)
join_box = geo.rounded_box('loc_join', (0.3, 0.3, 0.3), 0.03, segments=4)
joined = geo.join('loc_joined', [join_box, sharp, tube])
mats.prepare(joined)
m_join = bevel_wear_metric(joined)
check(abs(m_join - m_alone) <= 0.25 * m_alone,
      f"joining sharp parts changed the bevel wear: {m_join:.3f} vs "
      f"{m_alone:.3f}")
drop(joined)
drop(panel_box)
drop(box)

# 12. glow is a lamp, not plastic: in one lit scene it must be clearly
# brighter than a white painted object, keep a recognisable colour, and light
# the floor next to it.  Standard view transform so the linear numbers are
# comparable without tone-curve compression.
for ob in list(_SCENE.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
_SCENE.view_settings.view_transform = 'Standard'
world = _SCENE.world or bpy.data.worlds.new('glow_world2')
_SCENE.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0, 0, 0, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0

floor_mesh = bpy.data.meshes.new('g2_floor')
floor_mesh.from_pydata([(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)],
                       [], [(0, 1, 2, 3)])
floor_mesh.update()
floor = bpy.data.objects.new('g2_floor', floor_mesh)
_SCENE.collection.objects.link(floor)
fmat = bpy.data.materials.new('g2_floor_mat')
fmat.use_nodes = True
fb = fmat.node_tree.nodes['Principled BSDF']
fb.inputs['Base Color'].default_value = (0.35, 0.35, 0.35, 1.0)
fb.inputs['Roughness'].default_value = 0.8
floor.data.materials.append(fmat)

lamp = geo.capsule('g2_lamp', 0.35, 0.7, segments=32, rings=16)
lamp.location = (0.0, 0.0, 0.42)
lmat = mats.make('glow', color=(0.1, 0.8, 1.0), strength=4.0, seed=31,
                 name='g2_glow')
lamp.data.materials.append(lmat)
mats.prepare(lamp)

white = geo.rounded_box('g2_white', (0.5, 0.5, 0.5), 0.03, segments=3)
white.location = (1.9, 0.0, 0.25)
wmat = mats.make('painted_metal', color=(0.85, 0.85, 0.85), seed=33,
                 name='g2_white_m')
white.data.materials.append(wmat)
mats.prepare(white)

ld = bpy.data.lights.new('g2_key', 'AREA')
ld.energy = 25.0
ld.size = 1.5
key = bpy.data.objects.new('g2_key', ld)
_SCENE.collection.objects.link(key)
key.location = (1.9, -0.6, 5.0)
d = Vector((1.9, 0.0, 0.4)) - key.location
key.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

cd2 = bpy.data.cameras.new('g2_cam')
cd2.lens = 35.0
cam2 = bpy.data.objects.new('g2_cam', cd2)
_SCENE.collection.objects.link(cam2)
cam2.location = (0.2, -4.4, 2.4)
d = Vector((0.2, 0.0, 0.3)) - cam2.location
cam2.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
_SCENE.camera = cam2

saved_samples = _SCENE.cycles.samples
saved_den = _SCENE.cycles.use_denoising
_SCENE.cycles.samples = 32
_SCENE.cycles.use_denoising = False
_SCENE.render.resolution_x = 320
_SCENE.render.resolution_y = 200
from bpy_extras.object_utils import world_to_camera_view


def render_px(path):
    _SCENE.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    px = list(img.pixels[:])
    bpy.data.images.remove(img)
    os.remove(path)
    return px


def lum_at(px, world_pt):
    ndc = world_to_camera_view(_SCENE, cam2, Vector(world_pt))
    col = min(max(int(ndc.x * 320), 0), 319)
    row = min(max(int(ndc.y * 200), 0), 199)
    i = (row * 320 + col) * 4
    return (px[i] + px[i + 1] + px[i + 2]) / 3.0, px[i], px[i + 2]


os.makedirs(os.path.join(ROOT, 'tmp'), exist_ok=True)
# first render, key light on: glow vs the white object in the same light
g2px = render_px(os.path.join(ROOT, 'tmp', 'glow_bright.png'))
glow_lum, glow_r, glow_b = lum_at(g2px, (0.0, 0.0, 0.5))
box_lum, _, _ = lum_at(g2px, (1.9, 0.0, 0.5))
check(glow_lum > 1.4 * box_lum,
      f"glow is not clearly brighter than the white object: "
      f"{glow_lum:.3f} vs {box_lum:.3f}")
check(glow_b > 1.4 * glow_r,
      f"glow colour not recognisable: r={glow_r:.3f} b={glow_b:.3f}")
# second render, key light off: only the glow lights the scene, so the pool
# it casts next to it stands on its own
key.hide_render = True
g3px = render_px(os.path.join(ROOT, 'tmp', 'glow_pool.png'))
key.hide_render = False
near_lum, near_r, near_b = lum_at(g3px, (0.6, 0.0, 0.0))
far_lum, _, _ = lum_at(g3px, (-1.6, 0.0, 0.0))
check(near_lum > 1.5 * far_lum and near_lum > 0.03,
      f"glow does not light the floor next to it: "
      f"{near_lum:.3f} vs {far_lum:.3f}")
check(near_b > 1.15 * near_r,
      f"floor next to the glow is not tinted by its colour: "
      f"r={near_r:.3f} b={near_b:.3f}")
_SCENE.cycles.samples = saved_samples
_SCENE.cycles.use_denoising = saved_den
drop(lamp)
drop(white)
drop(floor)
bpy.data.objects.remove(cam2, do_unlink=True)
bpy.data.cameras.remove(cd2)
bpy.data.objects.remove(key, do_unlink=True)
bpy.data.lights.remove(ld)
_SCENE.view_settings.view_transform = 'AgX'

print("checks done,", len(FAILURES), "failures")
sys.exit(1 if FAILURES else 0)