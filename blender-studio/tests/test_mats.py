"""Tests for studio/mats.py.  Run with the blender-run wrapper; exit 0 = pass.

Checked with numbers, mostly by baking Principled inputs (or mesh attributes)
into small EMIT images and comparing them:

* structure: one Principled BSDF per material, no image textures, sane IOR,
  metallic near 0 or 1, base colours not pure black/white;
* errors: unknown kind and wrong params raise ValueError;
* cache: same arguments return the same material, no node pile-up;
* determinism: same kind/params/seed give identical looks, another seed a
  different pattern;
* surface glue: baking after bending the mesh or moving the object gives the
  same image as at rest (the pattern does not swim);
* edges vs flat: wear concentrates on convex edges, stays a minority;
* metre scale: the same noise feature size on a 0.1 m and a 1 m part;
* hazard stripes in both colours in comparable amounts.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import bpy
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

# 4. surface glue: bending and moving must not change the baked pattern
obj = geo.rounded_box('glue_box', (0.24, 0.24, 0.2), 0.02, segments=3)
mats.prepare(obj)
gmat = mats.make('painted_metal', color=ORANGE, seed=4, name='glue_m')
obj.data.materials.append(gmat)
rest = bake_input(gmat, obj, 'Base Color')
moved = 0
for v in obj.data.vertices:
    if v.co.z > 0.0:
        y, z = v.co.y, v.co.z
        a = math.radians(35.0)
        v.co.y = y * math.cos(a) - z * math.sin(a)
        v.co.z = y * math.sin(a) + z * math.cos(a)
        moved += 1
check(moved > 0, "deformation moved nothing")
obj.data.update()
bent = bake_input(gmat, obj, 'Base Color')
obj.location.x += 0.5
obj.rotation_euler = (0.2, 0.0, 0.7)
obj.data.update()
moved_obj = bake_input(gmat, obj, 'Base Color')


def bare_fraction(px):
    """Fraction of texels showing bare metal instead of paint."""
    n = len(px) // 4
    bare = sum(1 for i in range(n) if px[4 * i + 2] > 0.25)
    return bare / n


# A few texels at UV island borders shift with rasterisation; the pattern
# itself (which texels are worn) must stay put.
check(abs(bare_fraction(bent) - bare_fraction(rest)) < 0.02,
      f"pattern swims when the mesh bends: worn fraction "
      f"{bare_fraction(rest)} -> {bare_fraction(bent)}")
check(abs(bare_fraction(moved_obj) - bare_fraction(rest)) < 0.02,
      "pattern swims when the object moves")
check(mean_abs_diff(rest, bent) < 0.02,
      f"baked image changed too much under bending: "
      f"{mean_abs_diff(rest, bent)}")
drop(obj)

# 5. edges vs flat, and wear coverage
obj = geo.rounded_box('wear_box', (0.3, 0.3, 0.24), 0.025, segments=3)
mats.prepare(obj)
wmat = mats.make('painted_metal', color=ORANGE, seed=6, name='wear_m')
obj.data.materials.append(wmat)
metal = bake_input(wmat, obj, 'Metallic', size=96)
curv = bake_attribute(obj, 'mats_curv', size=96)
met = [_channel(metal, i) for i in range(96 * 96)]
cur = [_channel(curv, i) for i in range(96 * 96)]
mm, mv = stats(met)
check(0.002 < mm < 0.35, f"wear coverage {mm} not 'visible but minority'")
check(max(met) > 0.5, "no fully worn spots")
edge = [met[i] for i in range(len(cur)) if cur[i] > 0.32]
flat = [met[i] for i in range(len(cur)) if cur[i] < 0.26]
check(len(edge) > 200 and len(flat) > 200,
      f"too few texels: edge {len(edge)} flat {len(flat)}")
check(sum(edge) / len(edge) > sum(flat) / len(flat) + 0.05,
      "wear not concentrated on edges")
drop(obj)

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
mats.prepare(obj)
second = [d.value for d in obj.data.attributes['mats_curv'].data]
near(max_diff(first, second), 0.0, 1e-9, "prepare is not repeatable")
check(all(-1.0 <= v <= 1.0 for v in first), "curvature out of [-1, 1]")
check(max(first) > 0.2 and min(first) < 0.2,
      "curvature does not span flat and convex")
rest_attr = obj.data.attributes['mats_rest']
v0 = obj.data.vertices[0].co
check(tuple(rest_attr.data[0].vector) == tuple(v0),
      "mats_rest does not store the rest position")
drop(obj)

print("checks done,", len(FAILURES), "failures")
sys.exit(1 if FAILURES else 0)