"""Sample sheet for studio/mats.py: 1100 x 620 Cycles CPU render of the seven
materials, each on a rounded box with an inset panel and on a bevelled
cylinder, over a neutral floor with three-point studio lighting.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\scripts\\blender-run.ps1 S:\\AI\\projects\\qwen-3d\\blender-studio\\render_mats.py [out.png]
Default output: out/materials.png next to this script.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from studio import geo, mats

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out",
                                                        "materials.png")

# ------------------------------------------------------------------ scene
scene = bpy.context.scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.threads_mode = 'FIXED'
scene.render.threads = 6
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.resolution_x = 1100
scene.render.resolution_y = 620
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = OUT
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Punchy'

world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs['Color'].default_value = (0.030, 0.032, 0.038, 1.0)
bg.inputs['Strength'].default_value = 1.0

# ------------------------------------------------------------------ floor
floor_mesh = bpy.data.meshes.new("floor_mesh")
floor_mesh.from_pydata([(-14, -14, 0), (14, -14, 0), (14, 14, 0),
                        (-14, 14, 0)], [], [(0, 1, 2, 3)])
floor_mesh.update()
floor = bpy.data.objects.new("floor", floor_mesh)
scene.collection.objects.link(floor)
floor_mat = bpy.data.materials.new("floor_mat")
floor_mat.use_nodes = True
fnt = floor_mat.node_tree
fb = fnt.nodes["Principled BSDF"]
fb.inputs['Base Color'].default_value = (0.16, 0.16, 0.165, 1.0)
fb.inputs['Roughness'].default_value = 0.65
fb.inputs['Specular IOR Level'].default_value = 0.3
floor.data.materials.append(floor_mat)

# ------------------------------------------------------------------ parts
DX = 1.14          # column spacing
BOX = (0.46, 0.46, 0.36)
# two rows so the frame is not mostly empty floor: 4 behind, 3 in front
ROWS = [(0, 0.66, 4), (1, -0.62, 3)]


def place(ob, x, y, z):
    ob.location = (x, y, z)
    return ob


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


specs = [
    ("painted_metal", dict(color=(0.58, 0.17, 0.03), seed=3)),
    ("bare_metal", dict(seed=5)),
    ("dark_metal", dict(seed=7)),
    ("rubber", dict(seed=11)),
    ("visor", dict(color=(0.10, 0.32, 0.62), seed=13)),
    ("glow", dict(color=(1.0, 0.32, 0.03), strength=6.0, seed=17)),
    ("hazard", dict(colors=[(0.80, 0.62, 0.04), (0.035, 0.035, 0.04)],
                    seed=19)),
]

for i, (kind, params) in enumerate(specs):
    row, y, count = ROWS[0] if i < ROWS[0][2] else ROWS[1]
    k = i if row == 0 else i - ROWS[0][2]
    x = (k - (count - 1) / 2.0) * DX
    mat = mats.make(kind, name=f"sheet_{kind}", **params)
    # rounded box with an inset panel on top
    box = geo.rounded_box(f"box_{kind}", BOX, 0.04, segments=3)
    geo.inset_panel(box, (0, 0, 1), 0.085, 0.018)
    geo.shade_smooth(box, 40.0)
    place(box, x - 0.24, y, BOX[2] / 2.0)
    box.data.materials.append(mat)
    mats.prepare(box)
    # bevelled cylinder
    cyl = geo.cylinder(f"cyl_{kind}", 0.155, 0.40, segments=48, bevel=0.03,
                       bevel_segments=3)
    geo.shade_smooth(cyl, 40.0)
    place(cyl, x + 0.27, y + 0.04, 0.20)
    cyl.data.materials.append(mat)
    mats.prepare(cyl)

# ------------------------------------------------------------------ lights
def area_light(name, loc, target, energy, size, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, 'AREA')
    ld.energy = energy
    ld.size = size
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(ob)
    ob.location = loc
    look_at(ob, target)
    return ob


area_light("key", (-2.2, -2.8, 2.8), (0, 0, 0.15), 520.0, 2.6,
           (1.0, 0.96, 0.90))
area_light("fill", (2.8, -2.2, 1.7), (0, 0, 0.15), 190.0, 3.2,
           (0.88, 0.93, 1.0))
area_light("rim", (0.5, 2.8, 2.4), (0, 0.2, 0.2), 380.0, 2.2)

# ------------------------------------------------------------------ camera
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 45.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
cam.location = (0.0, -5.0, 2.35)
look_at(cam, (0.0, 0.1, 0.10))
scene.camera = cam

# ------------------------------------------------------------------ render
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("wrote", OUT)