"""Studio render of the island's trees and plants: 1200 x 800 Cycles CPU
render from a low, near camera so the trees fill the picture, in warm
sunlight with soft shadows.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_plants.py [seed]
      [out.png]
Default seed 0, default output out/plants.png next to this script.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from studio import geo, island, plants

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "out",
                                                         "plants.png")

# ------------------------------------------------------------------ scene
# build_island and build_plants never touch data they did not create, so
# this demo clears the startup scene itself before building
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)

res = island.build_island(SEED)
pl = plants.build_plants(res, SEED)

geo.shade_smooth(res['terrain'], angle_deg=18.0)
geo.shade_smooth(res['rocks'], angle_deg=24.0)
geo.shade_smooth(res['water'], angle_deg=50.0)
geo.shade_smooth(pl['trees'], angle_deg=40.0)
geo.shade_smooth(pl['plants'], angle_deg=40.0)

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.threads_mode = 'FIXED'
scene.render.threads = 6
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = 1200
scene.render.resolution_y = 800
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = OUT
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'None'

world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs['Color'].default_value = (0.34, 0.52, 0.76, 1.0)
bg.inputs['Strength'].default_value = 1.05

# ------------------------------------------------------------------ lights
# warm sun, a wide angle for soft shadows
sun_data = bpy.data.lights.new("sun", 'SUN')
sun_data.energy = 4.6
sun_data.color = (1.0, 0.92, 0.80)
sun_data.angle = 0.14
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)
sun.location = (14.0, -6.0, 16.0)
d = Vector((0.0, 0.0, -1.0)) - sun.location
sun.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

fill_data = bpy.data.lights.new("fill", 'AREA')
fill_data.energy = 260.0
fill_data.size = 14.0
fill_data.color = (0.78, 0.86, 1.0)
fill = bpy.data.objects.new("fill", fill_data)
scene.collection.objects.link(fill)
fill.location = (-14.0, 10.0, 9.0)
d = Vector((0.0, 0.0, 0.0)) - fill.location
fill.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

# ------------------------------------------------------------------ camera
# low and near: the camera stands just off the rim on the side of the
# tree closest to it, at crown height, looking across the treetops
spots = pl['tree_spots']
cam_a = math.atan2(spots[0][1], spots[0][0])
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 38.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
cam.location = (9.8 * math.cos(cam_a), 9.8 * math.sin(cam_a), 1.8)
tx, ty = 4.3 * math.cos(cam_a), 4.3 * math.sin(cam_a)
d = Vector((tx, ty, 1.9)) - cam.location
cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

# ------------------------------------------------------------------ render
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("wrote", OUT)