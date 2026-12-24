"""Studio render of the floating island: 1200 x 800 Cycles CPU render, the
whole island seen slightly from above in warm sunlight over a soft blue
sky.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_island.py [seed]
      [out.png]
Default seed 0, default output out/island.png next to this script.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from studio import island

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "out",
                                                         "island.png")

# ------------------------------------------------------------------ island
# build_island never touches data it did not create, so this demo clears
# the startup scene itself before building
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)

res = island.build_island(SEED)

# crisp stylised facets on the rock, smooth on the water
from studio import geo  # noqa: E402
geo.shade_smooth(res['terrain'], angle_deg=18.0)
geo.shade_smooth(res['rocks'], angle_deg=24.0)
geo.shade_smooth(res['water'], angle_deg=50.0)

# ------------------------------------------------------------------ scene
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

# the camera looks from the side the stream leaves the island on, so the
# waterfall reads against the sky
pa = math.atan2(res['pond']['center'][1], res['pond']['center'][0])
cam_a = pa + 0.55
world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs['Color'].default_value = (0.36, 0.54, 0.78, 1.0)
bg.inputs['Strength'].default_value = 1.25

# ------------------------------------------------------------------ lights
sun_data = bpy.data.lights.new("sun", 'SUN')
sun_data.energy = 4.2
sun_data.color = (1.0, 0.93, 0.82)
sun_data.angle = 0.06
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)
sun.location = (14.0 * math.cos(cam_a - 1.1), 14.0 * math.sin(cam_a - 1.1),
                17.0)
d = Vector((0.0, 0.0, -1.0)) - sun.location
sun.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

fill_data = bpy.data.lights.new("fill", 'AREA')
fill_data.energy = 520.0
fill_data.size = 14.0
fill_data.color = (0.75, 0.85, 1.0)
fill = bpy.data.objects.new("fill", fill_data)
scene.collection.objects.link(fill)
fill.location = (16.0 * math.cos(cam_a + 2.2), 16.0 * math.sin(cam_a + 2.2),
                 8.0)
d = Vector((0.0, 0.0, -2.0)) - fill.location
fill.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

# a warm bounce from below stands in for light reflecting off nothing:
# without it the underside only sees the blue sky and reads grey
bounce_data = bpy.data.lights.new("bounce", 'AREA')
bounce_data.energy = 700.0
bounce_data.size = 22.0
bounce_data.color = (1.0, 0.9, 0.78)
bounce = bpy.data.objects.new("bounce", bounce_data)
scene.collection.objects.link(bounce)
bounce.location = (0.0, 0.0, -13.0)
bounce.rotation_euler = (math.pi, 0.0, 0.0)

# ------------------------------------------------------------------ camera
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 40.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
# low camera: the rock underside, not just the meadow, is what this render
# is judged on
cam.location = (26.0 * math.cos(cam_a), 26.0 * math.sin(cam_a), 2.8)
d = Vector((0.0, 0.0, -3.2)) - cam.location
cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

# ------------------------------------------------------------------ render
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("wrote", OUT)