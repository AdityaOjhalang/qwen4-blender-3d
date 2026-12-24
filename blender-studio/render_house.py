"""Studio render of the house on its island: 1200 x 800 Cycles CPU render
from the meadow side at late warm sun, so the door wall and one side wall
are visible and the windows glow.  The island, its plants and the house
are all built from code.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_house.py [seed]
      [out.png]
Default seed 0, default output out/house.png next to this script.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from studio import geo, house, island, plants

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "out",
                                                         "house.png")

# ------------------------------------------------------------------ scene
# the generators never touch data they did not create, so this demo
# clears the startup scene itself before building
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)

res = island.build_island(SEED)
pl = plants.build_plants(res, SEED)
hs = house.build_house(res, SEED)

geo.shade_smooth(res['terrain'], angle_deg=18.0)
geo.shade_smooth(res['rocks'], angle_deg=24.0)
geo.shade_smooth(res['water'], angle_deg=50.0)
geo.shade_smooth(pl['trees'], angle_deg=40.0)
geo.shade_smooth(pl['plants'], angle_deg=40.0)
geo.shade_smooth(hs['house'], angle_deg=35.0)
geo.shade_smooth(hs['glow'], angle_deg=35.0)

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
bg.inputs['Color'].default_value = (0.42, 0.44, 0.60, 1.0)
bg.inputs['Strength'].default_value = 0.85

# ------------------------------------------------------------------ lights
# late warm sun, low over the meadow, from the side the camera sees; a
# wide angle for long soft shadows
hx, hy, hz = res['house_site']
fx, fy = hs['facing']                 # out of the door, towards the meadow
sx, sy = -fy, fx                      # a sideways unit vector
sun_data = bpy.data.lights.new("sun", 'SUN')
sun_data.energy = 3.4
sun_data.color = (1.0, 0.80, 0.58)
sun_data.angle = 0.10
sun = bpy.data.objects.new("sun", sun_data)
scene.collection.objects.link(sun)
# the sun stands 24 degrees up, 35 degrees to one side of the door normal
elev = math.radians(24.0)
azim = math.radians(35.0)
sd = Vector((fx * math.cos(azim) - sx * math.sin(azim),
             fy * math.cos(azim) - sy * math.sin(azim),
             0.0)).normalized()
sun.location = Vector((hx, hy, hz)) + sd * 10.0 * math.cos(elev) \
    + Vector((0.0, 0.0, 10.0 * math.sin(elev)))
d = Vector((hx, hy, hz + 1.0)) - sun.location
sun.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

fill_data = bpy.data.lights.new("fill", 'AREA')
fill_data.energy = 160.0
fill_data.size = 12.0
fill_data.color = (0.72, 0.80, 1.0)
fill = bpy.data.objects.new("fill", fill_data)
scene.collection.objects.link(fill)
fill.location = (hx - sd.x * 9.0, hy - sd.y * 9.0, 8.0)
d = Vector((hx, hy, hz)) - fill.location
fill.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

# ------------------------------------------------------------------ camera
# from the meadow side, an angle off the door normal so that the door wall
# and one side wall are both visible; the first candidate that keeps the
# sight line and the lens clear of the tree crowns wins, so the view is
# deterministic for every seed
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 38.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
spots = [(t[0], t[1]) for t in pl['tree_spots']]


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 <= 1e-18 else max(0.0, min(1.0,
            ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + dx * t), py - (ay + dy * t))


def _clear(cd, dist, height):
    cx = hx + cd.x * dist
    cy = hy + cd.y * dist
    if math.hypot(cx - hx, cy - hy) < 2.2:
        return False
    for (tx, ty) in spots:
        if math.hypot(cx - tx, cy - ty) < 2.3:
            return False
        if _seg_dist(tx, ty, cx, cy, hx, hy) < 1.9:
            return False
    return True


chosen = None
for (az_deg, dist, height) in ((45.0, 6.4, 2.2), (-45.0, 6.4, 2.2),
                               (60.0, 6.0, 2.4), (-60.0, 6.0, 2.4),
                               (45.0, 6.4, 3.6), (-45.0, 6.4, 3.6),
                               (18.0, 6.6, 2.6), (-18.0, 6.6, 2.6)):
    az = math.radians(az_deg)
    cd = Vector((fx * math.cos(az) + sx * math.sin(az),
                 fy * math.cos(az) + sy * math.sin(az),
                 0.0)).normalized()
    if _clear(cd, dist, height):
        chosen = (cd, dist, height)
        break
if chosen is None:
    az = math.radians(45.0)
    cd = Vector((fx * math.cos(az) + sx * math.sin(az),
                 fy * math.cos(az) + sy * math.sin(az),
                 0.0)).normalized()
    chosen = (cd, 6.4, 4.6)
cd, dist, height = chosen
cam.location = Vector((hx, hy, hz)) + cd * dist + Vector((0.0, 0.0, height))
d = Vector((hx, hy, hz + 1.9)) - cam.location
cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

# ------------------------------------------------------------------ render
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("wrote", OUT)