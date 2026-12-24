"""Studio render of the robot's animations: a sheet of 8 evenly spaced
moments of one action, seen from the side for Walk and from the front for
Idle and Wave.  Cycles CPU, 4 x 2 grid of 320 x 440 tiles.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_anim.py
      Walk|Idle|Wave [out.png]
Defaults: seed 0, out/walk.png, out/idle.png, out/wave.png next to this
script (out/<name>.png).
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from studio import robot, rig as rigmod, anim

NAME = sys.argv[1] if len(sys.argv) > 1 else "Walk"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    ROOT, "out", NAME.lower() + ".png")
NAME = NAME.capitalize()
if NAME not in ("Walk", "Idle", "Wave"):
    print("unknown action", NAME)
    sys.exit(1)

COLS, ROWS = 4, 2
TW, TH = 320, 440

# ------------------------------------------------------------------ scene
# the demo owns the file: clear the startup scene first
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)

res = robot.build_robot(0)
rig = rigmod.build_rig(res)
mesh = res['mesh']
actions = anim.make_actions(rig, mesh)
act = actions[NAME]

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.threads_mode = 'FIXED'
scene.render.threads = 6
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.render.resolution_x = TW
scene.render.resolution_y = TH
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Punchy'

world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs['Color'].default_value = (0.030, 0.032, 0.038, 1.0)
bg.inputs['Strength'].default_value = 1.0

# floor
floor_mesh = bpy.data.meshes.new("floor_mesh")
floor_mesh.from_pydata([(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)],
                       [], [(0, 1, 2, 3)])
floor_mesh.update()
floor = bpy.data.objects.new("floor", floor_mesh)
scene.collection.objects.link(floor)
floor_mat = bpy.data.materials.new("floor_mat")
floor_mat.use_nodes = True
fb = floor_mat.node_tree.nodes["Principled BSDF"]
fb.inputs['Base Color'].default_value = (0.16, 0.16, 0.165, 1.0)
fb.inputs['Roughness'].default_value = 0.65
fb.inputs['Specular IOR Level'].default_value = 0.3
floor.data.materials.append(floor_mat)


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()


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


area_light("key", (-2.2, -2.4, 3.0), (0, 0, 0.95), 800.0, 3.0,
           (1.0, 0.96, 0.90))
area_light("fill", (2.6, -2.0, 1.8), (0, 0, 0.95), 300.0, 3.5,
           (0.88, 0.93, 1.0))
area_light("rim", (0.4, 2.8, 2.6), (0, 0.2, 1.1), 600.0, 2.6)

# camera: from the side for Walk (the robot faces -Y), from the front for
# the others
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 50.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
if NAME == "Walk":
    cam.location = (3.8, -0.35, 1.02)
    look_at(cam, (0.0, 0.0, 0.92))
else:
    cam.location = (0.0, -3.9, 1.12)
    look_at(cam, (0.0, 0.0, 0.98))
scene.camera = cam

# ------------------------------------------------------------------ tiles
ad = rig.animation_data_create()
ad.action = act
if ad.action_slot is None and len(act.slots) == 1:
    ad.action_slot = act.slots[0]

f0 = int(math.floor(act.frame_start))
f1 = int(math.ceil(act.frame_end))
span = f1 - f0
tile_dir = os.path.join(ROOT, "tmp", "anim_tiles")
os.makedirs(tile_dir, exist_ok=True)

tile_bufs = []
for k in range(COLS * ROWS):
    frame = f0 + span * k / (COLS * ROWS)
    scene.frame_set(int(frame), subframe=frame - int(frame))
    path = os.path.join(tile_dir, f"tile_{k}.png")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    # read the pixels while the file still exists, then drop both
    buf = img.pixels[:]
    bpy.data.images.remove(img)
    os.remove(path)
    tile_bufs.append(buf)

# ------------------------------------------------------------------ sheet
sheet = bpy.data.images.new("sheet", width=COLS * TW, height=ROWS * TH,
                            alpha=True)
px = [0.0] * (COLS * ROWS * TW * TH * 4)
for k, buf in enumerate(tile_bufs):
    col = k % COLS
    row = k // COLS
    # sheet pixels are bottom-up rows; tile row 0 is the top row
    y0 = (ROWS - 1 - row) * TH
    x0 = col * TW
    for j in range(TH):
        dst = ((y0 + j) * COLS * TW + x0) * 4
        src = j * TW * 4
        px[dst:dst + TW * 4] = buf[src:src + TW * 4]
print("sheet px len:", len(px), "expect:", COLS * TW * ROWS * TH * 4)
sheet.pixels = px
os.makedirs(os.path.dirname(OUT), exist_ok=True)
sheet.filepath_raw = OUT
sheet.file_format = 'PNG'
sheet.save()
bpy.data.images.remove(sheet)
print("wrote", OUT)