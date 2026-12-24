"""Studio render of the explorer robot: 1200 x 880 Cycles CPU render with the
robot from the front in three-quarter view on the left and from the back on
the right, standing side by side over a neutral floor with three-point
studio lighting.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_robot.py [seed] [out.png]
Default seed 0, default output out/robot.png next to this script.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector

from studio import robot

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "out",
                                                         "robot.png")

# ------------------------------------------------------------------ robot
# build_robot never touches data it did not create, so this demo clears the
# startup scene itself (default cube, camera and light) before building
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)

res = robot.build_robot(SEED)
mesh_obj = res['mesh']

# a second object sharing the same mesh, turned around to show the back
back = bpy.data.objects.new("RobotBack", mesh_obj.data)
bpy.context.scene.collection.objects.link(back)
mesh_obj.location = (-0.52, 0.0, 0.0)
back.location = (0.52, 0.0, 0.0)
back.rotation_euler = (0.0, 0.0, 3.141592653589793)

# ------------------------------------------------------------------ scene
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.threads_mode = 'FIXED'
scene.render.threads = 6
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.render.resolution_x = 1200
scene.render.resolution_y = 880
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


area_light("key", (-2.4, -2.6, 3.0), (0, 0, 0.95), 700.0, 2.8,
           (1.0, 0.96, 0.90))
area_light("fill", (2.8, -2.2, 1.8), (0, 0, 0.95), 260.0, 3.2,
           (0.88, 0.93, 1.0))
area_light("rim", (0.6, 3.0, 2.6), (0, 0.2, 1.1), 480.0, 2.4)

# ------------------------------------------------------------------ camera
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 50.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
cam.location = (1.5, -4.2, 1.6)
look_at(cam, (0.0, 0.0, 0.95))
scene.camera = cam

# ------------------------------------------------------------------ render
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("wrote", OUT)