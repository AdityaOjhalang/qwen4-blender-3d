"""Studio render of the rigged explorer robot: 1400 x 700 Cycles CPU render
with four robots side by side over a neutral floor -- rest, crouching,
waving with one raised arm and a wide step.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_poses.py [out.png]
Default output out/poses.png next to this script.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy
from mathutils import Vector, Matrix

from studio import robot, rig as rigmod

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out",
                                                         "poses.png")

# ------------------------------------------------------------------ scene
# the demo owns the file: clear the startup scene first
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)


def move_world(arm, name, delta):
    """Move a pose bone by ``delta`` in world space (relative to rest)."""
    pb = arm.pose.bones[name]
    pb.matrix = (Matrix.Translation(Vector(delta))
                 @ arm.data.bones[name].matrix_local)


def rot(arm, name, euler):
    pb = arm.pose.bones[name]
    pb.rotation_mode = 'XYZ'
    pb.rotation_euler = euler


def pose_rest(arm, res):
    pass


def pose_crouch(arm, res):
    move_world(arm, 'hips', (0.0, 0.0, -0.18))
    rot(arm, 'spine', (math.radians(15.0), 0.0, 0.0))
    rot(arm, 'upper_arm.L', (math.radians(35.0), 0.0, 0.0))
    rot(arm, 'upper_arm.R', (math.radians(35.0), 0.0, 0.0))
    rot(arm, 'forearm.L', (math.radians(25.0), 0.0, 0.0))
    rot(arm, 'forearm.R', (math.radians(25.0), 0.0, 0.0))


def pose_wave(arm, res):
    # the left arm raised out and up, the elbow bent so the forearm points
    # to the sky, the hand tilted a little
    rot(arm, 'upper_arm.L', (0.0, 0.0, math.radians(100.0)))
    rot(arm, 'forearm.L', (0.0, 0.0, math.radians(70.0)))
    rot(arm, 'hand.L', (0.0, 0.0, math.radians(15.0)))
    rot(arm, 'head', (0.0, math.radians(-12.0), 0.0))


def pose_step(arm, res):
    # a wide step: the hips a little lower, the left foot far forward and
    # the right one back, the arms swinging against the legs
    move_world(arm, 'hips', (0.0, 0.0, -0.12))
    move_world(arm, 'ctrl_foot.L', (0.0, -0.32, 0.0))
    move_world(arm, 'ctrl_foot.R', (0.0, 0.22, 0.0))
    rot(arm, 'spine', (math.radians(8.0), 0.0, 0.0))
    # the arms swing against the legs: the left leg is forward, so the
    # left arm goes back and the right one forward
    rot(arm, 'upper_arm.L', (math.radians(-25.0), 0.0, 0.0))
    rot(arm, 'upper_arm.R', (math.radians(25.0), 0.0, 0.0))
    rot(arm, 'forearm.L', (math.radians(15.0), 0.0, 0.0))
    rot(arm, 'forearm.R', (math.radians(15.0), 0.0, 0.0))


ROBOTS = [(0, -1.65, pose_rest, "rest"),
          (1, -0.55, pose_crouch, "crouch"),
          (2, 0.55, pose_wave, "wave"),
          (3, 1.65, pose_step, "step")]

for seed, x, pose_fn, _label in ROBOTS:
    res = robot.build_robot(seed)
    arm = rigmod.build_rig(res)
    pose_fn(arm, res)
    bpy.context.view_layer.update()
    # a common three-quarter yaw so the depth of every pose reads
    arm.location = (x, 0.0, 0.0)
    arm.rotation_euler = (0.0, 0.0, math.radians(-22.0))

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.threads_mode = 'FIXED'
scene.render.threads = 6
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.resolution_x = 1400
scene.render.resolution_y = 700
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


area_light("key", (-2.6, -3.0, 3.4), (0, 0, 0.95), 1100.0, 3.5,
           (1.0, 0.96, 0.90))
area_light("fill", (3.0, -2.6, 2.0), (0, 0, 0.95), 420.0, 4.0,
           (0.88, 0.93, 1.0))
area_light("rim", (0.4, 3.2, 3.0), (0, 0.2, 1.1), 800.0, 3.0)

# ------------------------------------------------------------------ camera
cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 40.0
cam = bpy.data.objects.new("camera", cam_data)
scene.collection.objects.link(cam)
cam.location = (0.0, -5.2, 1.25)
look_at(cam, (0.0, 0.0, 0.98))
scene.camera = cam

# ------------------------------------------------------------------ render
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.render.render(write_still=True)
print("wrote", OUT)