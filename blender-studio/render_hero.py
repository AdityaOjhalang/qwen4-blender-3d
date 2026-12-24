"""Render the studio pictures: the hero, wave and walk shots of one seed.

Run:  powershell -NoProfile -ExecutionPolicy Bypass -File
      S:\\AI\\projects\\qwen-3d\\blender-studio\\render_hero.py [seed]
      [shot|all] [quality]
Defaults: seed 0, all shots, draft quality.  Writes out/hero.png,
out/wave.png and out/walk.png next to this script.  ``draft`` is
640 x 360 with 24 samples; ``final`` is 1920 x 1080 with 128 samples and
denoising, at most 10 minutes per picture on 6 CPU threads.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import bpy

from studio import scene as scene_mod

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SHOT = sys.argv[2] if len(sys.argv) > 2 else "all"
QUALITY = sys.argv[3] if len(sys.argv) > 3 else "draft"

if SHOT not in ("all",) + scene_mod.SHOTS:
    raise SystemExit(f"shot must be all, hero, wave or walk, got {SHOT}")
if QUALITY not in ("draft", "final"):
    raise SystemExit(f"quality must be draft or final, got {QUALITY}")

shots = scene_mod.SHOTS if SHOT == "all" else (SHOT,)
for s in shots:
    scene_mod.build_scene(seed=SEED, shot=s, quality=QUALITY)
    out = os.path.join(ROOT, "out", s + ".png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.context.scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("wrote", out)