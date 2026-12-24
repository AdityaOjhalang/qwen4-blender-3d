# Qwen League, project qwen-3d
Rules: S:\AI\projects\_qwen-league\RULES.md. Lead = Claude, all project code = Qwen4 (localQwen/qwen4). Hidden tests are kept outside this repo until the end.
Limit: 60 min per try, about 400 lines per task. Clock stop = TIME, not a used try.
Pictures: after every visual task, put a render in docs/ and show it in README.md (user request).
Workflow: write brief -> delegate_task -> run hidden test -> commit -> tick here -> SCOREBOARD.md.

## Challenge 1: blender-studio (shared facts: blender-studio/PROJECT.md)
- [x] 1.1a geo.py modelling library, geometry (hard)
- [x] 1.1b uv.py unwrap (hard)
- [x] 1.2a qa.py mesh checks, must catch planted faults (hard)
- [x] 1.3a mats.py six robot PBR node materials (hard)
- [x] 1.3b glow material (FAILED, kept; use a higher strength)
- [x] 1.4 robot.py seeded robot model (hard)
- [x] 1.2b qa_rig.py weight and animation checks (hard)
- [x] 1.5 rig.py skeleton + weights (hard)
- [x] 1.6 anim.py idle, walk, wave, no foot slide (very hard)
- [x] 1.7 island.py terrain, rocks, water (hard)
- [x] 1.8a plants.py trees, bushes, grass, flowers, placement (hard)
- [x] 1.8b house.py little house (hard)
- [ ] 1.9 scene.py light, camera, hero renders (hard)
- [ ] 1.9b bake.py bake node materials to glTF textures (hard)
- [ ] 1.10 export.py one .glb robot+rig+anims, one island .glb (hard)
- [ ] 1.11 turntable + build.py one-command build (medium)

## Challenge 2: webgl-engine (not started)
## Challenge 3: voxel-world (not started)
