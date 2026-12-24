# Qwen League, project qwen-3d
Rules: S:\AI\projects\_qwen-league\RULES.md. Lead = Claude, all project code = Qwen4 (localQwen/qwen4). Hidden tests are kept outside this repo until the end.
Limit: 60 min per try, about 400 lines per task. Clock stop = TIME, not a used try.
Pictures: after every visual task, put a render in docs/ and show it in README.md (user request).
Workflow: write brief -> delegate_task -> run hidden test -> commit -> tick here -> SCOREBOARD.md.

## CONTINUE HERE (paused Dec 24, 12:40, continue Dec 25 about 12:45, only after a message to continue)
State: task 1.9, fix 1 was stopped after 36 of 60 minutes. The stop came from us and is not a used try. Used so far: try 1. Still open: fix 1 (24 minutes left) and fix 2.
On disk: `blender-studio/studio/scene.py` and `tests/test_scene.py` are half-finished versions (saved 12:37). Both are valid Python, but nobody has run the test on them. `out/hero.png` is still the old picture of try 1. Newer drafts from 12:18 to 12:20 are in `out/*draft*.png` (only on this PC). Probe scripts are in `blender-studio/tmp/`, to delete at the end.
What Qwen4 was doing: a sky with clouds, far islands and rock light were done in six draft rounds, `wave` and `walk` looked unchanged. It was changing the camera search so that 80 percent of the house front is a hard rule (failed for seeds 1, 3, 4), and was correcting how the visible house front is measured (beams of the house itself counted as blocking).
Next steps:
1. New `delegate_task` session (localQwen/qwen4), "1.9 scene.py, fix 1 continued": the brief of fix 1 plus the state above. Clock: 24 minutes left of this try, then `TIME`.
   Points of the brief, only for the wide shot `hero`: house front 80 percent and robot 95 percent visible for every seed, camera direction found by calculation; sky with gradient, sunlit clouds, sea of clouds, small far islands; rock with a lit and a dark side; complete island with 2 percent margin (seed 2 was cut off); robot easy to find. `wave` and `walk` must stay as they are. Final 1920 x 1080 for seed 0. Seen in the last draft of seed 0: tree still in front of part of the house, sky below is blotchy white and orange.
2. Judge: run the judge's scene test, view `hero` for seeds 0, 1, 2 and check `wave` and `walk`.
3. Then 1.9b, 1.10, 1.11, the result file, and Challenge 2.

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
