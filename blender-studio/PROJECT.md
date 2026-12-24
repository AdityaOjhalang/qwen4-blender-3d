# Blender studio: shared facts for every task

A Python code base for Blender 4.5 (bpy, bmesh, mathutils, numpy only) that builds a sci-fi explorer robot and a floating island purely by code. No downloaded or external assets, no add-ons, no pip installs, no network.

Folder: `S:\AI\projects\qwen-3d\blender-studio`. Stay inside it. Never read or write anywhere else, except that Blender may use its normal temp folder.

## Run Blender (no window). This is the only way that works on this PC:
`powershell -NoProfile -ExecutionPolicy Bypass -File S:\AI\scripts\blender-run.ps1 script.py [args]`
It prints the script's output and returns its exit code. Script args are in `sys.argv[1:]`. The script's own folder is on `sys.path`. Default time limit is 600 s (`-TimeoutSec N` before script args to change it). Always give `-TimeoutSec 550` when you pass script args, otherwise the first one is read as the time limit.

## Conventions
- Units are metres, Z is up. The robot faces -Y, its left side is +X. Ground under the robot is z = 0.
- Robot is about 1.8 m tall. The island is about 16 m wide, with a flat walkable meadow around the origin.
- Every generator is a plain function: same arguments and same seed give exactly the same mesh. Use `random.Random(seed)` objects, never global random state.
- Library code lives in `studio/` (a package). Tests in `tests/`, each one a script that exits 0 on success, non-zero on failure. Output in `out/`.
- Renders: Cycles, CPU only, at most 6 threads (`scene.render.threads_mode='FIXED'; threads=6`). Never use the GPU. Test renders small: 640 px wide, 32 samples or less, with denoising.
- Meshes are clean: closed manifold parts, normals outward, no zero-area faces, no doubled vertices, a UV map named `UVMap`.
- Library functions must not depend on the current selection, mode or active object, and must leave no stray objects or meshes behind.

## Working rules
- Write all the code yourself in this session. Do not delegate to other agents or models.
- Change only the files your task names. If another file has a bug that blocks you, say so in your final message.
- Prove it works by running it. Do not claim anything you did not run. Never weaken a test to make it pass.
- Temporary probe scripts go in `tmp/`. Delete them at the end.
- If an approach still fails after about 15 minutes, switch to a simpler one.
- Do not write memory notes or any other file outside this folder.
- No git commands. Stop every process you start. Finish within 45 minutes. Run your code after each small part, not only at the end.
- Final message: at most 12 lines: what works, what does not, the command you ran and its result.
