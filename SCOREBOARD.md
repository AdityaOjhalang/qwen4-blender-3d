# Scoreboard
| Task | Level | Try | Result | Min | What went wrong | Missed by Qwen4's own tests |
|---|---|---|---|---|---|---|
| 1.1 geo.py | hard | 1 | TIME (not a used try) | 26 | Stopped at 25 min with half the functions crashing (2D points sent to 3D helpers), no test file yet. 17 min of thinking before the first line of code | no tests written |
| 1.1 geo.py | hard | 2 (first used try) | FAIL | 18 | 1183/1189 hidden checks. Closed tube along a 3D knot has one torn ring at the seam. (4 failed inset checks were my test: bevelled inset is a fair reading. UV map gives every face its own island: allowed by my brief, so rule added) | only tested flat closed loops |
| 1.1 geo.py | hard | fix 1 | TIME | 60 | Knot tube fixed. Lost 50 min hand-writing a conformal UV solver that folds over itself, never tried Blender's own unwrap again. Second TIME, so split: 1.1a geometry, 1.1b UV unwrap | - |
| 1.1a geometry (all but unwrap) | hard | fix 1 | PASS | (78 in total) | All geometry checks pass (about 1150: volumes, sizes, manifold, winding, self intersection, errors, determinism) | - |
| 1.1b uv.py unwrap | hard | 1 | FAIL | 27 | 1247/1249. Any pipe with a bend gets overlapping UVs (3 to 23 percent). Rest is very good: own unroll maths, even density, 5 to 19 islands | tested only straight and spiral pipes, no single elbow |
| 1.1b uv.py unwrap | hard | fix 1 | PASS | 41 | 1297/1297, including 24 new random bent pipes. Found the real cause (odd number of bends) and proved its new test fails on the old code | - |
| 1.2a qa.py mesh checker | hard | 1 | PASS | 14 | 116/116. Caught every planted fault, no false alarms, 1 s for 80 parts. 1400 lines with tests instead of about 400. (5 checks first failed because of my own wrong test meshes) | - |
| 1.3 mats.py | hard | 1 | FAIL | 24 | 76 of 89 hidden checks. Patterns slide on bent parts: a mix factor is wired to an unused socket, so half the coordinate is wrong. Edge wear almost invisible on wide bevels, chips look like white specks, hazard stripes are vertical on the front. (Test mask and 3 limits were my mistakes, corrected) | bend test allowed a difference larger than the bug |
