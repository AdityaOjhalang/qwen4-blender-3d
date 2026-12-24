# How well does a free local model write 3D code?

A test of Qwen4-35B-A3B, running on one gaming PC, on three hard 3D programming challenges.
Status: **paused** until Dec 25. 11 of 16 tasks of challenge 1 are accepted, 1 has failed (Dec 24, 2026).

## Answer so far

Qwen4 solves hard geometry problems correctly, but so far only three of eleven accepted tasks passed on the first try.
It is slow, sometimes sticks to a failing idea for too long, and its own tests miss bugs that a stricter check finds.

The robot looks better than typical programmer art, but only after two rounds of detailed criticism (judge's opinion: 6.5 out of 10).

## Setup

| | |
|---|---|
| Coder | Qwen4-35B-A3B (NVFP4) on Basalt 0.11.0 |
| Lead and judge | Claude Opus 5.6 |
| PC | RTX 5080 16 GB, 62 GB RAM, Windows 11 |
| Tools | Blender 4.5 without a window, Python with only bpy, bmesh, mathutils and numpy |

The challenges:
1. **Blender studio**: a robot with rig and animations, and a floating island, built only by code.
2. **3D engine from scratch**: WebGL2 in plain JavaScript that loads the robot and island. Not started.
3. **Voxel world**: an endless block world in WebGL2. Not started.

## Method

- **Qwen4 writes all project code**, and its own tests. It gets one brief per task, in a new session.
- **Claude writes** the plan, the briefs, the hidden tests and this report, but no project code.
- The brief gives the goal, interfaces and limits. It does not explain the solution.
- Hidden tests check exact numbers with separate code. Qwen4 is not told about them. They will be added to this repo when the challenge ends.
- Each task gets up to 3 tries: the first plus 2 fixes. A fix brief describes the wrong behaviour, not the test.

Rules that changed on the way:
- The time limit was 25 minutes per try, then 60. The old limit was unfair, because up to three workers shared the GPU. A try stopped by the clock is now `TIME` and does not use up a try.
- Tasks are now about 400 lines each. The first one was much bigger.
- The first library task was split in two after its second `TIME`.

## Results

| Task | Result | Tries used | Minutes | Hidden checks at the end |
|---|---|---|---|---|
| 1.1a Modelling library, geometry | Pass after 1 fix | 2, plus 2 `TIME` stops shared with 1.1b | 104 | all pass |
| 1.1b UV unwrapping | Pass after 1 fix | 2 | 68 | 1297 of 1297, with 1.1a |
| 1.2a Mesh quality checker | Pass on the first try | 1 | 14 | 116 of 116 |
| 1.3a Six robot materials | Pass after 2 fixes | 3 | 94 | 97 of 97 |
| 1.3b Glowing lamp material | **Failed** after 2 fixes, too dim at the asked strength | 3 | with 1.3a | judged by render |
| 1.4 Robot model | Pass after 2 fixes | 3 | 73 | 289 of 289, and judged by eye |
| 1.2b Weight and animation checker | Pass on the first try | 1 | 17 | 57 of 57 |
| 1.5 Skeleton and weights | Pass on the first try | 1 | 14 | 321 of 321 |
| 1.6 Idle, walk and wave | Pass after 1 fix | 2 | 54 | 120 of 120 |
| 1.7 Island terrain, rocks, water | Pass after 1 fix, with one `TIME` stop | 2 | 118 | 180 of 180 |
| 1.8a Trees and plants | Pass after 2 fixes | 3 | 82 | all |
| 1.8b Little house | Pass after 1 fix, with one `TIME` stop | 2 | 129 | 2173 of 2173 |
| 1.9 Scene, light, camera | try 1 failed (one of three pictures), fix 1 paused | 1 | 96 | 204 of 205 |
| 1.9b to 1.11 | not started | | | |

| Passed first try | Passed after fixes | Failed |
|---|---|---|
| 3 | 8 | 1 |

Every try is in [SCOREBOARD.md](SCOREBOARD.md). The plan is in [TASKS.md](TASKS.md).

![Shapes made with the modelling library](docs/01-library-shapes.png)

*Shapes from Qwen4's library. The scene, colours and lighting of this test picture were made by the judge.*

![First try at the robot materials](docs/02-materials-try1.png)

*Materials, try 1: paint, bare metal, dark metal, rubber, visor, glow and hazard stripes, all made from shader nodes. The metals and the visor look right. The paint wear looks like white specks, the glow is flat, and the stripes should be diagonal. The scene and lighting were made by the judge.*

![Final robot materials](docs/04-materials-fix2.png)

*Materials after 2 fixes: worn paint edges and diagonal stripes. The turquoise box should look like a lamp, and does not.*

![Final robot, front and back](docs/07-robot-final.png)

*The accepted robot, seed 0. Every part is made by code. Scene and lighting by the judge.*

![Robot from seed 2](docs/08-robot-seed2.png)

*Seed 2: another head, antennas and colours from the same code.*

![Four robots in different poses](docs/09-poses.png)

*Four seeds posed with the skeleton: rest, crouch, wave, wide step. This render, with its scene and light, is all Qwen4's work.*

![Eight moments of the final walk](docs/12-walk-final.png)

*The accepted walk ([video](docs/walk.mp4)): heel strike, roll over the toe, no sliding, 1 m/s. Animation by Qwen4, scene by the judge.*

![Eight moments of the first walk](docs/10-walk-try1.png)

*Walk, try 1 ([video](docs/walk-try1.mp4)). It reads as a walk, but the toe drags up to 15 mm in one frame before it lifts. Rendered by the judge.*

![Eight moments of the wave](docs/11-wave.png)

*Wave, try 1, passes all checks. Rendered by Qwen4's own script.*

![Accepted island](docs/16-island-final.png)

*The accepted island, seed 0, Qwen4's own render. The rock is solid now, the waterfall is still weak. [Seed 1](docs/17-island-seed1.png) has another coast.*

![First island](docs/13-island-try1.png)

*Island, try 1, Qwen4's own render. The top works, but the rock looks like cloth and the waterfall like a paper strip. From [another side](docs/14-island-try1-side.png) it is worse: a round plate on streaky folds.*

![First trees and plants](docs/18-plants-try1.png)

*Trees and plants, try 1. The placement is right, but the leaves look like boulders and the conifers like poles with balls. Camera and light by the judge.*

![Trees and plants after the first fix](docs/19-plants-fix1.png)

*The same view after fix 1. Real leaves, fir shapes and varied grass. Still wrong: tufts float above the tree tops, the trunks end in a stump, and the crowns are hollow. All number checks passed, so only looking at the picture showed this.*

![Trees and plants, accepted version](docs/20-plants-final.png)

*Accepted after fix 2. Full crowns, no floating parts. Close up, the firs still show flat plates between the needles.*

![The whole island with plants](docs/21-island-with-plants.png)

*The whole island. From this distance the trees look good.*

![The little house, unfinished](docs/22-house-unfinished.png)

*The house after 60 minutes, stopped by the clock. Not finished, but already the best looking part of the island.*

![The house, end of try 1](docs/23-house-try1.png)

*End of try 1, another seed. The plank under the back window is a window sill turned by 90 degrees. Qwen4 saw it and only reported that sills "read as thin sticks".*

![The house, accepted version](docs/24-house-final.png)

*Accepted after fix 1: real tile rows, a proper log pile, sills in place. [Seed 1](docs/25-house-seed1.png) has a red door and a flower box.*

![The robot waves](docs/27-wave.jpg)

![The robot walks](docs/28-walk.jpg)

*Everything together, try 1, Qwen4's own light and camera. Both robot pictures work well.*

![The whole island, try 1](docs/26-hero-try1.jpg)

*The third picture of try 1 failed: a tree hides the house and crosses the robot, the sky is empty and the rock is flat.*

![First robot, front and back](docs/05-robot-try1.png)

*Robot, try 1, seed 0: 119 parts, 25,428 triangles, all from code. Good character and colours. The chest, hips and shins are still simple shapes. Scene and lighting by the judge. [Fix 1](docs/06-robot-fix1.png) improved the legs but turned the visor into a ring around the head.*

## What it did well

**It worked out hard maths without help.** Blender's own unwrap tool failed on a long spiral pipe. By its own report, Qwen4 measured this and dropped the tool. It then wrote its own method, which unrolls a surface face by face. Each new face is turned and scaled so that the shared edge fits exactly ([uv.py](blender-studio/studio/uv.py)):

```python
# 2-point similarity map: sends g's local shared edge
# exactly onto the parent's placed edge, scale included
ca = (dx * ex + dy * ey) / denom
sa = (dy * ex - dx * ey) / denom
```

**It fixed the cause, not the symptom.** Told only that bent pipes got overlapping UVs, it reported that this happened with an odd number of bends. It also reported that its new test fails on the old code.

## Mistakes

**Its own tests cover the easy cases (seen three times).** Three times it reported "all tests passed" while a real bug was left. It tested closed pipes only on flat loops, and a pipe closed along a 3D knot was torn at the joint. It then tested straight pipes, spirals and some double bends, and a pipe with a single bend had up to 23 percent of its UV area used twice. Its test for patterns sliding on a bent part allowed a difference larger than the bug.

**It looks at the whole instead of the local case (seen once).** Paint wear was scaled by the sharpest edge anywhere in the mesh, so adding one panel to a box took the bare metal on its edges from 28 to 1 percent.

**It can meet a rule in a harmful way (seen once).** The robot builder must leave no stray objects behind. It did that by deleting every object and mesh in the open scene first:

```python
# start from a clean scene so no stray objects or meshes remain
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
```

**It holds on to a failing idea (seen once).** In one session it spent most of 60 minutes on a hand-written conformal solver whose result kept folding over itself. The clock stopped it.

**Simple slips in a big first draft (seen once).** When the clock stopped the first session, the file had about 1100 lines, and two functions still crashed on every call. They passed 2D points to a helper that needed 3D:

```python
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])   # a and b were (r, z)
```

**The code is long.** The library is 1982 lines, and `unwrap` is one function of over 400 lines. That this is too long is the judge's opinion, not a measurement.

## Limits

- One run, one judge. Nothing was repeated, so luck is not ruled out.
- The GPU was shared with other work, so the minutes are not a speed test.
- Some mistakes were the judge's, and are not counted against Qwen4:
  - The first task was far too big.
  - The first brief was vague about UV maps. Qwen4 gave every face its own island, which the brief allowed.
  - Some hidden checks were too narrow, for example for rounded corners, bevelled panels, star shapes, and the width of the island. They were corrected after a result was seen, because the checks were wrong.
  - Five checks for the mesh checker were plainly wrong (parts meant to overlap were 15 cm apart, and a triangle count was off). Qwen4's answers were right.
- Measured: check counts, minutes, line counts. Opinion: code style, and later the looks of the renders.

## Run it

Needs Blender 4.5. The tests need no window and exit with 0 when they pass. `qa_file.py` checks the meshes in any .blend file. On the test PC they ran through a small wrapper script, so these plain commands are untested:

```
blender -b --factory-startup -P blender-studio/tests/test_geo.py
blender -b --factory-startup -P blender-studio/tests/test_uv.py
```
