"""Command line mesh QA for Blender 4.5.

    qa_file.py path.blend [--max-tris N]

Opens the .blend file, runs ``studio.qa.check_mesh`` on every mesh object
and prints one line per issue plus a summary.  Exit code: 0 when every
mesh is ok, 1 when there are issues, 2 when the file cannot be opened or
the arguments are wrong.  Run through the blender-run wrapper, e.g.::

    powershell -NoProfile -ExecutionPolicy Bypass -File \
        S:\\AI\\scripts\\blender-run.ps1 qa_file.py out\\robot.blend
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402  (only available inside Blender)

from studio.qa import check_mesh  # noqa: E402


def _usage():
    print("usage: qa_file.py path.blend [--max-tris N]")


def main(argv):
    path = None
    max_tris = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--max-tris":
            if i + 1 >= len(argv):
                print("--max-tris needs a value")
                _usage()
                return 2
            try:
                max_tris = int(argv[i + 1])
            except ValueError:
                print(f"--max-tris needs an integer, got {argv[i + 1]!r}")
                return 2
            i += 2
        elif a.startswith("--max-tris="):
            try:
                max_tris = int(a.split("=", 1)[1])
            except ValueError:
                print(f"--max-tris needs an integer, got {a!r}")
                return 2
            i += 1
        elif path is None:
            path = a
            i += 1
        else:
            print(f"unexpected argument {a!r}")
            _usage()
            return 2
    if path is None:
        _usage()
        return 2
    if max_tris is not None and max_tris < 0:
        print("--max-tris must not be negative")
        return 2

    if not os.path.isfile(path):
        print(f"cannot open {path}: no such file")
        return 2
    try:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path))
    except Exception as exc:  # noqa: BLE001
        print(f"cannot open {path}: {exc}")
        return 2

    meshes = sorted((o for o in bpy.data.objects if o.type == 'MESH'),
                    key=lambda o: o.name)
    n_issues = 0
    n_bad = 0
    for ob in meshes:
        try:
            res = check_mesh(ob, max_tris=max_tris)
        except Exception as exc:  # noqa: BLE001
            print(f"{ob.name}: ERROR {type(exc).__name__}: {exc}")
            n_bad += 1
            continue
        for iss in res['issues']:
            print(f"{iss['object']}: {iss['code']} x{iss['count']}: "
                  f"{iss['detail']}")
            n_issues += 1
        if res['issues']:
            n_bad += 1
    print(f"summary: {len(meshes)} mesh object(s), {n_bad} with issues, "
          f"{n_issues} issue(s) total"
          + (f", triangle budget {max_tris}" if max_tris is not None else ""))
    return 1 if (n_issues or n_bad) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))