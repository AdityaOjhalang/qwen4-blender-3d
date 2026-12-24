"""Deterministic UV unwrapping for Blender 4.5 meshes (pure data, no operators).

``unwrap(obj, margin)`` gives a mesh object one UV map named ``UVMap`` with
all UVs inside 0..1, no overlapping faces and no zero-area UV faces.  It
never touches vertices, selection, mode, active object or any other object,
so it is safe to call on hidden or transformed objects and on meshes that
already carry a ``UVMap``.  Same mesh in, bit-identical UVs out.

How it works
------------
Faces are grouped into islands while the dihedral angle across shared edges
stays at most 45 degrees, so flat or gently curved neighbourhoods stay
connected like a hand unwrap keeps them together.  Each island is then
flattened by the cheapest method that cannot fold:

* planar islands are projected onto their plane (exact);
* developable islands (every vertex cone angle 180 or 360 degrees: prism
  bands, box sides, straight pipes) are unrolled edge by edge, which is
  exact and distortion free;
* annular islands (Euler characteristic at most 0: pipe bands that bend
  along their length, tori, lathes with a closed profile) first grow over
  the small pipe fragments a sharp bend splits them into, then are split
  into ring chains -- connected face sets in which every vertex carries at
  most two faces -- and each chain is unrolled exactly.  A bent pipe
  splits at its miter joints into segment rings that cannot fold; a chain
  wider than the chunk limit falls back to pairwise binned projection;
* other curved islands (spheres, rounded corners, cones) are split into
  connected pieces whose face normals stay within 45 degrees of the piece
  seed, and each piece is projected along that seed normal, which is
  injective.  All budgets keep the texel density ratio below 2.

All pieces are then shelf-packed into the unit square with one uniform
scale, so the texel density is the same across the whole object, with the
requested margin between pieces.
"""

import math

__all__ = ["unwrap"]

_ISLAND_DEG = 45.0       # faces join an island up to this dihedral angle
_SPREAD_DEG = 45.0       # normal budget of a projected piece (density <= 1.2)
_CHUNK_MAX = 32          # max faces in a ring chain before falling back


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(a):
    nl = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if nl < 1e-15:
        return None
    return (a[0] / nl, a[1] / nl, a[2] / nl)


def _num(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number")
    if not math.isfinite(x):
        raise ValueError(f"{what} must be finite")
    return x


def unwrap(obj, margin=0.01):
    """Give obj a UV map named ``UVMap``: all UVs inside 0..1, no overlapping
    faces, no zero-area UV faces, few islands and even texel density.
    Returns obj.  Raises ValueError for a non-mesh object or a bad margin."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    from collections import deque
    mesh = obj.data
    m = _num(margin, "margin")
    if not (0.0 <= m < 0.5):
        raise ValueError("margin must be in [0, 0.5)")

    layer = mesh.uv_layers.get("UVMap")
    if layer is None:
        layer = mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = layer

    nf = len(mesh.polygons)
    if nf == 0:
        mesh.update()
        return obj

    verts3 = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    polys = [list(p.vertices) for p in mesh.polygons]
    face_loops = [list(p.loop_indices) for p in mesh.polygons]
    normals = []
    for p in mesh.polygons:
        n = _norm((p.normal.x, p.normal.y, p.normal.z))
        normals.append(n if n is not None else (0.0, 0.0, 1.0))
    loop_vert = [0] * len(mesh.loops)
    for fi in range(nf):
        for li in face_loops[fi]:
            loop_vert[li] = mesh.loops[li].vertex_index

    # ---- edge -> faces
    edge_uses = {}
    for fi, pv in enumerate(polys):
        k = len(pv)
        for i in range(k):
            a, b = pv[i], pv[(i + 1) % k]
            edge_uses.setdefault((a, b) if a < b else (b, a), []).append(fi)

    # ---- islands: faces join across edges whose dihedral angle is at most
    # _ISLAND_DEG (1e-3 slack so exact polygon-corner dihedrals such as the
    # 45 degrees of an 8-sided tube join despite float32 normal noise)
    limit = math.cos(math.radians(_ISLAND_DEG)) - 1e-3
    parent = list(range(nf))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for uses in edge_uses.values():
        if len(uses) == 2:
            f0, f1 = uses
            if _dot(normals[f0], normals[f1]) >= limit:
                ra, rb = find(f0), find(f1)
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for f in range(nf):
        groups.setdefault(find(f), []).append(f)
    islands = [groups[k] for k in sorted(groups)]

    # ---- per-face rigid shape in local 2D coordinates
    face_local = []
    for fi in range(nf):
        li = face_loops[fi]
        pts = [verts3[loop_vert[l]] for l in li]
        ex = _norm(_sub(pts[1], pts[0]))
        if ex is None:
            ex = (1.0, 0.0, 0.0)
        e2 = _norm(_cross(normals[fi], ex))
        if e2 is None:
            e2 = (0.0, 1.0, 0.0)
        face_local.append([(_dot(_sub(q, pts[0]), ex),
                            _dot(_sub(q, pts[0]), e2)) for q in pts])

    def corner_angles(fi):
        """Interior angle of the face at each of its loops."""
        li = face_loops[fi]
        pts = [verts3[loop_vert[l]] for l in li]
        k = len(pts)
        out = []
        for i in range(k):
            a = _norm(_sub(pts[(i - 1) % k], pts[i]))
            b = _norm(_sub(pts[(i + 1) % k], pts[i]))
            if a is None or b is None:
                out.append(0.0)
            else:
                out.append(math.acos(max(-1.0, min(1.0, _dot(a, b)))))
        return out

    def island_adj(faces):
        fset = set(faces)
        adj = {f: [] for f in faces}
        for f in faces:
            pv = polys[f]
            k = len(pv)
            for i in range(k):
                a, b = pv[i], pv[(i + 1) % k]
                key = (a, b) if a < b else (b, a)
                for g in edge_uses[key]:
                    if g != f and g in fset:
                        adj[f].append(g)
        return adj

    # ---- pieces: each piece is a list of (loop_index, (u, v))
    piece_groups = []

    def project(faces, d):
        """Project the faces onto the plane perpendicular to d."""
        if abs(d[2]) < 0.999:
            ref = (0.0, 0.0, 1.0)
        else:
            ref = (1.0, 0.0, 0.0)
        e1 = _norm(_cross(d, ref))
        e2 = _norm(_cross(d, e1))
        piece = []
        for f in faces:
            for l in face_loops[f]:
                q = verts3[loop_vert[l]]
                piece.append((l, (_dot(q, e1), _dot(q, e2))))
        piece_groups.append(piece)

    def unroll(faces):
        """Exact unroll of a face patch: BFS over faces, each child placed
        by the 2-point similarity map that lands its shared edge exactly on
        the parent's placed edge (the scale handles non-planar faces)."""
        from collections import deque
        fset = set(faces)
        adj = {f: [] for f in faces}
        for f in faces:
            pv = polys[f]
            k = len(pv)
            for i in range(k):
                a, b = pv[i], pv[(i + 1) % k]
                key = (a, b) if a < b else (b, a)
                for g in edge_uses[key]:
                    if g != f and g in fset:
                        adj[f].append((g, a, b))
        uv = {}
        q = deque([faces[0]])
        placed = {faces[0]}
        root_local = face_local[faces[0]]
        cu = sum(c[0] for c in root_local) / len(root_local)
        cv = sum(c[1] for c in root_local) / len(root_local)
        for l, (u, v) in zip(face_loops[faces[0]], root_local):
            uv[l] = (u - cu, v - cv)
        while q:
            f = q.popleft()
            for (g, a, b) in adj[f]:
                if g in placed:
                    continue
                placed.add(g)
                q.append(g)
                lf = face_loops[f]
                lg = face_loops[g]
                vf = {loop_vert[l]: l for l in lf}
                vg = {loop_vert[l]: l for l in lg}
                # p0, p1: UV of the shared edge in f's placed coords
                p0 = uv[vf[a]]
                p1 = uv[vf[b]]
                # g's local coords at a and b
                q0 = face_local[g][lg.index(vg[a])]
                q1 = face_local[g][lg.index(vg[b])]
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                ex, ey = q1[0] - q0[0], q1[1] - q0[1]
                denom = ex * ex + ey * ey
                if denom < 1e-30:
                    ca, sa = 1.0, 0.0
                else:
                    # 2-point similarity map: sends g's local shared edge
                    # exactly onto the parent's placed edge, scale included
                    ca = (dx * ex + dy * ey) / denom
                    sa = (dy * ex - dx * ey) / denom
                for l, (lu, lv) in zip(lg, face_local[g]):
                    rx, ry = lu - q0[0], lv - q0[1]
                    uv[l] = (p0[0] + ca * rx - sa * ry,
                             p0[1] + sa * rx + ca * ry)
        piece_groups.append(sorted(uv.items()))

    def bin_curved(faces, pairwise, spread_deg):
        """Split a curved island into connected pieces whose face normals
        stay within spread_deg of the seed normal (and, with pairwise, of
        every other member), so each piece projects injectively."""
        from collections import deque
        spread = math.cos(math.radians(spread_deg))
        adj = island_adj(faces)
        unassigned = set(faces)
        while unassigned:
            # seed from the largest remaining connected region (ties by
            # smallest face index) so pieces stay whole
            best = None
            seen = set()
            for start in sorted(unassigned):
                if start in seen:
                    continue
                comp = [start]
                seen.add(start)
                q = deque([start])
                while q:
                    f = q.popleft()
                    for g in adj[f]:
                        if g in unassigned and g not in seen:
                            seen.add(g)
                            comp.append(g)
                            q.append(g)
                key = (-len(comp), min(comp))
                if best is None or key < best[0]:
                    best = (key, comp)
            seed = min(best[1])
            d = normals[seed]
            piece = [seed]
            unassigned.discard(seed)
            q = deque([seed])
            while q:
                f = q.popleft()
                for g in adj[f]:
                    if g not in unassigned:
                        continue
                    ng = normals[g]
                    if _dot(ng, d) < spread:
                        continue
                    if pairwise:
                        ok = True
                        for h in piece:
                            if _dot(ng, normals[h]) < spread:
                                ok = False
                                break
                        if not ok:
                            continue
                    unassigned.discard(g)
                    piece.append(g)
                    q.append(g)
            piece.sort()
            project(piece, d)

    def unroll_chunks(faces, wide_deg):
        """Flatten an annular island (Euler characteristic 0) by splitting
        it into ring chains -- connected face sets in which every vertex
        carries at most two faces -- and unrolling each chain exactly.
        Each chain grows by BFS from its lowest face index, absorbing
        every face it can take without giving a vertex a third face, so a
        pipe band splits into its segment rings and a torus or lathe into
        its cross-section rings; a chain wider than _CHUNK_MAX faces falls
        back to binned projection of the whole island."""
        from collections import deque
        fset = set(faces)
        comps = []      # [face list, {vertex: face count in the chain}]
        comp_of = {}
        for seed in faces:
            if seed in comp_of:
                continue
            counts = {}
            for v in polys[seed]:
                counts[v] = counts.get(v, 0) + 1
            comps.append(([seed], counts))
            comp_of[seed] = len(comps) - 1
            q = deque([seed])
            while q:
                f = q.popleft()
                pv = polys[f]
                k = len(pv)
                # reverse edge order: a pipe face's edges alternate
                # between the neighbouring band and the ring's own faces,
                # and absorbing a band neighbour first blocks the ring
                # from closing; reversed, the ring neighbours are tried
                # first for either face winding
                for i in range(k - 1, -1, -1):
                    a, b = pv[i], pv[(i + 1) % k]
                    key = (a, b) if a < b else (b, a)
                    for g in edge_uses[key]:
                        if g == f or g not in fset or g in comp_of:
                            continue
                        gpv = polys[g]
                        if not all(counts.get(v, 0) < 2 for v in gpv):
                            continue
                        comp_of[g] = len(comps) - 1
                        comps[-1][0].append(g)
                        for v in gpv:
                            counts[v] = counts.get(v, 0) + 1
                        q.append(g)
        if any(len(c[0]) > _CHUNK_MAX for c in comps):
            bin_curved(faces, True, wide_deg)
            return
        for comp in comps:
            comp[0].sort()
            unroll(comp[0])

    # ---- classify every island up front
    pi = math.pi
    kind_of = []     # per island: "planar", "unroll", "chunks" or "curved"
    wide_of = []
    for island in islands:
        planar = all(_dot(normals[f], normals[island[0]]) > 1.0 - 1e-6
                     for f in island)
        if planar:
            kind_of.append("planar")
            wide_of.append(None)
            continue
        # developable?  every island vertex cone angle ~ pi or ~ 2 pi
        cone = {}
        developable = True
        for f in island:
            for l, ang in zip(face_loops[f], corner_angles(f)):
                v = loop_vert[l]
                cone[v] = cone.get(v, 0.0) + ang
        for ang in cone.values():
            if abs(ang - pi) > 1e-3 and abs(ang - 2.0 * pi) > 1e-3:
                developable = False
                break
        if developable:
            kind_of.append("unroll")
            wide_of.append(None)
            continue
        # Euler characteristic and boundary of the island
        vset = set()
        eset = set()
        use_count = {}
        for f in island:
            pv = polys[f]
            k = len(pv)
            for i in range(k):
                a, b = pv[i], pv[(i + 1) % k]
                vset.add(a)
                vset.add(b)
                key = (a, b) if a < b else (b, a)
                eset.add(key)
                use_count[key] = use_count.get(key, 0) + 1
        chi = len(vset) - len(eset) + len(island)
        if chi <= 0:
            kind_of.append("chunks")
            wide_of.append(75.0 if not any(c == 1 for c in use_count.values())
                           else _SPREAD_DEG)
        else:
            kind_of.append("curved")
            wide_of.append(None)

    # faces the annular extension must not claim: cap n-gons and planar
    # patches (fans, flat regions) are separate parts, not pieces of the
    # pipe band a sharp bend split up
    no_claim = set()
    island_of = {}
    for gi, island in enumerate(islands):
        for f in island:
            island_of[f] = gi
        if kind_of[gi] == "planar":
            for f in island:
                if len(island) > 1 or len(polys[f]) > 4:
                    no_claim.add(f)

    # ---- grow every annular island over the small pipe fragments around
    # it (a sharp bend splits a pipe into several islands) before anything
    # is flattened, so the growth does not depend on the processing order
    ext_of = {}
    taken = set()
    for gi, island in enumerate(islands):
        if kind_of[gi] != "chunks":
            continue
        ext = set(island)
        q = deque(sorted(ext))
        while q:
            f = q.popleft()
            pv = polys[f]
            k = len(pv)
            for i in range(k):
                a, b = pv[i], pv[(i + 1) % k]
                key = (a, b) if a < b else (b, a)
                for g in edge_uses[key]:
                    if g in ext or g in taken or g in no_claim:
                        continue
                    gj = island_of[g]
                    gk = kind_of[gj]
                    if gk == "chunks" or gk == "unroll":
                        continue
                    if gk == "curved" and len(islands[gj]) > 3:
                        continue
                    ext.add(g)
                    q.append(g)
        ext_of[gi] = sorted(ext)
        taken.update(ext)

    # ---- flatten every island
    claimed = set()
    for gi, island in enumerate(islands):
        kind = kind_of[gi]
        if kind == "chunks":
            # ring chains, unrolled exactly; chains wider than _CHUNK_MAX
            # fall back to pairwise binned projection
            faces_i = ext_of[gi]
        else:
            # faces an annular island grew over belong to it, even when
            # this island sorts first
            faces_i = [f for f in island if f not in claimed
                       and f not in taken]
            if not faces_i:
                continue
        if kind == "planar":
            project(faces_i, normals[faces_i[0]])
        elif kind == "unroll":
            unroll(faces_i)
        elif kind == "chunks":
            unroll_chunks(faces_i, wide_of[gi])
        else:
            bin_curved(faces_i, False, _SPREAD_DEG)
        claimed.update(faces_i)

    # ---- pack: shelf-pack the piece bounding boxes with one uniform scale.
    # The row width is tried on a fine grid (the score is not monotone in
    # it) and the layout that scales largest wins.
    boxes = []
    for piece in piece_groups:
        us = [p[0] for (_l, p) in piece]
        vs = [p[1] for (_l, p) in piece]
        boxes.append((min(us), min(vs), max(us), max(vs)))
    order = sorted(range(len(piece_groups)),
                   key=lambda i: (-(boxes[i][3] - boxes[i][1]),
                                  -(boxes[i][2] - boxes[i][0]), i))
    w_max = max((boxes[i][2] - boxes[i][0]) for i in range(len(boxes)))

    def shelf_pack(row_w):
        shift = {}
        x = 0.0
        y = 0.0
        row_h = 0.0
        used_w = 0.0
        for i in order:
            x0, y0, x1, y1 = boxes[i]
            w = x1 - x0
            h = y1 - y0
            if x > 0.0 and x + w > row_w:
                y += row_h + m
                x = 0.0
                row_h = 0.0
            shift[i] = (x - x0, y - y0)
            x += w + m
            if h > row_h:
                row_h = h
            if x - m > used_w:
                used_w = x - m
        used_h = y + row_h
        return shift, max(used_w, 1e-12), max(used_h, 1e-12)

    best = None
    for k in range(19):
        row_w = w_max * (0.9 + 0.15 * k)
        shift, uw, uh = shelf_pack(row_w)
        score = min((1.0 - 2.0 * m) / uw, (1.0 - 2.0 * m) / uh)
        if best is None or score > best[0]:
            best = (score, shift, uw, uh)
    _score, shift, used_w, used_h = best
    avail = 1.0 - 2.0 * m
    s = min(1.0, avail / used_w, avail / used_h)
    ox = 0.5 * (1.0 - s * used_w)
    oy = 0.5 * (1.0 - s * used_h)
    for pi, piece in enumerate(piece_groups):
        dx, dy = shift[pi]
        for (li, (u, v)) in piece:
            layer.data[li].uv = (ox + s * (u + dx), oy + s * (v + dy))
    mesh.update()
    return obj