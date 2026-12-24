"""Deterministic modelling library for Blender 4.5 (bpy, bmesh, mathutils only).

Every function takes ``name`` first and returns a new mesh object (bpy.types.Object)
linked to the scene collection, with its origin at the world origin, identity
transform and geometry centred on the origin unless stated otherwise.
Results are closed manifolds with consistent outward normals, no zero-area faces,
no doubled vertices and a UV map named ``UVMap``.  Same input gives bit-identical
vertices.  Bad input raises ValueError.

The functions never depend on the current selection, mode or active object;
they build and edit mesh data directly, without operators.
"""

import math

import bpy
import bmesh

__all__ = [
    "rounded_box", "cylinder", "capsule", "torus", "lathe", "tube",
    "extrude_polygon", "inset_panel", "mirror_x", "join", "unwrap",
    "shade_smooth",
]

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _f32(x):
    """Round to the float32 precision Blender stores, so dedup keys are exact."""
    import struct
    return struct.unpack("f", struct.pack("f", x))[0]


def _vec3(v, what):
    try:
        x, y, z = (float(v[0]), float(v[1]), float(v[2]))
    except (TypeError, IndexError, ValueError):
        raise ValueError(f"{what} must be a sequence of 3 numbers")
    if not all(math.isfinite(c) for c in (x, y, z)):
        raise ValueError(f"{what} must be finite")
    return (x, y, z)


def _num(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number")
    if not math.isfinite(x):
        raise ValueError(f"{what} must be finite")
    return x


def _positive(v, what):
    x = _num(v, what)
    if x <= 0.0:
        raise ValueError(f"{what} must be positive, got {x}")
    return x


def _nonneg(v, what):
    x = _num(v, what)
    if x < 0.0:
        raise ValueError(f"{what} must not be negative, got {x}")
    return x


def _int_at_least(v, what, minimum):
    try:
        x = int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be an integer")
    if x != v or x < minimum:
        raise ValueError(f"{what} must be an integer >= {minimum}, got {v}")
    return x


def _sub(a, b):
    """Componentwise difference; works for 2D and 3D tuples."""
    return tuple(x - y for x, y in zip(a, b))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _length(a):
    """Euclidean length; works for 2D and 3D tuples."""
    return math.sqrt(sum(x * x for x in a))


def _norm(a):
    n = _length(a)
    if n == 0.0:
        raise ValueError("zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def _dist(a, b):
    return _length(_sub(a, b))


def _perp(t):
    """A unit vector perpendicular to unit vector t."""
    ax, ay, az = t
    if abs(ax) <= abs(ay) and abs(ax) <= abs(az):
        c = (1.0, 0.0, 0.0)
    elif abs(ay) <= abs(az):
        c = (0.0, 1.0, 0.0)
    else:
        c = (0.0, 0.0, 1.0)
    return _norm(_cross(c, t))


def _signed_volume(verts, faces):
    """Signed volume of a closed mesh (divergence theorem), float64."""
    vol = 0.0
    for f in faces:
        ax, ay, az = verts[f[0]]
        for k in range(1, len(f) - 1):
            bx, by, bz = verts[f[k]]
            cx, cy, cz = verts[f[k + 1]]
            vol += (ax * (by * cz - bz * cy)
                    - ay * (bx * cz - bz * cx)
                    + az * (bx * cy - by * cx)) / 6.0
    return vol


def _consistent_winding(faces):
    """Flip faces so that every shared edge is traversed in opposite
    directions by its two faces (BFS over the edge adjacency)."""
    from collections import defaultdict, deque
    edge_uses = defaultdict(list)
    for fi, f in enumerate(faces):
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            key = (a, b) if a < b else (b, a)
            edge_uses[key].append((fi, a, b))
    adj = defaultdict(list)
    for uses in edge_uses.values():
        if len(uses) == 2:
            (f0, a0, b0), (f1, a1, b1) = uses
            # already opposite directions -> same flip state needed
            same = (a0 == b1 and b0 == a1)
            adj[f0].append((f1, same))
            adj[f1].append((f0, same))
    state = {}
    for start in range(len(faces)):
        if start in state:
            continue
        state[start] = False
        queue = deque([start])
        while queue:
            f0 = queue.popleft()
            for (f1, same) in adj[f0]:
                if f1 not in state:
                    state[f1] = state[f0] if same else not state[f0]
                    queue.append(f1)
    out = []
    for fi, f in enumerate(faces):
        out.append(tuple(reversed(f)) if state.get(fi, False) else tuple(f))
    return out


def _flip_components_outward(verts, faces, payload=None):
    """Return ``faces`` with every edge-connected component wound so that its
    signed volume is positive.  When ``payload`` is a list aligned with
    ``faces``, its entries are reversed together with their face."""
    from collections import defaultdict, deque
    e2f = defaultdict(list)
    for fi, f in enumerate(faces):
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            e2f[(a, b) if a < b else (b, a)].append(fi)
    adj = defaultdict(set)
    for fl in e2f.values():
        for x in fl:
            for y in fl:
                if x != y:
                    adj[x].add(y)
    seen = set()
    out = [tuple(f) for f in faces]
    for start in range(len(faces)):
        if start in seen:
            continue
        comp = []
        q = deque([start])
        seen.add(start)
        while q:
            g = q.popleft()
            comp.append(g)
            for h in adj[g]:
                if h not in seen:
                    seen.add(h)
                    q.append(h)
        if _signed_volume(verts, [out[g] for g in comp]) < 0.0:
            for g in comp:
                out[g] = tuple(reversed(out[g]))
                if payload is not None:
                    payload[g] = payload[g][::-1]
    return out


def _finalize(name, verts, faces, do_unwrap=True):
    """Merge doubled vertices, drop degenerate faces, force outward normals,
    create the object and (usually) unwrap it.  Returns the new object."""
    # 1. weld vertices at exactly equal positions (keeps first-occurrence order)
    key_of = {}
    remap = []
    out_verts = []
    for (x, y, z) in verts:
        key = (_f32(x), _f32(y), _f32(z))
        i = key_of.get(key)
        if i is None:
            i = len(out_verts)
            key_of[key] = i
            out_verts.append((x, y, z))
        remap.append(i)
    verts = out_verts

    # 2. drop faces that collapse (repeated vertex after welding, < 3 corners)
    #    and faces that appear twice (same vertex set)
    clean_faces = []
    seen_sets = set()
    for f in faces:
        idx = []
        for vi in f:
            r = remap[vi]
            if not idx or idx[-1] != r:
                idx.append(r)
        if len(idx) > 1 and idx[0] == idx[-1]:
            idx.pop()
        if len(idx) < 3:
            continue
        key = tuple(sorted(idx))
        if key in seen_sets:
            continue
        seen_sets.add(key)
        clean_faces.append(idx)
    if not clean_faces:
        raise ValueError("geometry collapsed to an empty mesh")
    faces = clean_faces

    # 3. consistent winding, then outward normals per connected component
    #    (a single global sign test would cancel when components or pinch
    #    points make the total signed volume near zero)
    faces = _consistent_winding(faces)
    faces = _flip_components_outward(verts, faces)

    # 4. create the object
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    if do_unwrap:
        unwrap(obj)
    return obj


def _bevel_arc(r_rim, z_rim, z_other, r_other, bevel, steps):
    """Quarter-ish arc of radius ``bevel`` in the (r, z) profile plane, tangent
    to the rim plane z = z_rim and to the side line (r_rim, z_rim) ->
    (r_other, z_other), on the inside of the solid.  Returns ``steps + 1``
    points, first on the rim plane, last on the side line."""
    dr = r_other - r_rim
    dz = z_other - z_rim
    length = math.hypot(dr, dz)
    sigma = -1.0 if dz > 0.0 else 1.0
    rc = r_rim + sigma * bevel * (length - dr) / dz
    zc = z_rim - sigma * bevel
    t = ((rc - r_rim) * dr + (zc - z_rim) * dz) / length
    tr = r_rim + t * dr / length
    tz = z_rim + t * dz / length
    a1 = math.atan2(z_rim - zc, 0.0)
    a2 = math.atan2(tz - zc, tr - rc)
    da = a2 - a1
    while da > math.pi:
        da -= 2.0 * math.pi
    while da < -math.pi:
        da += 2.0 * math.pi
    pts = []
    for j in range(steps + 1):
        a = a1 + da * j / steps
        pts.append((rc + bevel * math.cos(a), zc + bevel * math.sin(a)))
    return pts


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------

def rounded_box(name, size, radius, segments=3):
    """Box with truly rounded edges and corners (corners are sphere parts).

    ``size`` is the full (x, y, z) extent.  ``radius`` is clamped to half of
    the smallest side; radius 0 gives a plain box."""
    try:
        sx, sy, sz = (float(size[0]), float(size[1]), float(size[2]))
    except (TypeError, IndexError, ValueError):
        raise ValueError("size must be a sequence of 3 numbers")
    if not all(math.isfinite(c) and c > 0.0 for c in (sx, sy, sz)):
        raise ValueError("size components must be positive and finite")
    r = _nonneg(radius, "radius")
    s = _int_at_least(segments, "segments", 1)
    r = min(r, min(sx, sy, sz) / 2.0)
    cx, cy, cz = sx / 2.0 - r, sy / 2.0 - r, sz / 2.0 - r

    if r == 0.0:
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        verts = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                 (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                 (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return _finalize(name, verts, faces)

    # corner octant grids: direction f = (sin p, cos p sin q, cos p cos q),
    # p = phi1 in [0, pi/2] (s steps), q = phi2 in [0, pi/2] (s steps).
    # row p = s degenerates to the single vertex (sx, 0, 0)-direction.
    step = (math.pi / 2.0) / s
    corner = {}
    verts = []
    faces = []

    def add_vertex(p):
        verts.append(p)
        return len(verts) - 1

    for si in range(2):
        for sj in range(2):
            for sk in range(2):
                sxg = (-1.0, 1.0)[si]
                syg = (-1.0, 1.0)[sj]
                szg = (-1.0, 1.0)[sk]
                grid = []
                for p in range(s + 1):
                    phi1 = p * step
                    if p == s:
                        # exact pole values: cos(pi/2) is not exactly 0 in
                        # floating point, and the shared arcs must weld
                        f1, c1 = 1.0, 0.0
                    else:
                        f1 = math.sin(phi1)
                        c1 = math.cos(phi1)
                    row = []
                    for q in range(s + 1):
                        phi2 = q * step
                        if q == s:
                            f2, f3 = c1, 0.0
                        elif q == 0:
                            f2 = 0.0
                            f3 = c1
                        else:
                            f2 = c1 * math.sin(phi2)
                            f3 = c1 * math.cos(phi2)
                        pos = (sxg * (cx + r * f1),
                               syg * (cy + r * f2),
                               szg * (cz + r * f3))
                        if p == s:
                            # degenerate row: every q is the same pole vertex
                            if q == 0:
                                pole = add_vertex(pos)
                            row.append(pole)
                        else:
                            row.append(add_vertex(pos))
                    grid.append(row)
                corner[(si, sj, sk)] = grid

    def cidx(si, sj, sk, p, q):
        return corner[(si, sj, sk)][p][q]

    # corner octant faces: quads between rows, then a fan to the pole row
    for si in range(2):
        for sj in range(2):
            for sk in range(2):
                grid = corner[(si, sj, sk)]
                for p in range(s - 1):
                    for q in range(s):
                        faces.append((grid[p][q], grid[p + 1][q],
                                      grid[p + 1][q + 1], grid[p][q + 1]))
                for q in range(s):
                    faces.append((grid[s - 1][q], grid[s - 1][q + 1],
                                  grid[s][0]))

    # edge cylinders reference the corner arcs; skip a family when the inner
    # extent along its axis is zero (the two rows would coincide).
    # Z family (axis z): rows z = +-cz use corner q = s columns.
    if cz > 0.0:
        for si in range(2):
            for sj in range(2):
                rows = []
                for sgz in range(2):
                    sk = sgz
                    row = [cidx(si, sj, sk, p, s) for p in range(s + 1)]
                    rows.append(row)
                for p in range(s):
                    faces.append((rows[0][p], rows[0][p + 1],
                                  rows[1][p + 1], rows[1][p]))
    # Y family (axis y): rows y = +-cy use corner q = 0 columns.
    if cy > 0.0:
        for si in range(2):
            for sk in range(2):
                rows = []
                for sgj in range(2):
                    sj = sgj
                    row = [cidx(si, sj, sk, p, 0) for p in range(s + 1)]
                    rows.append(row)
                for p in range(s):
                    faces.append((rows[0][p], rows[0][p + 1],
                                  rows[1][p + 1], rows[1][p]))
    # X family (axis x): rows x = +-cx use corner p = 0 rows.
    if cx > 0.0:
        for sj in range(2):
            for sk in range(2):
                rows = []
                for sgi in range(2):
                    si = sgi
                    row = [cidx(si, sj, sk, 0, q) for q in range(s + 1)]
                    rows.append(row)
                for q in range(s):
                    faces.append((rows[0][q], rows[0][q + 1],
                                  rows[1][q + 1], rows[1][q]))

    # flat face rectangles use the pole vertices of the eight corners.
    # pole (0,0,1)-direction: grid[0][0]; (0,1,0): grid[0][s]; (1,0,0): grid[s][*]
    def pole_z(si, sj, sk):
        return corner[(si, sj, sk)][0][0]

    def pole_y(si, sj, sk):
        return corner[(si, sj, sk)][0][s]

    def pole_x(si, sj, sk):
        return corner[(si, sj, sk)][s][0]

    # order around each rectangle: (-,-) (+,-) (+,+) (-,+) in the face plane
    faces.append((pole_z(0, 0, 1), pole_z(1, 0, 1), pole_z(1, 1, 1), pole_z(0, 1, 1)))  # +Z
    faces.append((pole_z(0, 0, 0), pole_z(1, 0, 0), pole_z(1, 1, 0), pole_z(0, 1, 0)))  # -Z
    faces.append((pole_x(1, 0, 0), pole_x(1, 0, 1), pole_x(1, 1, 1), pole_x(1, 1, 0)))  # +X
    faces.append((pole_x(0, 0, 0), pole_x(0, 0, 1), pole_x(0, 1, 1), pole_x(0, 1, 0)))  # -X
    faces.append((pole_y(0, 1, 0), pole_y(1, 1, 0), pole_y(1, 1, 1), pole_y(0, 1, 1)))  # +Y
    faces.append((pole_y(0, 0, 0), pole_y(1, 0, 0), pole_y(1, 0, 1), pole_y(0, 0, 1)))  # -Y

    return _finalize(name, verts, faces)


def cylinder(name, radius, depth, segments=32, bevel=0.0, bevel_segments=2,
             radius_top=None):
    """Cylinder (or truncated cone / cone) along Z, centred on the origin.

    ``bevel`` rounds the two rims; ``radius_top`` defaults to ``radius`` and
    0 gives a true cone with a single tip vertex."""
    r_b = _positive(radius, "radius")
    d = _positive(depth, "depth")
    n = _int_at_least(segments, "segments", 3)
    bv = _nonneg(bevel, "bevel")
    bseg = _int_at_least(bevel_segments, "bevel_segments", 1)
    if radius_top is None:
        r_t = r_b
    else:
        r_t = _nonneg(radius_top, "radius_top")
    z0, z1 = -d / 2.0, d / 2.0

    bb = min(bv, 0.45 * r_b, 0.4 * d) if bv > 0.0 else 0.0
    bt = min(bv, 0.45 * r_t, 0.4 * d) if (bv > 0.0 and r_t > 0.0) else 0.0

    profile = [(0.0, z0)]
    if bb > 0.0:
        profile.extend(_bevel_arc(r_b, z0, z1, r_t, bb, bseg))
    else:
        profile.append((r_b, z0))
    if r_t == 0.0:
        # true cone: side runs straight to the single tip vertex
        profile.append((0.0, z1))
    else:
        if bt > 0.0:
            arc_t = _bevel_arc(r_t, z1, z0, r_b, bt, bseg)
            # side tangent point first, then the arc back to the rim tangent
            profile.append(arc_t[-1])
            for j in range(len(arc_t) - 2, -1, -1):
                profile.append(arc_t[j])
        else:
            profile.append((r_t, z1))
        profile.append((0.0, z1))

    # drop consecutive duplicates (can appear when the profile is very short)
    deduped = [profile[0]]
    for p in profile[1:]:
        if math.hypot(p[0] - deduped[-1][0], p[1] - deduped[-1][1]) > 1e-12:
            deduped.append(p)
    profile = deduped

    verts = []
    faces = []
    ring_of = []
    for (r, z) in profile:
        if r == 0.0:
            ring_of.append(len(verts))
            verts.append((0.0, 0.0, z))
        else:
            ring = []
            for j in range(n):
                a = 2.0 * math.pi * j / n
                ring.append(len(verts))
                verts.append((r * math.cos(a), r * math.sin(a), z))
            ring_of.append(ring)

    def ring_vert(k, j):
        entry = ring_of[k]
        if isinstance(entry, int):
            return entry
        return entry[j % n]

    for k in range(len(profile) - 1):
        r0, r1 = profile[k][0], profile[k + 1][0]
        e0, e1 = ring_of[k], ring_of[k + 1]
        if r0 == 0.0 and r1 == 0.0:
            continue  # segment on the axis: no surface
        if r0 == 0.0:
            for j in range(n):
                faces.append((e0, e1[j % n], e1[(j + 1) % n]))
        elif r1 == 0.0:
            for j in range(n):
                faces.append((e0[j % n], e0[(j + 1) % n], e1))
        else:
            for j in range(n):
                faces.append((e0[j % n], e0[(j + 1) % n],
                              e1[(j + 1) % n], e1[j % n]))
    return _finalize(name, verts, faces)


def capsule(name, radius, length, segments=24, rings=8):
    """Capsule along Z.  ``length`` is the full length including the caps;
    length == 2 * radius gives a sphere."""
    r = _positive(radius, "radius")
    L = _positive(length, "length")
    n = _int_at_least(segments, "segments", 3)
    rg = _int_at_least(rings, "rings", 1)
    if L < 2.0 * r - 1e-9 * max(1.0, r):
        raise ValueError("length must be at least 2 * radius")

    profile = []
    if abs(L - 2.0 * r) <= 1e-9 * max(1.0, r):
        # sphere: half circle from south pole to north pole.  The poles get
        # exact zero radii (sin(pi) is not exactly 0 in floating point, which
        # would leave tiny open rings instead of pole vertices).
        for i in range(2 * rg + 1):
            if i == 0:
                profile.append((0.0, -r))
            elif i == 2 * rg:
                profile.append((0.0, r))
            else:
                th = math.pi * i / (2.0 * rg)
                profile.append((r * math.sin(th), -r * math.cos(th)))
    else:
        for i in range(rg + 1):
            th = (math.pi / 2.0) * i / rg
            profile.append((r * math.sin(th), -L / 2.0 + r * (1.0 - math.cos(th))))
        profile.append((r, L / 2.0 - r))
        for j in range(1, rg + 1):
            th = (math.pi / 2.0) * (1.0 - j / rg)
            profile.append((r * math.sin(th), L / 2.0 - r + r * math.cos(th)))

    verts = []
    faces = []
    ring_of = []
    for (pr, pz) in profile:
        if pr == 0.0:
            ring_of.append(len(verts))
            verts.append((0.0, 0.0, pz))
        else:
            ring = []
            for j in range(n):
                a = 2.0 * math.pi * j / n
                ring.append(len(verts))
                verts.append((pr * math.cos(a), pr * math.sin(a), pz))
            ring_of.append(ring)

    m = len(profile)
    for k in range(m - 1):
        r0, r1 = profile[k][0], profile[k + 1][0]
        e0, e1 = ring_of[k], ring_of[k + 1]
        if r0 == 0.0:
            for j in range(n):
                faces.append((e0, e1[j % n], e1[(j + 1) % n]))
        elif r1 == 0.0:
            for j in range(n):
                faces.append((e0[j % n], e0[(j + 1) % n], e1))
        else:
            for j in range(n):
                faces.append((e0[j % n], e0[(j + 1) % n],
                              e1[(j + 1) % n], e1[j % n]))
    return _finalize(name, verts, faces)


def torus(name, major, minor, major_segments=48, minor_segments=16):
    """Torus around Z: ring of radius ``major`` in the XY plane, tube radius
    ``minor``."""
    R = _positive(major, "major")
    r = _positive(minor, "minor")
    if r >= R:
        raise ValueError("minor radius must be smaller than major radius")
    n = _int_at_least(major_segments, "major_segments", 3)
    m = _int_at_least(minor_segments, "minor_segments", 3)

    verts = []
    faces = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        ct, st = math.cos(th), math.sin(th)
        for j in range(m):
            ph = 2.0 * math.pi * j / m
            cp, sp = math.cos(ph), math.sin(ph)
            rad = R + r * cp
            verts.append((rad * ct, rad * st, r * sp))
    for i in range(n):
        i2 = (i + 1) % n
        for j in range(m):
            j2 = (j + 1) % m
            faces.append((i * m + j, i2 * m + j, i2 * m + j2, i * m + j2))
    return _finalize(name, verts, faces)


def lathe(name, profile, segments=32):
    """Spin a list of (r, z) points around the Z axis.  Not re-centred.

    The profile may be open or closed (first point equals last).  An open
    profile whose ends are not on the axis gets flat end caps.  Points with
    r = 0 become a single vertex.  Works for profiles running up or down."""
    n = _int_at_least(segments, "segments", 3)
    try:
        pts = [(float(p[0]), float(p[1])) for p in profile]
    except (TypeError, IndexError, ValueError):
        raise ValueError("profile must be a sequence of (r, z) pairs")
    if len(pts) < 2:
        raise ValueError("profile needs at least 2 points")
    for (r, z) in pts:
        if not math.isfinite(r) or not math.isfinite(z):
            raise ValueError("profile points must be finite")
        if r < 0.0:
            raise ValueError("profile radii must not be negative")

    scale = max(1.0, max(max(abs(r), abs(z)) for (r, z) in pts))
    closed = _dist(pts[0], pts[-1]) <= 1e-9 * scale
    if closed:
        pts = pts[:-1]
    m = len(pts)
    if m < 2:
        raise ValueError("profile collapsed")

    # consecutive points must be distinct (a zero-length segment gives
    # zero-area faces); the wrap segment too when closed.
    limit = 1e-12 * scale
    pairs = [(i, (i + 1) % m) for i in range(m)] if closed else \
            [(i, i + 1) for i in range(m - 1)]
    for (i, j) in pairs:
        if _dist(pts[i], pts[j]) <= limit:
            raise ValueError("profile has consecutive identical points")

    verts = []
    faces = []
    ring_of = []
    for (r, z) in pts:
        if r == 0.0:
            ring_of.append(len(verts))
            verts.append((0.0, 0.0, z))
        else:
            ring = []
            for j in range(n):
                a = 2.0 * math.pi * j / n
                ring.append(len(verts))
                verts.append((r * math.cos(a), r * math.sin(a), z))
            ring_of.append(ring)

    bands = [(i, (i + 1) % m) for i in range(m)] if closed else \
            [(i, i + 1) for i in range(m - 1)]
    for (k0, k1) in bands:
        r0, r1 = pts[k0][0], pts[k1][0]
        e0, e1 = ring_of[k0], ring_of[k1]
        if r0 == 0.0 and r1 == 0.0:
            continue  # segment on the axis: no surface
        if r0 == 0.0:
            for j in range(n):
                faces.append((e0, e1[j % n], e1[(j + 1) % n]))
        elif r1 == 0.0:
            for j in range(n):
                faces.append((e0[j % n], e0[(j + 1) % n], e1))
        else:
            for j in range(n):
                faces.append((e0[j % n], e0[(j + 1) % n],
                              e1[(j + 1) % n], e1[j % n]))

    if not closed:
        # flat end caps for ends that are not on the axis
        for k in (0, m - 1):
            r, z = pts[k]
            if r > 0.0:
                ring = ring_of[k]
                if k == 0:
                    faces.append(tuple(reversed(ring)))
                else:
                    faces.append(tuple(ring))

    if not faces:
        raise ValueError("profile collapses to the axis")
    return _finalize(name, verts, faces)


def _rotate_around(v, axis, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    av = _cross(axis, v)
    ad = _dot(axis, v)
    return (v[0] * c + av[0] * s + axis[0] * ad * (1.0 - c),
            v[1] * c + av[1] * s + axis[1] * ad * (1.0 - c),
            v[2] * c + av[2] * s + axis[2] * ad * (1.0 - c))


def _transport(u, t0, t1):
    """Parallel-transport unit vector u (perp to t0) along t0 -> t1."""
    d = _dot(t0, t1)
    if d > 1.0 - 1e-12:
        return u
    if d < -1.0 + 1e-9:
        ax = _perp(t0)  # 180 degree turn: rotate about any perpendicular axis
        ad = _dot(ax, u)
        return (2.0 * ad * ax[0] - u[0], 2.0 * ad * ax[1] - u[1],
                2.0 * ad * ax[2] - u[2])
    axis = _norm(_cross(t0, t1))
    angle = math.acos(max(-1.0, min(1.0, d)))
    return _rotate_around(u, axis, angle)


def tube(name, points, radius, sides=12, closed=False):
    """Round pipe of constant or per-point radius through a list of 3D points.

    Not re-centred.  Uses a parallel-transport frame so the tube does not
    twist, pinch or collapse at bends.  ``closed=True`` joins end to start;
    otherwise both ends get flat caps."""
    try:
        pts = [_vec3(p, "tube point") for p in points]
    except (TypeError, IndexError):
        raise ValueError("points must be a sequence of 3D points")
    if len(pts) < 2:
        raise ValueError("tube needs at least 2 points")
    n_sides = _int_at_least(sides, "sides", 3)
    if not isinstance(closed, bool):
        closed = bool(closed)

    n = len(pts)
    scale = max(1.0, max(_length(p) for p in pts))
    limit = 1e-12 * scale
    if closed:
        if _dist(pts[0], pts[-1]) <= limit:
            raise ValueError("closed tube: first and last point are identical")
        neighbour = [(i, (i + 1) % n) for i in range(n)]
    else:
        neighbour = [(i, i + 1) for i in range(n - 1)]
    for (i, j) in neighbour:
        if _dist(pts[i], pts[j]) <= limit:
            raise ValueError("tube has consecutive identical points")

    # radii: one number or one per point
    if isinstance(radius, (int, float)):
        radii = [_positive(radius, "radius")] * n
    else:
        try:
            radii = [_positive(r, "radius") for r in radius]
        except TypeError:
            raise ValueError("radius must be a number or one per point")
        if len(radii) != n:
            raise ValueError("radius list length must match points length")

    # segment directions (each straight piece between two consecutive points)
    segs = [(i, (i + 1) % n) for i in range(n)] if closed else \
           [(i, i + 1) for i in range(n - 1)]
    dirs = [_norm(_sub(pts[j], pts[i])) for (i, j) in segs]

    # parallel-transport frame per point: us[i], vs[i] are perpendicular to
    # dirs[i - 1] (incoming) and dirs[i] (outgoing, for interior points);
    # they are used as the offset basis of the miter walls on both sides.
    nd = len(dirs)
    us = [_perp(dirs[0])]
    vs = [_norm(_cross(dirs[0], us[0]))]
    for i in range(1, n):
        if not closed and i == n - 1:
            # no outgoing segment: the frame is constant along the last
            # straight piece
            us.append(us[-1])
            vs.append(vs[-1])
            continue
        u = _transport(us[-1], dirs[i - 1], dirs[i % nd])
        us.append(u)
        vs.append(_norm(_cross(dirs[i % nd], u)))

    if closed:
        # The frame chain starts at us[0] = perp(dirs[0]) and is transported
        # around the loop.  For a non-flat closed path the last frame does
        # not line up with us[0]: the two miter wall offsets at the seam
        # joint 0 would then point in very different directions, its miter
        # ring blows up and the pipe cuts through itself there.  Measure the
        # misalignment of us[n-1] with us[0] about dirs[0] and spread it
        # evenly over all n frames (each rotated about its own direction), so
        # no single joint carries the whole twist.  For a flat loop the
        # misalignment is a whole turn, phi comes out 0 and nothing changes.
        f = us[n - 1]
        d0v = dirs[0]
        fp_raw = _sub(f, _scale(d0v, _dot(f, d0v)))
        phi = 0.0
        if _length(fp_raw) > 1e-9:
            fp = _norm(fp_raw)
            phi = math.atan2(_dot(_cross(fp, us[0]), d0v),
                             _dot(fp, us[0]))
        if phi != 0.0:
            for i in range(n):
                a = phi * i / n
                us[i] = _rotate_around(us[i], dirs[i], a)
                vs[i] = _rotate_around(vs[i], dirs[i], a)

    def offset(i, j, which):
        """Unit offset direction of wall j at point i; which is 'in' (frame
        of the incoming segment) or 'out' (frame of the outgoing segment)."""
        t = dirs[(i - 1) % len(dirs)] if which == 'in' else dirs[i % len(dirs)]
        a = 2.0 * math.pi * j / n_sides
        ca, sa = math.cos(a), math.sin(a)
        u, v = (us[(i - 1) % n], vs[(i - 1) % n]) if which == 'in' \
            else (us[i], vs[i])
        w = (ca * u[0] + sa * v[0], ca * u[1] + sa * v[1],
             ca * u[2] + sa * v[2])
        return w, t

    def miter(i, j):
        """Miter vertex at joint i, wall j: intersection of the wall line of
        the incoming segment with the wall line of the outgoing segment."""
        P = pts[i]
        r = radii[i]
        w_in, t0 = offset(i, j, 'in')
        w_out, t1 = offset(i, j, 'out')
        A = _add(P, _scale(w_in, r))    # a point on the incoming wall line
        B = _add(P, _scale(w_out, r))   # a point on the outgoing wall line
        c = _dot(t0, t1)
        if c > 1.0 - 1e-9:             # no turn: the lines coincide
            return A
        d0 = _dot(_sub(B, A), t0)
        d1 = _dot(_sub(B, A), t1)
        mu = (c * d0 - d1) / (1.0 - c * c)
        lam = d0 + c * mu
        return _add(A, _scale(t0, lam))

    verts = []
    faces = []
    rings = []

    def add_ring(point_list):
        ring = []
        for p in point_list:
            ring.append(len(verts))
            verts.append(p)
        rings.append(ring)

    if closed:
        for i in range(n):
            add_ring([miter(i, j) for j in range(n_sides)])
        band_pairs = [(i, (i + 1) % n) for i in range(n)]
    else:
        # flat cap rings at the two open ends: circles perpendicular to the
        # first / last segment direction (the frame is constant along a
        # straight segment, so these are exactly where the walls end)
        u0, v0 = us[0], vs[0]
        cap0 = []
        for j in range(n_sides):
            a = 2.0 * math.pi * j / n_sides
            w = (math.cos(a) * u0[0] + math.sin(a) * v0[0],
                 math.cos(a) * u0[1] + math.sin(a) * v0[1],
                 math.cos(a) * u0[2] + math.sin(a) * v0[2])
            cap0.append(_add(pts[0], _scale(w, radii[0])))
        add_ring(cap0)
        for i in range(1, n - 1):
            add_ring([miter(i, j) for j in range(n_sides)])
        uL, vL = us[n - 2], vs[n - 2]  # frame of the last segment
        capL = []
        for j in range(n_sides):
            a = 2.0 * math.pi * j / n_sides
            w = (math.cos(a) * uL[0] + math.sin(a) * vL[0],
                 math.cos(a) * uL[1] + math.sin(a) * vL[1],
                 math.cos(a) * uL[2] + math.sin(a) * vL[2])
            capL.append(_add(pts[n - 1], _scale(w, radii[n - 1])))
        add_ring(capL)
        band_pairs = [(i, i + 1) for i in range(n - 1)]

    for (i0, i1) in band_pairs:
        e0, e1 = rings[i0], rings[i1]
        for j in range(n_sides):
            faces.append((e0[j % n_sides], e0[(j + 1) % n_sides],
                          e1[(j + 1) % n_sides], e1[j % n_sides]))
    if not closed:
        faces.append(tuple(reversed(rings[0])))
        faces.append(tuple(rings[-1]))
    return _finalize(name, verts, faces)


def _clean_outline(pts):
    """Remove consecutive duplicates and collinear vertices from a closed
    2D outline.  Raises ValueError on duplicates or 180 degree turns."""
    m = len(pts)
    limit = 1e-12
    changed = True
    pts = list(pts)
    while changed:
        changed = False
        m = len(pts)
        out = []
        skip = set()
        for i in range(m):
            p_prev = pts[(i - 1) % m]
            p = pts[i]
            p_next = pts[(i + 1) % m]
            if out and _dist(p, out[-1]) <= limit:
                raise ValueError("outline has consecutive identical points")
            d1 = _sub(p, p_prev)
            d2 = _sub(p_next, p)
            l1, l2 = _length(d1), _length(d2)
            if l1 <= limit or l2 <= limit:
                raise ValueError("outline has consecutive identical points")
            cr = d1[0] * d2[1] - d1[1] * d2[0]
            dt = d1[0] * d2[0] + d1[1] * d2[1]
            if abs(cr) <= 1e-9 * l1 * l2:
                if dt < 0.0:
                    raise ValueError("outline has a 180 degree turn")
                # collinear: drop the middle vertex
                skip.add(i)
                changed = True
                continue
            out.append(p)
        if out and _dist(out[0], out[-1]) <= limit:
            raise ValueError("outline has consecutive identical points")
        if skip:
            pts = [p for i, p in enumerate(pts) if i not in skip]
    return pts


def extrude_polygon(name, outline, depth, bevel=0.0):
    """Extrude a 2D (x, y) outline along Z, centred in z (not re-centred in
    x, y).  The outline may be concave and may run either way round.
    ``bevel`` chamfers the top and bottom rims inward; the overall size
    stays the same."""
    try:
        pts = [(float(p[0]), float(p[1])) for p in outline]
    except (TypeError, IndexError, ValueError):
        raise ValueError("outline must be a sequence of (x, y) pairs")
    if len(pts) < 3:
        raise ValueError("outline needs at least 3 points")
    for (x, y) in pts:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("outline points must be finite")
    d = _positive(depth, "depth")
    bv = _nonneg(bevel, "bevel")

    pts = _clean_outline(pts)
    if len(pts) < 3:
        raise ValueError("outline collapsed")

    # signed area -> orientation
    area2 = 0.0
    m = len(pts)
    for i in range(m):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % m]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) <= 1e-12:
        raise ValueError("outline has zero area")
    sgn = 1.0 if area2 > 0.0 else -1.0

    # edge directions and outward normals (2D)
    dirs = []
    normals = []
    for i in range(m):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % m]
        dx, dy = x1 - x0, y1 - y0
        l = math.hypot(dx, dy)
        dirs.append((dx / l, dy / l))
        normals.append((sgn * dy / l, -sgn * dx / l))

    z0, z1 = -d / 2.0, d / 2.0
    min_edge = min(math.hypot(pts[(i + 1) % m][0] - pts[i][0],
                              pts[(i + 1) % m][1] - pts[i][1])
                   for i in range(m))
    b = min(bv, 0.45 * min_edge, 0.4 * d) if bv > 0.0 else 0.0

    verts = []
    faces = []
    if b > 0.0:
        # chamfer vertex at every outline vertex: intersection of the two
        # inward-offset edge lines (offset by b).  Offset line of edge i:
        # n_i . q = n_i . p_i - b, i.e. it passes through p_i - n_i * b with
        # direction dirs[i].
        chamfer = []
        for i in range(m):
            n1 = normals[(i - 1) % m]
            d1 = dirs[(i - 1) % m]
            n2 = normals[i]
            p1 = pts[(i - 1) % m]
            p2 = pts[i]
            c2 = n2[0] * p2[0] + n2[1] * p2[1] - b
            ox = p1[0] - n1[0] * b
            oy = p1[1] - n1[1] * b
            denom = n2[0] * d1[0] + n2[1] * d1[1]
            if abs(denom) < 1e-9:
                # parallel edges: project the vertex onto the offset line
                t = (p2[0] - ox) * d1[0] + (p2[1] - oy) * d1[1]
                chamfer.append((ox + t * d1[0], oy + t * d1[1]))
            else:
                t = (c2 - (n2[0] * ox + n2[1] * oy)) / denom
                chamfer.append((ox + t * d1[0], oy + t * d1[1]))
        rings = [(chamfer, z0), (pts, z0 + b), (pts, z1 - b), (chamfer, z1)]
    else:
        rings = [(pts, z0), (pts, z1)]

    ring_index = []
    for (ring_pts, z) in rings:
        base = len(verts)
        for (x, y) in ring_pts:
            verts.append((x, y, z))
        ring_index.append(list(range(base, base + len(ring_pts))))

    nr = len(rings)
    for k in range(nr - 1):
        e0, e1 = ring_index[k], ring_index[k + 1]
        for i in range(m):
            faces.append((e0[i], e0[(i + 1) % m], e1[(i + 1) % m], e1[i]))
    # caps: bottom ring reversed, top ring as-is (global orientation fixes it)
    faces.append(tuple(reversed(ring_index[0])))
    faces.append(tuple(ring_index[-1]))
    return _finalize(name, verts, faces)


# --------------------------------------------------------------------------
# editing functions
# --------------------------------------------------------------------------

def _uv_basis(n):
    """Two unit vectors spanning the plane perpendicular to the unit n."""
    if abs(n[0]) <= abs(n[1]) and abs(n[0]) <= abs(n[2]):
        c = (1.0, 0.0, 0.0)
    elif abs(n[1]) <= abs(n[2]):
        c = (0.0, 1.0, 0.0)
    else:
        c = (0.0, 0.0, 1.0)
    e1 = _norm(_cross(c, n))
    e2 = _norm(_cross(n, e1))
    return e1, e2


def _uv_proj(p, e1, e2):
    return (p[0] * e1[0] + p[1] * e1[1] + p[2] * e1[2],
            p[0] * e2[0] + p[1] * e2[1] + p[2] * e2[2])


def _uv_face_normal(a, b, c):
    w = _cross(_sub(b, a), _sub(c, a))
    length = _length(w)
    if length < 1e-15:
        return None
    return (w[0] / length, w[1] / length, w[2] / length)


def _uv_islands(face_count, edge_uses, normals):
    """Group faces into islands: two faces sharing an edge stay in the same
    island while the angle between their normals is at most 45 degrees, so
    flat or gently curved neighbourhoods remain connected like a hand unwrap
    keeps them together."""
    parent = list(range(face_count))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    limit = math.cos(math.radians(45.0)) - 1e-6
    for uses in edge_uses.values():
        if len(uses) == 2:
            f0, f1 = uses
            n0, n1 = normals[f0], normals[f1]
            if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] >= limit:
                ra, rb = find(f0), find(f1)
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for f in range(face_count):
        groups.setdefault(find(f), []).append(f)
    return [groups[k] for k in sorted(groups)]


def _uv_path(parent, a, b):
    """Vertex chain from a to b following BFS parents (b first)."""
    chain = []
    v = b
    while v != -1:
        chain.append(v)
        if v == a:
            break
        v = parent[v]
    return chain


def _uv_chain_edges(chain):
    edges = set()
    for i in range(len(chain) - 1):
        x, y = chain[i], chain[i + 1]
        edges.add((x, y) if x < y else (y, x))
    return edges


def _uv_island_cuts(island, polys, verts3, edge_uses):
    """Seam edges to cut in one curved island so that its chart is a single
    disk: a closed island (no boundary) gets a slit along a shortest path
    between two far-apart vertices, plus a second slit when it is
    torus-like (chi <= 0); an island whose boundary has several loops (a
    tube band, a bevel ring) gets one cut path connecting the loops."""
    from collections import defaultdict, deque

    vset = set()
    for fi in island:
        vset.update(polys[fi])
    vset = sorted(vset)

    edge_count = defaultdict(int)
    for fi in island:
        pv = polys[fi]
        k = len(pv)
        for i in range(k):
            x, y = pv[i], pv[(i + 1) % k]
            edge_count[(x, y) if x < y else (y, x)] += 1
    closed = all(cnt == 2 for cnt in edge_count.values())

    vadj = defaultdict(set)
    for (x, y) in edge_count:
        vadj[x].add(y)
        vadj[y].add(x)

    def bfs(src):
        parent = {src: -1}
        dist = {src: 0}
        queue = deque([src])
        far = src
        while queue:
            v = queue.popleft()
            for w in sorted(vadj[v]):
                if w not in parent:
                    parent[w] = v
                    dist[w] = dist[v] + 1
                    queue.append(w)
                    if dist[w] > dist[far]:
                        far = w
        return parent, dist, far

    cuts = set()
    if closed:
        cx = sum(verts3[v][0] for v in vset) / len(vset)
        cy = sum(verts3[v][1] for v in vset) / len(vset)
        cz = sum(verts3[v][2] for v in vset) / len(vset)
        v0 = max(vset, key=lambda v: ((verts3[v][0] - cx) ** 2
                                      + (verts3[v][1] - cy) ** 2
                                      + (verts3[v][2] - cz) ** 2, -v))
        parent, _dist, v1 = bfs(v0)
        cuts.update(_uv_chain_edges(_uv_path(parent, v0, v1)))
        chi = len(vset) - len(edge_count) + len(island)
        if chi <= 0:
            # torus-like: one slit does not open it up.  Add a second slit
            # from v0 to the vertex farthest (in hops) from the first path.
            dpath = {v: 0 for v in _uv_path(parent, v0, v1)}
            queue = deque(sorted(dpath))
            while queue:
                v = queue.popleft()
                for w in sorted(vadj[v]):
                    if w not in dpath:
                        dpath[w] = dpath[v] + 1
                        queue.append(w)
            v2 = max(vset, key=lambda v: (dpath[v], -v))
            cuts.update(_uv_chain_edges(_uv_path(parent, v0, v2)))

    if not closed:
        # open island: when the boundary has several loops (both rims of a
        # tube band, both rims of a bevel ring), connect the loops with cut
        # paths so the chart becomes a single disk
        badj = defaultdict(set)
        for (x, y), cnt in edge_count.items():
            if cnt == 1:
                badj[x].add(y)
                badj[y].add(x)
        if badj:
            seen_b = set()
            reps = []
            for v in vset:
                if v in badj and v not in seen_b:
                    reps.append(v)
                    seen_b.add(v)
                    stack = [v]
                    while stack:
                        g = stack.pop()
                        for h in badj[g]:
                            if h not in seen_b:
                                seen_b.add(h)
                                stack.append(h)
            if len(reps) > 1:
                parent0, _d0, _f0 = bfs(reps[0])
                for rep in reps[1:]:
                    cuts.update(_uv_chain_edges(
                        _uv_path(parent0, reps[0], rep)))
    return cuts


def _uv_rigid_chart(polys, verts3, face_list, cuts):
    """Locally isometric BFS unfold of one piece (trilateration, each new
    triangle folded away from its parent).  Overlaps may remain where the
    surface cannot flatten; the values are only used as the chart's
    boundary conditions and starting point.  Returns a dict of local-vertex
    index -> complex UV."""
    from collections import defaultdict, deque

    vmap = {}
    vlist = []
    tris = []
    for fi in face_list:
        pv = polys[fi]
        k = len(pv)
        for t in range(1, k - 1):
            idx = []
            for v in (pv[0], pv[t], pv[t + 1]):
                if v not in vmap:
                    vmap[v] = len(vlist)
                    vlist.append(v)
                idx.append(vmap[v])
            tris.append(tuple(idx))
    n_v = len(vlist)
    if n_v == 0:
        return {}

    tedges = defaultdict(list)
    for ti, (a, b, c) in enumerate(tris):
        for (x, y) in ((a, b), (b, c), (c, a)):
            tedges[(x, y) if x < y else (y, x)].append(ti)
    adj = defaultdict(list)
    for key, tls in tedges.items():
        if len(tls) == 2 and key not in cuts:
            adj[tls[0]].append(tls[1])
            adj[tls[1]].append(tls[0])

    uv = [None] * n_v
    placed = [False] * len(tris)
    for t0 in range(len(tris)):
        if placed[t0]:
            continue
        a, b, c = tris[t0]
        pa, pb, pc = (verts3[vlist[a]], verts3[vlist[b]],
                      verts3[vlist[c]])
        n = _uv_face_normal(pa, pb, pc)
        placed[t0] = True
        if n is None:
            continue
        e1, e2 = _uv_basis(n)
        uv[a] = _uv_proj(pa, e1, e2)
        uv[b] = _uv_proj(pb, e1, e2)
        uv[c] = _uv_proj(pc, e1, e2)
        queue = deque([t0])
        while queue:
            t = queue.popleft()
            va, vb, vc = tris[t]
            for tn in adj[t]:
                if placed[tn]:
                    continue
                xa, yb, zc = tris[tn]
                tvset = (xa, yb, zc)
                shared = None
                for (x, y) in ((va, vb), (vb, vc), (vc, va)):
                    if x in tvset and y in tvset:
                        shared = (x, y)
                        break
                if shared is None:
                    continue
                x, y = shared
                w = next(v for v in tvset if v != x and v != y)
                if uv[w] is not None:
                    placed[tn] = True
                    continue
                p_x, p_y = uv[y], uv[x]
                ex, ey = p_y[0] - p_x[0], p_y[1] - p_x[1]
                elen = math.hypot(ex, ey)
                if elen < 1e-12:
                    continue
                pa3 = (verts3[vlist[w]], verts3[vlist[y]],
                       verts3[vlist[x]])
                dx3 = _dist(pa3[0], pa3[1])
                dy3 = _dist(pa3[0], pa3[2])
                aa = dx3 * dx3
                bb = dy3 * dy3
                along = (aa - bb + elen * elen) / (2.0 * elen)
                h2 = aa - along * along
                h = math.sqrt(h2) if h2 > 0.0 else 0.0
                ux, uy = ex / elen, ey / elen
                third = next(v for v in (va, vb, vc) if v != x and v != y)
                tx, ty = uv[third]
                cross_t = ex * (ty - p_x[1]) - ey * (tx - p_x[0])
                sgn = -1.0 if cross_t > 0.0 else 1.0
                placed[tn] = True
                uv[w] = (p_x[0] + along * ux - sgn * h * uy,
                         p_x[1] + along * uy + sgn * h * ux)
                queue.append(tn)
    return {i: complex(uv[i][0], uv[i][1]) if uv[i] is not None
            else complex(0.0, 0.0) for i in range(n_v)}


def _uv_lscm(face_list, polys, loops_per_face, verts3, edge_uses, cuts):
    """Conformal chart for one face-connected piece of a curved island.

    The chart minimises a least-squares conformal energy (every triangle
    should map onto a triangle similar to its 3D shape, measured by the
    deviation of the map's Jacobian from a scaled rotation) over the UV
    positions of the piece's interior vertices.  The boundary vertices are
    held at a locally isometric rigid-unfold chart, which fixes the gauge
    and keeps the chart filling its seam outline instead of collapsing.
    Angles may compress locally where the surface cannot flatten (inside
    a bend, at a pinch), which keeps the chart overlap-free where a rigid
    unfold could not be.  Solved with conjugate gradients over numpy
    arrays.  Returns one piece: [(face, [(loop, uv)])]."""
    import numpy as np
    from collections import defaultdict, deque

    vmap = {}
    vlist = []
    tri_faces = []
    tri_loops = []
    tri_verts = []
    for fi in face_list:
        pv = polys[fi]
        lp = loops_per_face[fi]
        k = len(pv)
        for t in range(1, k - 1):
            idx = []
            for v in (pv[0], pv[t], pv[t + 1]):
                if v not in vmap:
                    vmap[v] = len(vlist)
                    vlist.append(v)
                idx.append(vmap[v])
            tri_faces.append(fi)
            tri_loops.append((lp[0], lp[t], lp[t + 1]))
            tri_verts.append(tuple(idx))
    n_v = len(vlist)
    p3 = np.array([verts3[v] for v in vlist], dtype=float)

    # piece adjacency and boundary vertices
    pset = set(face_list)
    fadj = defaultdict(set)
    edge_in_piece = defaultdict(int)
    for fi in face_list:
        pv = polys[fi]
        k = len(pv)
        for i in range(k):
            x, y = pv[i], pv[(i + 1) % k]
            key = (x, y) if x < y else (y, x)
            edge_in_piece[key] += 1
            uses = edge_uses.get(key)
            if uses is not None and len(uses) == 2:
                f0, f1 = uses
                if f0 in pset and f1 in pset and f0 != f1:
                    fadj[f0].add(f1)
                    fadj[f1].add(f0)
    boundary_v = set()
    for (x, y), cnt in edge_in_piece.items():
        if cnt == 1 or (x, y) in cuts:
            boundary_v.add(x)
            boundary_v.add(y)

    # rigid unfold for the boundary conditions
    rigid = _uv_rigid_chart(polys, verts3, face_list, cuts)
    z_rigid = np.array([rigid.get(i, 0.0 + 0.0j) for i in range(n_v)])

    if n_v < 3:
        return [[(fi, [(li, (float(z_rigid[vmap[v]].real),
                             float(z_rigid[vmap[v]].imag)))
                       for li, v in zip(loops_per_face[fi], polys[fi])])
                 for fi in sorted(set(tri_faces))]]
    # the rigid chart is only a weak anchor (it may fold where the surface
    # cannot flatten); the conformal energy does the real work
    free = np.arange(n_v)
    n_free = n_v

    # triangle data in each triangle's own plane basis
    Ia = np.array([tv[0] for tv in tri_verts], dtype=int)
    Ja = np.array([tv[1] for tv in tri_verts], dtype=int)
    Ka = np.array([tv[2] for tv in tri_verts], dtype=int)
    ei = p3[Ja] - p3[Ia]
    ek = p3[Ka] - p3[Ia]
    la = np.sqrt((ei * ei).sum(axis=1))
    f1 = ei / np.maximum(la, 1e-300)[:, None]
    dpar = (ek * f1).sum(axis=1)
    f2 = ek - dpar[:, None] * f1
    lf2 = np.sqrt((f2 * f2).sum(axis=1))
    ok = (la > 1e-12) & (lf2 > 1e-12)
    Ia, Ja, Ka = Ia[ok], Ja[ok], Ka[ok]
    e1x = la[ok]
    e1y = np.zeros(len(Ia))
    e2x = dpar[ok]
    e2y = lf2[ok]
    det = e1x * e2y - e1y * e2x
    good = np.abs(det) > 1e-24
    Ia, Ja, Ka = Ia[good], Ja[good], Ka[good]
    e1x, e1y = e1x[good], e1y[good]
    e2x, e2y = e2x[good], e2y[good]
    det = det[good]
    # E_inv = [[e2y, -e2x], [0, e1x]] / det  (E = [[e1x, e2x], [e1y, e2y]])
    i00 = e2y / det
    i01 = -e2x / det
    i10 = np.zeros(len(Ia))
    i11 = e1x / det
    w = np.ones(len(Ia))

    z = z_rigid.copy()

    def grad_free(q):
        z[free] = q[:n_free] + 1j * q[n_free:]
        zx = z.real
        zy = z.imag
        z00 = zx[Ja] - zx[Ia]
        z01 = zx[Ka] - zx[Ia]
        z10 = zy[Ja] - zy[Ia]
        z11 = zy[Ka] - zy[Ia]
        m1 = z00 * i01 + z01 * i11 + z10 * i00 + z11 * i10
        m2 = z10 * i01 + z11 * i11 - z00 * i00 - z01 * i10
        d00 = 4.0 * w * (m1 * i01 - m2 * i00)
        d01 = 4.0 * w * (m1 * i11 - m2 * i10)
        d10 = 4.0 * w * (m1 * i00 + m2 * i01)
        d11 = 4.0 * w * (m1 * i10 + m2 * i11)
        gx = (np.bincount(Ja, d00, n_v) - np.bincount(Ia, d00, n_v)
              + np.bincount(Ka, d01, n_v) - np.bincount(Ia, d01, n_v))
        gy = (np.bincount(Ja, d10, n_v) - np.bincount(Ia, d10, n_v)
              + np.bincount(Ka, d11, n_v) - np.bincount(Ia, d11, n_v))
        return np.concatenate((gx[free], gy[free]))

    q = np.concatenate((z_rigid[free].real, z_rigid[free].imag))

    def scale_mode(qv):
        # the chart's overall scale mode: z -> lambda * z around the
        # centroid; CG directions are projected off it so the chart keeps
        # the rigid chart's spread instead of collapsing to a point
        zv = qv[:n_free] + 1j * qv[n_free:]
        zc = zv - zv.mean()
        return np.concatenate((zc.real, zc.imag))

    g = grad_free(q)
    g0 = float(math.sqrt(g @ g))
    if g0 > 0.0:
        d = -g
        ms = scale_mode(q)
        mm = float(ms @ ms)
        if mm > 0.0:
            d -= (float(d @ ms) / mm) * ms
        dg = float(g @ g)
        tol2 = (1e-7 * g0) ** 2
        for _ in range(800):
            vd = d[:n_free] + 1j * d[n_free:]
            h = grad_free(np.concatenate((q[:n_free] + vd.real,
                                          q[n_free:] + vd.imag)))
            hv = h - g
            dhd = float(d @ hv)
            if dhd <= 0.0:
                break
            alpha = dg / dhd
            q += alpha * d
            g = g + alpha * hv
            dg_new = float(g @ g)
            if dg_new < tol2:
                break
            d = -g + (dg_new / dg) * d
            dg = dg_new
            ms = scale_mode(q)
            mm = float(ms @ ms)
            if mm > 0.0:
                d -= (float(d @ ms) / mm) * ms
    z[free] = q[:n_free] + 1j * q[n_free:]

    out = {}
    for ti in range(len(tri_faces)):
        fi = tri_faces[ti]
        lp = tri_loops[ti]
        tv = tri_verts[ti]
        entry = out.setdefault(fi, [])
        for li, vi in zip(lp, tv):
            entry.append((li, (float(z[vi].real), float(z[vi].imag))))
    return [[(fi, out[fi]) for fi in sorted(out)]]


def _uv_island_pieces(island, polys, loops_per_face, verts3, normals,
                      pareas, edge_uses):
    """UV pieces for one island.  A flat island (every normal within 35
    degrees of the area-weighted mean) is projected onto its best-fit
    plane; a curved island is cut into seam-free pieces and unfolded."""
    from collections import defaultdict

    total = 0.0
    nsum = [0.0, 0.0, 0.0]
    for fi in island:
        n = normals[fi]
        a = pareas[fi]
        total += a
        nsum[0] += n[0] * a
        nsum[1] += n[1] * a
        nsum[2] += n[2] * a
    if total > 0.0 and _length(nsum) > 1e-9 * total:
        nmean = _norm(tuple(nsum))
        limit = math.cos(math.radians(35.0))
        flat = all(normals[fi][0] * nmean[0] + normals[fi][1] * nmean[1]
                   + normals[fi][2] * nmean[2] >= limit for fi in island)
        if flat:
            e1, e2 = _uv_basis(nmean)
            vset = set()
            for fi in island:
                vset.update(polys[fi])
            cx = sum(verts3[v][0] for v in vset) / len(vset)
            cy = sum(verts3[v][1] for v in vset) / len(vset)
            cz = sum(verts3[v][2] for v in vset) / len(vset)
            proj = {}
            for v in vset:
                d = _sub(verts3[v], (cx, cy, cz))
                proj[v] = _uv_proj(d, e1, e2)
            return [[(fi, [(li, proj[vi])
                           for li, vi in zip(loops_per_face[fi], polys[fi])])
                     for fi in island]]

    cuts = _uv_island_cuts(island, polys, verts3, edge_uses)

    # components connected through edges that are not cuts; only faces of
    # this island take part (a rim edge also touches faces of another island)
    iset = set(island)
    fadj = defaultdict(set)
    for fi in island:
        pv = polys[fi]
        k = len(pv)
        for i in range(k):
            x, y = pv[i], pv[(i + 1) % k]
            key = (x, y) if x < y else (y, x)
            if key in cuts:
                continue
            uses = edge_uses.get(key)
            if uses is not None and len(uses) == 2 \
                    and uses[0] in iset and uses[1] in iset:
                f0, f1 = uses
                fadj[f0].add(f1)
                fadj[f1].add(f0)
    seen = set()
    comps = []
    for fi in sorted(island):
        if fi in seen:
            continue
        seen.add(fi)
        stack = [fi]
        comp = []
        while stack:
            g = stack.pop()
            comp.append(g)
            for h in fadj[g]:
                if h not in seen:
                    seen.add(h)
                    stack.append(h)
        comps.append(sorted(comp))

    pieces = []
    for comp in comps:
        pieces.extend(_uv_lscm(comp, polys, loops_per_face, verts3,
                               edge_uses, cuts))
    return pieces


def unwrap(obj, margin=0.01):
    """Give obj a UV map named ``UVMap``: all UVs inside 0..1, no overlapping
    faces, no zero-area UV faces.  Returns obj.

    Neighbouring faces whose normals differ by at most 45 degrees stay
    connected in the UV map, so a rounded box, cylinder, capsule, torus,
    pipe or lathe unfolds into a few islands, not one per face.  Flat
    islands are projected onto their best-fit plane; curved islands are
    unfolded triangle by triangle keeping every triangle rigid, with seam
    cuts where a closed or pinched island would otherwise overlap itself.
    All islands share one uniform scale, so the texel density is the same
    across the whole object.  Deterministic, no operator context."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    mesh = obj.data
    m = _num(margin, "margin")
    if not (0.0 <= m < 0.5):
        raise ValueError("margin must be in [0, 0.5)")

    layer = None
    for l in mesh.uv_layers:
        if l.name == "UVMap":
            layer = l
            break
    if layer is None:
        layer = mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = layer

    n = len(mesh.polygons)
    if n == 0:
        mesh.update()
        return obj

    verts = mesh.vertices
    verts3 = [(v.co[0], v.co[1], v.co[2]) for v in verts]
    polys = [list(p.vertices) for p in mesh.polygons]
    loops_per_face = [list(p.loop_indices) for p in mesh.polygons]
    normals = [tuple(p.normal) for p in mesh.polygons]
    pareas = [p.area for p in mesh.polygons]

    edge_uses = {}
    for fi, pv in enumerate(polys):
        k = len(pv)
        for i in range(k):
            x, y = pv[i], pv[(i + 1) % k]
            edge_uses.setdefault((x, y) if x < y else (y, x), []).append(fi)

    islands = _uv_islands(n, edge_uses, normals)
    pieces = []
    for isl in islands:
        pieces.extend(_uv_island_pieces(isl, polys, loops_per_face, verts3,
                                        normals, pareas, edge_uses))

    # pack the pieces into 0..1 with one uniform scale (shelf packing)
    boxes = []
    for piece in pieces:
        us = []
        vs = []
        for (_fi, loops) in piece:
            for (_li, uv) in loops:
                us.append(uv[0])
                vs.append(uv[1])
        boxes.append((min(us), min(vs), max(us), max(vs)))

    order = sorted(range(len(pieces)),
                   key=lambda i: (-(boxes[i][3] - boxes[i][1]),
                                  -(boxes[i][2] - boxes[i][0]), i))
    shift = {}
    x = 0.0
    y = 0.0
    row_h = 0.0
    used_w = 0.0
    for i in order:
        x0, y0, x1, y1 = boxes[i]
        w = x1 - x0
        h = y1 - y0
        if x > 0.0 and x + w + m > 1.0:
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
    used_w = max(used_w, 1e-12)
    used_h = max(used_h, 1e-12)
    avail = 1.0 - 2.0 * m
    s = min(1.0, avail / used_w, avail / used_h)
    ox = 0.5 * (1.0 - s * used_w)
    oy = 0.5 * (1.0 - s * used_h)
    for pi, piece in enumerate(pieces):
        dx, dy = shift[pi]
        for (_fi, loops) in piece:
            for (li, (u, v)) in loops:
                layer.data[li].uv = (ox + s * (u + dx), oy + s * (v + dy))
    mesh.update()
    return obj


def inset_panel(obj, face_normal, inset, depth):
    """On the largest flat face region pointing along ``face_normal``, inset
    the border by ``inset`` and push the inner part in by ``depth`` (negative
    depth raises it).  The mesh stays closed and manifold.  Returns obj."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    n_target = _vec3(face_normal, "face_normal")
    n_target = _norm(n_target)
    w = _positive(inset, "inset")
    dep = _num(depth, "depth")
    if dep == 0.0:
        raise ValueError("depth must not be zero")

    mesh = obj.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.normal_update()

        coords = [v.co for v in bm.verts]
        scale = 1.0
        if coords:
            xs = [c.x for c in coords]
            ys = [c.y for c in coords]
            zs = [c.z for c in coords]
            scale = max(1e-9, math.dist((min(xs), min(ys), min(zs)),
                                        (max(xs), max(ys), max(zs))))
        tol_plane = 1e-6 * scale

        visited = [False] * len(bm.faces)
        regions = []
        for fi in range(len(bm.faces)):
            if visited[fi]:
                continue
            f = bm.faces[fi]
            nf = f.normal
            if nf.dot(n_target) < 0.99:
                visited[fi] = True
                continue
            stack = [fi]
            visited[fi] = True
            region = []
            while stack:
                gi = stack.pop()
                region.append(gi)
                g = bm.faces[gi]
                gc = g.calc_center_median()
                gh = nf.dot(gc)
                for loop in g.loops:
                    for lf in loop.edge.link_faces:
                        li = lf.index
                        if visited[li]:
                            continue
                        if lf.normal.dot(nf) < 0.999999:
                            continue
                        if abs(nf.dot(lf.calc_center_median()) - gh) >= tol_plane:
                            continue
                        visited[li] = True
                        stack.append(li)
            area = sum(bm.faces[i].calc_area() for i in region)
            regions.append((area, region))

        if not regions:
            raise ValueError("no flat face region pointing along face_normal")
        # largest region; ties go to the first found (deterministic)
        best_area, region = max(regions, key=lambda r: r[0])
        region_set = set(region)
        # keep face references now: creating new geometry invalidates the
        # bmesh index table
        region_faces = [bm.faces[fi] for fi in region]

        # boundary of the region: edges used by exactly one region face,
        # with the face-order direction and the in-plane inward direction
        adj = {}
        corner_in = {}
        for fi in region:
            f = bm.faces[fi]
            for loop in f.loops:
                e = loop.edge
                n_in = 0
                for lf in e.link_faces:
                    if lf.index in region_set:
                        n_in += 1
                if n_in != 1:
                    continue
                v0 = loop.vert
                v1 = loop.link_loop_next.vert
                edir = v1.co - v0.co
                l = edir.length
                if l < 1e-12:
                    continue
                edir = edir / l
                inward = f.normal.cross(edir)
                inward.normalize()
                if v0.index in adj:
                    raise ValueError("region boundary is not a simple loop")
                adj[v0.index] = v1.index
                corner_in.setdefault(v0.index, []).append(inward)
                corner_in.setdefault(v1.index, []).append(inward)
        if not adj:
            raise ValueError("region has no boundary")

        # walk the boundary loop(s); holes are not supported
        loops = []
        seen = set()
        for start in sorted(adj):
            if start in seen:
                continue
            loop = []
            v = start
            while v not in seen:
                seen.add(v)
                loop.append(v)
                v = adj[v]
            loops.append(loop)
        if len(loops) > 1:
            raise ValueError("region boundary has holes")
        loop = loops[0]

        nf = region_faces[0].normal.copy()
        nf.normalize()
        # offset the boundary vertices inward by w.  Corners are mitered:
        # the offset runs along the bisector of the two inward directions,
        # scaled so the border keeps the same width on both edges.
        bm.verts.ensure_lookup_table()
        old_of = {v: bm.verts[v] for v in loop}
        new_of = {}
        order = []
        for v in loop:
            ins = corner_in[v]
            if len(ins) > 2:
                raise ValueError("region boundary corner with more than "
                                 "two edges")
            if len(ins) == 1:
                offset = ins[0] * w
            else:
                ssum = ins[0] + ins[1]
                nsum = ssum.length
                if nsum < 1e-9:
                    offset = ins[0] * w
                else:
                    offset = ssum * (2.0 * w / (nsum * nsum))
            nv = bm.verts.new(old_of[v].co + offset)
            new_of[v] = nv
            order.append(nv)

        k = len(loop)
        for i in range(k):
            a = loop[i]
            b = loop[(i + 1) % k]
            bm.faces.new((old_of[a], old_of[b], new_of[b], new_of[a]))
        inner = bm.faces.new(tuple(order))
        if inner.normal.dot(nf) < 0.0:
            inner.normal_flip()

        # remove the old region faces and the edges left over around them
        for f in region_faces:
            bm.faces.remove(f)
        dead = [e for e in bm.edges if not e.link_faces]
        for e in dead:
            bm.edges.remove(e)

        # push the inner panel along -nf by dep (negative dep raises it)
        for nv in order:
            nv.co = nv.co - nf * dep

        bm.normal_update()
        bm.to_mesh(mesh)
    finally:
        bm.free()

    mesh.update()
    unwrap(obj)
    return obj


def mirror_x(name, obj):
    """New object mirrored across the world plane x = 0, taking obj's world
    transform into account.  Normals still point outward; obj is unchanged
    and keeps its UVs."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    src = obj.data
    W = obj.matrix_world
    verts = []
    for v in src.vertices:
        p = W @ v.co
        verts.append((-p.x, p.y, p.z))
    faces = []
    uvs_per_face = []
    face_mat = []
    layer = None
    for l in src.uv_layers:
        if l.name == "UVMap":
            layer = l
            break
    for p in src.polygons:
        faces.append(tuple(p.vertices))
        face_mat.append(p.material_index)
        if layer is not None:
            uvs_per_face.append([tuple(layer.data[li].uv) for li in p.loop_indices])

    # mirroring reverses orientation: flip faces (and their UV loops
    # together) when the mirrored solid winds inwards
    if _signed_volume(verts, faces) < 0.0:
        faces = [tuple(reversed(f)) for f in faces]
        uvs_per_face = [u[::-1] for u in uvs_per_face]

    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    out = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(out)

    # materials and UVs (kept from the source, per loop)
    for slot in obj.material_slots:
        mesh.materials.append(slot.material)
    for p, mi in zip(mesh.polygons, face_mat):
        p.material_index = mi
    if layer is not None:
        out_layer = mesh.uv_layers.new(name="UVMap")
        li = 0
        for p, uvs in zip(mesh.polygons, uvs_per_face):
            for uv in uvs:
                out_layer.data[li].uv = uv
                li += 1

    return out


def join(name, objs):
    """New object with all meshes merged in world space (transforms applied,
    including rotated, non-uniform and negative scale; normals still outward),
    keeping materials per face and the UVs.  The source objects are removed."""
    try:
        objs = list(objs)
    except TypeError:
        raise ValueError("objs must be a sequence of mesh objects")
    if not objs:
        raise ValueError("join needs at least one object")
    for ob in objs:
        if getattr(ob, "type", None) != 'MESH':
            raise ValueError("join needs mesh objects")
        if ob.matrix_world.determinant() == 0.0:
            raise ValueError("object has a singular transform")

    verts = []
    faces = []
    face_mat = []
    face_uv = []
    src_meshes = []

    # material list (deduplicated by material data-block name)
    mats = []
    mat_index_of = {}
    per_obj_slot_map = []
    for ob in objs:
        smap = []
        for slot in ob.material_slots:
            mat = slot.material
            key = mat.name if mat is not None else None
            if key not in mat_index_of:
                mat_index_of[key] = len(mats)
                mats.append(mat)
            smap.append(mat_index_of[key])
        per_obj_slot_map.append(smap)

    for k_ob, ob in enumerate(objs):
        src_meshes.append(ob.data)
        M = ob.matrix_world
        flip = M.determinant() < 0.0
        base_v = len(verts)
        for v in ob.data.vertices:
            p = M @ v.co
            verts.append((p.x, p.y, p.z))
        layer = None
        for l in ob.data.uv_layers:
            if l.name == "UVMap":
                layer = l
                break
        slot_map = per_obj_slot_map[k_ob]
        for p in ob.data.polygons:
            vs = list(p.vertices)
            if flip:
                vs = vs[::-1]
            faces.append(tuple(base_v + i for i in vs))
            mi = p.material_index
            face_mat.append(slot_map[mi] if mi < len(slot_map) else 0)
            if layer is not None:
                face_uv.append([tuple(layer.data[li].uv) for li in p.loop_indices])
            else:
                face_uv.append(None)

    # make every separate part outward-facing: components are found by shared
    # vertices, and a component whose signed volume is negative gets all its
    # faces (and their UV loops) reversed
    from collections import defaultdict, deque
    vert_faces = defaultdict(set)
    for fi, f in enumerate(faces):
        for vi in f:
            vert_faces[vi].add(fi)
    comp_of = [None] * len(faces)
    comps = []
    for fi in range(len(faces)):
        if comp_of[fi] is not None:
            continue
        cid = len(comps)
        comp_faces = []
        q = deque([fi])
        comp_of[fi] = cid
        while q:
            g = q.popleft()
            comp_faces.append(g)
            for vi in faces[g]:
                for h in vert_faces[vi]:
                    if comp_of[h] is None:
                        comp_of[h] = cid
                        q.append(h)
        comps.append(comp_faces)
    for comp_faces in comps:
        if _signed_volume(verts, [faces[g] for g in comp_faces]) < 0.0:
            for g in comp_faces:
                faces[g] = tuple(reversed(faces[g]))
                if face_uv[g] is not None:
                    face_uv[g] = face_uv[g][::-1]

    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    out = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(out)

    for mat in mats:
        mesh.materials.append(mat)
    # per-face material index
    for p, mi in zip(mesh.polygons, face_mat):
        p.material_index = mi

    # UVs (kept from the sources, per loop; missing UVs become (0, 0))
    out_layer = mesh.uv_layers.new(name="UVMap")
    li = 0
    for p, uvs in zip(mesh.polygons, face_uv):
        for j in range(len(p.vertices)):
            uv = uvs[j] if (uvs is not None and j < len(uvs)) else (0.0, 0.0)
            out_layer.data[li].uv = uv
            li += 1

    # remove the source objects and their orphaned meshes
    for ob in objs:
        bpy.data.objects.remove(ob)
    for m in src_meshes:
        if m.users == 0:
            bpy.data.meshes.remove(m)
    return out


def shade_smooth(obj, angle_deg=35.0):
    """Smooth shading with hard edges above ``angle_deg``, stored as the
    ``sharp_edge`` attribute so it survives export to glTF."""
    if getattr(obj, "type", None) != 'MESH':
        raise ValueError("obj must be a mesh object")
    a = _num(angle_deg, "angle_deg")
    if not (0.0 <= a <= 180.0):
        raise ValueError("angle_deg must be in [0, 180]")
    mesh = obj.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        for f in bm.faces:
            f.smooth = True
        thresh = math.radians(a)
        for e in bm.edges:
            try:
                ang = e.calc_face_angle()
            except ValueError:
                continue  # wire or boundary edge: no angle to compare
            if ang > thresh + 1e-6:
                e.smooth = False  # sharp edge (exports to glTF)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return obj