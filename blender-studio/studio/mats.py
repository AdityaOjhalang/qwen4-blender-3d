"""Procedural PBR materials built only from shader nodes (no image files).

Seven kinds: ``painted_metal``, ``bare_metal``, ``dark_metal``, ``rubber``,
``visor``, ``glow`` and ``hazard``.  ``make(kind, name=None, seed=0,
**params)`` returns a ``bpy.types.Material``; the same kind, params, seed and
name give the same material (it is cached, so node groups never pile up).

Patterns are glued to the surface: every texture samples a rest-pose position
that ``prepare(obj)`` stores on the mesh as attributes, so the pattern moves
with the mesh (armature bending, object transforms) and never swims.  Pattern
sizes are in metres of rest-pose position, so they do not stretch with object
size and there are no UV seams (UVs are not used at all).

``prepare(obj)`` must be called once on a finished mesh in its rest pose.
It stores four attributes on the mesh:

``mats_rest``  FLOAT_VECTOR, rest-pose local coordinates (texture space),
``mats_ok``    FLOAT, 1.0 where the mesh was prepared (materials fall back to
               object coordinates when it is missing),
``mats_curv``  FLOAT, per-vertex mean signed dihedral angle in radians
               (positive on convex edges, negative in crevices, ~0 on flat
               areas): drives dirt in crevices,
``mats_edge``  FLOAT, per-corner (per loop) paint-wear drive: a corner of a
               face that is small next to a much bigger neighbour across a
               gently convex edge (a bevel strip, a corner, a worn edge)
               gets ~1, the big flat faces sharing those corners get 0.
               Only the two faces meeting at the corner are used, so the
               value never depends on other parts of the mesh, whatever the
               bevel width or segment count.  Drives paint wear.

Only ``bpy`` is used; no selection, mode or active object dependencies.
"""

import math

import bmesh
import bpy

__all__ = ["make", "prepare", "KINDS"]

KINDS = ("painted_metal", "bare_metal", "dark_metal", "rubber",
         "visor", "glow", "hazard")

_ATTR_REST = "mats_rest"
_ATTR_OK = "mats_ok"
_ATTR_CURV = "mats_curv"
_ATTR_EDGE = "mats_edge"

_BARE = (0.48, 0.49, 0.51)          # bare metal revealed under paint
_CACHE = {}                          # key -> Material


# ------------------------------------------------------------------ helpers
def _seed_w(seed):
    """A 4D-noise W offset that differs clearly between seeds."""
    return 0.37 + (seed * 97.13) % 211.0


def _num(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {v!r}")
    if not math.isfinite(x):
        raise ValueError(f"{what} must be finite, got {v!r}")
    return x


def _int(v, what):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{what} must be an int, got {v!r}")
    return v


def _color3(v, what):
    try:
        seq = list(v)
    except TypeError:
        raise ValueError(f"{what} must be a sequence of 3 numbers, got {v!r}")
    if len(seq) != 3:
        raise ValueError(f"{what} must have exactly 3 components, got {len(seq)}")
    out = []
    for c in seq:
        x = _num(c, f"{what} component")
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"{what} components must be in [0, 1], got {x!r}")
        out.append(x)
    return tuple(out)


def _n(nt, type_id, **props):
    node = nt.nodes.new(type_id)
    for k, v in props.items():
        setattr(node, k, v)
    return node


def _link(nt, src, dst):
    """Link a source socket to ``dst``, or assign a constant to its default."""
    if src is None:
        return
    if hasattr(src, 'is_output'):
        nt.links.new(src, dst)
    elif dst.type == 'RGBA' and len(src) == 3:
        dst.default_value = (src[0], src[1], src[2], 1.0)
    else:
        dst.default_value = src


def _math(nt, op, a, b=None):
    node = _n(nt, 'ShaderNodeMath', operation=op)
    _link(nt, a, node.inputs[0])
    if b is not None:
        if hasattr(b, 'is_output'):
            _link(nt, b, node.inputs[1])
        else:
            node.inputs[1].default_value = float(b)
    return node.outputs['Value']


def _mix(nt, dtype, fac, a, b):
    """ShaderNodeMix; returns the result socket of the given data type."""
    node = _n(nt, 'ShaderNodeMix', data_type=dtype)
    node.clamp_factor = True
    if dtype == 'FLOAT':
        _link(nt, fac, node.inputs[0])
        _link(nt, a, node.inputs[2])
        _link(nt, b, node.inputs[3])
        return node.outputs[0]
    if dtype == 'VECTOR':
        # the vector-mode factor is the FLOAT socket (inputs[0]); the
        # Factor_Vector socket (inputs[1]) is ignored by Cycles, so linking
        # the prepared flag there would silently leave the factor at 0.5 and
        # let object coordinates leak in (patterns would swim under bending)
        _link(nt, fac, node.inputs[0])
        _link(nt, a, node.inputs[4])
        _link(nt, b, node.inputs[5])
        return node.outputs[1]
    if dtype == 'RGBA':
        _link(nt, fac, node.inputs[0])
        _link(nt, a, node.inputs[6])
        _link(nt, b, node.inputs[7])
        return node.outputs[2]
    raise ValueError(f"bad mix data type {dtype!r}")


def _maprange(nt, src, fmin, fmax, tmin, tmax):
    node = _n(nt, 'ShaderNodeMapRange')
    node.clamp = True
    node.inputs['Value'].default_value = 0.0
    _link(nt, src, node.inputs['Value'])
    node.inputs['From Min'].default_value = float(fmin)
    node.inputs['From Max'].default_value = float(fmax)
    node.inputs['To Min'].default_value = float(tmin)
    node.inputs['To Max'].default_value = float(tmax)
    return node.outputs['Result']


def _coords(nt):
    """Surface-locked coordinate vector in metres: the rest position stored by
    ``prepare`` while it exists, else object coordinates (same size, follows
    the object transform but can swim under deformation)."""
    rest = _n(nt, 'ShaderNodeAttribute', attribute_name=_ATTR_REST)
    ok = _n(nt, 'ShaderNodeAttribute', attribute_name=_ATTR_OK)
    tc = _n(nt, 'ShaderNodeTexCoord')
    return _mix(nt, 'VECTOR', ok.outputs['Fac'], tc.outputs['Object'],
                rest.outputs['Vector'])


def _curv(nt):
    node = _n(nt, 'ShaderNodeAttribute', attribute_name=_ATTR_CURV)
    return node.outputs['Fac']


def _edge(nt):
    node = _n(nt, 'ShaderNodeAttribute', attribute_name=_ATTR_EDGE)
    return node.outputs['Fac']


def _noise(nt, vec, scale, w, detail=4.0, roughness=0.5, distortion=0.0):
    node = _n(nt, 'ShaderNodeTexNoise', noise_dimensions='4D')
    _link(nt, vec, node.inputs['Vector'])
    node.inputs['W'].default_value = float(w)
    node.inputs['Scale'].default_value = float(scale)
    node.inputs['Detail'].default_value = float(detail)
    node.inputs['Roughness'].default_value = float(roughness)
    node.inputs['Distortion'].default_value = float(distortion)
    return node.outputs['Fac']


def _bump(nt, bsdf, height, distance, strength):
    node = _n(nt, 'ShaderNodeBump')
    node.inputs['Strength'].default_value = float(strength)
    node.inputs['Distance'].default_value = float(distance)
    _link(nt, height, node.inputs['Height'])
    _link(nt, node.outputs['Normal'], bsdf.inputs['Normal'])


def _bsdf(nt):
    """The single Principled BSDF of the material, linked to the output."""
    bsdf = nt.nodes.get('Principled BSDF')
    if bsdf is None:
        bsdf = _n(nt, 'ShaderNodeBsdfPrincipled')
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'
               and getattr(n, 'is_active_output', True))
    _link(nt, bsdf.outputs['BSDF'], out.inputs['Surface'])
    return bsdf


# ----------------------------------------------------------------- builders
def _wear_layers(nt, V, curv, edge, w):
    """(wear, dirt) float sockets shared by the painted kinds: convex edges
    worn to bare metal in irregular patches, a few larger chips and fine
    scratches on the flats, dirt in crevices.

    ``edge`` is the per-corner wear drive from ``prepare``: ~1 over a bevel
    strip, corner or worn edge and 0 on the flats for any bevel width or
    segment count, so one threshold pair works for every bevel."""
    ew = _maprange(nt, edge, 0.50, 0.56, 0.0, 1.0)
    brk = _maprange(nt, _noise(nt, V, 34.0, w + 3.1, detail=3.0),
                    0.46, 0.60, 0.0, 1.0)
    wear = _math(nt, 'MULTIPLY', ew, brk)
    # a few larger chips on the flats
    chips = _maprange(nt, _noise(nt, V, 14.0, w + 9.9, detail=2.0),
                      0.66, 0.74, 0.0, 1.0)
    # fine scratches: noise stretched along one axis reads as thin marks
    smap = _n(nt, 'ShaderNodeMapping')
    _link(nt, V, smap.inputs['Vector'])
    smap.inputs['Scale'].default_value = (1.0, 0.05, 1.0)
    scratch = _maprange(nt, _noise(nt, smap.outputs['Vector'], 55.0,
                                   w + 7.7, detail=2.0, roughness=0.6),
                        0.70, 0.78, 0.0, 1.0)
    wear = _math(nt, 'MAXIMUM', wear, chips)
    wear = _math(nt, 'MAXIMUM', wear, scratch)
    cd = _maprange(nt, curv, -0.10, -0.35, 0.0, 1.0)
    dirt = _math(nt, 'MULTIPLY', cd,
                 _maprange(nt, _noise(nt, V, 6.5, w + 11.3),
                           0.35, 0.72, 0.0, 1.0))
    return wear, _math(nt, 'MULTIPLY', dirt, 0.85)


def _build_painted(nt, w, color, stripes=None):
    """painted_metal, or hazard when ``stripes`` gives (c1, c2, width)."""
    V = _coords(nt)
    curv = _curv(nt)
    edge = _edge(nt)
    bsdf = _bsdf(nt)
    wear, dirt = _wear_layers(nt, V, curv, edge, w)

    if stripes is None:
        base_col = color
    else:
        c1, c2, width = stripes
        # (1,1,1)/sqrt(3): on every axis-aligned face of a box the stripes
        # cross at 45 degrees and stay straight (no noise perturbation,
        # which would zigzag them inside inset panels)
        dot = _n(nt, 'ShaderNodeVectorMath', operation='DOT_PRODUCT')
        _link(nt, V, dot.inputs[0])
        dot.inputs[1].default_value = (0.57735027, 0.57735027, 0.57735027)
        s = dot.outputs['Value']
        # true modulo (result in [0, width) for any sign of s): the Math
        # MODULO node follows the sign of the dividend
        k = _math(nt, 'FLOOR', _math(nt, 'DIVIDE', s, width))
        t = _math(nt, 'SUBTRACT', s, _math(nt, 'MULTIPLY', k, width))
        mask = _n(nt, 'ShaderNodeMath', operation='LESS_THAN')
        _link(nt, t, mask.inputs[0])
        mask.inputs[1].default_value = width * 0.5
        base_col = _mix(nt, 'RGBA', mask.outputs['Value'], c1, c2)

    dark = tuple(c * 0.25 + 0.015 for c in color)
    painted = _mix(nt, 'RGBA', dirt, base_col, dark)
    base = _mix(nt, 'RGBA', wear, painted, _BARE)
    pn = _noise(nt, V, 7.0, w + 13.9, detail=3.0)
    rough_paint = _maprange(nt, pn, 0.25, 0.75, 0.45, 0.70)
    rough = _mix(nt, 'FLOAT', wear, rough_paint, 0.34)
    metal = _maprange(nt, wear, 0.35, 0.65, 0.0, 1.0)

    _link(nt, base, bsdf.inputs['Base Color'])
    _link(nt, metal, bsdf.inputs['Metallic'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    fine = _noise(nt, V, 130.0, w + 17.1, detail=2.0)
    h = _math(nt, 'ADD', _math(nt, 'MULTIPLY', fine, 0.35),
              _math(nt, 'MULTIPLY', pn, 0.65))
    _bump(nt, bsdf, h, 0.0006, 0.5)
    bsdf.inputs['IOR'].default_value = 1.5
    bsdf.inputs['Specular IOR Level'].default_value = 0.5


def _build_bare_metal(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    mapping = _n(nt, 'ShaderNodeMapping')
    _link(nt, V, mapping.inputs['Vector'])
    mapping.inputs['Scale'].default_value = (1.0, 0.02, 1.0)
    streak = _noise(nt, mapping.outputs['Vector'], 45.0, w + 21.7)
    sn = _maprange(nt, _noise(nt, V, 90.0, w + 23.1, detail=2.0),
                   0.64, 0.70, 0.0, 1.0)
    base = _mix(nt, 'RGBA', streak, (0.62, 0.63, 0.65), (0.80, 0.81, 0.83))
    rough = _math(nt, 'ADD',
                  _maprange(nt, streak, 0.0, 1.0, 0.28, 0.42),
                  _math(nt, 'MULTIPLY', sn, 0.18))
    _link(nt, base, bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 1.0
    _link(nt, rough, bsdf.inputs['Roughness'])
    _bump(nt, bsdf, _math(nt, 'ADD',
                          _math(nt, 'MULTIPLY', streak, 0.3), sn),
          0.0002, 0.3)
    bsdf.inputs['IOR'].default_value = 1.5


def _build_dark_metal(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    var = _noise(nt, V, 9.0, w + 31.3, detail=3.0)
    smudge = _maprange(nt, _noise(nt, V, 4.5, w + 33.7, detail=4.0),
                       0.52, 0.72, 0.0, 1.0)
    base = _mix(nt, 'RGBA', var, (0.055, 0.058, 0.065), (0.10, 0.105, 0.115))
    base = _mix(nt, 'RGBA', _math(nt, 'MULTIPLY', smudge, 0.5),
                base, (0.035, 0.035, 0.04))
    grain = _maprange(nt, _noise(nt, V, 80.0, w + 35.1, detail=2.0),
                      0.0, 1.0, 0.42, 0.52)
    rough = _mix(nt, 'FLOAT', _math(nt, 'MULTIPLY', smudge, 0.85),
                 grain, 0.12)
    _link(nt, base, bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 1.0
    _link(nt, rough, bsdf.inputs['Roughness'])
    _bump(nt, bsdf, _noise(nt, V, 100.0, w + 36.5, detail=2.0),
          0.0001, 0.25)
    bsdf.inputs['IOR'].default_value = 1.5


def _build_rubber(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    grain = _noise(nt, V, 300.0, w + 41.7, detail=2.0)
    dust = _maprange(nt, _noise(nt, V, 5.5, w + 43.1), 0.55, 0.85, 0.0, 1.0)
    base = _mix(nt, 'RGBA', _math(nt, 'MULTIPLY', dust, 0.35),
                (0.022, 0.021, 0.019), (0.09, 0.085, 0.075))
    rough = _math(nt, 'ADD',
                  _maprange(nt, grain, 0.0, 1.0, 0.72, 0.90),
                  _math(nt, 'MULTIPLY', dust, 0.06))
    _link(nt, base, bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 0.0
    _link(nt, rough, bsdf.inputs['Roughness'])
    _bump(nt, bsdf, _math(nt, 'ADD',
                          _math(nt, 'MULTIPLY', grain, 0.6),
                          _math(nt, 'MULTIPLY', dust, 0.25)),
          0.0004, 0.6)
    bsdf.inputs['IOR'].default_value = 1.45
    bsdf.inputs['Specular IOR Level'].default_value = 0.35


def _build_visor(nt, w, color):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    dark = tuple(max(0.02, c * 0.13) for c in color)
    bright = tuple(min(1.0, c * 0.35 + 0.02) for c in color)
    faint = _maprange(nt, _noise(nt, V, 9.0, w + 52.7, detail=3.0),
                      0.42, 0.72, 0.0, 0.18)
    base = _mix(nt, 'RGBA', faint, dark, bright)
    smudge = _maprange(nt, _noise(nt, V, 11.0, w + 54.1, detail=3.0),
                       0.55, 0.80, 0.0, 1.0)
    rough = _math(nt, 'ADD', 0.035,
                  _math(nt, 'MULTIPLY', smudge, 0.20))
    _link(nt, base, bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 0.0
    _link(nt, rough, bsdf.inputs['Roughness'])
    _bump(nt, bsdf, _noise(nt, V, 45.0, w + 55.9, detail=2.0),
          0.00004, 0.15)
    bsdf.inputs['IOR'].default_value = 1.52
    bsdf.inputs['Specular IOR Level'].default_value = 0.6
    bsdf.inputs['Coat Weight'].default_value = 0.25
    bsdf.inputs['Coat Roughness'].default_value = 0.06


def _build_glow(nt, w, color, strength):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    _link(nt, tuple(c * 0.10 for c in color), bsdf.inputs['Base Color'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Roughness'].default_value = 0.30
    bsdf.inputs['IOR'].default_value = 1.45
    fresnel = _n(nt, 'ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.45
    # rim factor: 0 where the surface faces the viewer, 1 at grazing angles;
    # widened over the fresnel range so the gradient is visible on an object
    # that faces the camera
    g = _maprange(nt, fresnel.outputs['Fac'], 0.04, 0.20, 0.0, 1.0)
    # deeper (more saturated, darker) towards the rim, full colour in the
    # centre; the centre is brighter through the strength, which keeps the
    # hue recognisable instead of blowing out to flat white
    deep = tuple(c * 0.30 for c in color)
    _link(nt, _mix(nt, 'RGBA', g, color, deep), bsdf.inputs['Emission Color'])
    # a lamp, not paint: the centre radiates about ``strength`` x colour,
    # clearly brighter than anything the lights reflect off a surface, and
    # spills light onto its surroundings; the rim drops to roughly a third
    # in the deeper colour.  A gentle surface-locked variation keeps the
    # surface from reading as one flat area.
    flick = _maprange(nt, _noise(nt, V, 9.0, w + 61.3, detail=3.0),
                      0.30, 0.70, 0.88, 1.12)
    k = _math(nt, 'ADD', 0.22, _math(nt, 'MULTIPLY', g, -0.14))
    _link(nt, _math(nt, 'MULTIPLY', _math(nt, 'MULTIPLY', k, flick),
                    strength),
          bsdf.inputs['Emission Strength'])


def _build_hazard(nt, w, colors, stripe_width):
    c1, c2 = colors
    _build_painted(nt, w, colors[0],
                   stripes=(c1, c2, stripe_width))


# -------------------------------------------------------------------- make
_PARAMS = {
    'painted_metal': ('color',),
    'bare_metal': (),
    'dark_metal': (),
    'rubber': (),
    'visor': ('color',),
    'glow': ('color', 'strength'),
    'hazard': ('colors', 'stripe_width'),
}
_DEFAULTS = {
    'glow': {'color': (1.0, 0.5, 0.1), 'strength': 5.0,
             'stripe_width': 0.035},
    'hazard': {'stripe_width': 0.035},
}
_REQUIRED = {
    'painted_metal': ('color',),
    'visor': ('color',),
    'hazard': ('colors',),
}


def make(kind, name=None, seed=0, **params):
    """Return a material of ``kind``; see the module docstring.  Raises
    ValueError for an unknown kind or wrong params."""
    if kind not in KINDS:
        raise ValueError(f"unknown material kind {kind!r}; "
                         f"expected one of {KINDS}")
    seed = _int(seed, "seed")
    allowed = _PARAMS[kind]
    for k in params:
        if k not in allowed:
            raise ValueError(f"{kind} takes no param {k!r}")
    vals = {}
    for pname in allowed:
        if pname in params:
            vals[pname] = params[pname]
        elif pname in _REQUIRED.get(kind, ()):
            raise ValueError(f"{kind} needs param {pname!r}")
        else:
            vals[pname] = _DEFAULTS.get(kind, {}).get(pname)
    if kind in ('painted_metal', 'visor'):
        vals['color'] = _color3(vals['color'], f"{kind} color")
    if kind == 'glow':
        vals['color'] = _color3(vals['color'], "glow color")
        s = _num(vals['strength'], "glow strength")
        if s <= 0.0:
            raise ValueError(f"glow strength must be > 0, got {s!r}")
        vals['strength'] = s
    if kind == 'hazard':
        try:
            n = len(vals['colors'])
        except TypeError:
            raise ValueError("'colors' must be a sequence of 2 colours")
        if n != 2:
            raise ValueError(f"'colors' must have exactly 2 colours, got {n}")
        vals['colors'] = (_color3(vals['colors'][0], "colors[0]"),
                          _color3(vals['colors'][1], "colors[1]"))
        sw = _num(vals['stripe_width'], "stripe_width")
        if sw <= 0.0:
            raise ValueError(f"stripe_width must be > 0, got {sw!r}")
        vals['stripe_width'] = sw

    key = (kind, seed, tuple(sorted(vals.items())),
           name if name is not None else None)
    mat = _CACHE.get(key)
    if mat is not None:
        return mat
    if name is None:
        name = f"{kind}_{seed}"
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    w = _seed_w(seed)
    if kind == 'painted_metal':
        _build_painted(nt, w, vals['color'])
    elif kind == 'hazard':
        _build_hazard(nt, w, vals['colors'], vals['stripe_width'])
    elif kind == 'bare_metal':
        _build_bare_metal(nt, w)
    elif kind == 'dark_metal':
        _build_dark_metal(nt, w)
    elif kind == 'rubber':
        _build_rubber(nt, w)
    elif kind == 'visor':
        _build_visor(nt, w, vals['color'])
    elif kind == 'glow':
        _build_glow(nt, w, vals['color'], vals['strength'])
    _CACHE[key] = mat
    return mat


# ----------------------------------------------------------------- prepare
def _float_attr(mesh, name):
    a = mesh.attributes.get(name)
    if a is None:
        a = mesh.attributes.new(name, 'FLOAT', 'POINT')
    elif a.data_type != 'FLOAT' or a.domain != 'POINT':
        raise ValueError(f"attribute {name!r} exists with wrong type/domain")
    return a


# wear drive constants (see _corner_wear)
_EDGE_MIN_TURN = math.radians(5.0)     # ignore near-coplanar neighbours
_EDGE_SMALL_T = 0.25                   # face <= 1/5 of the pair -> wear
_EDGE_BAND_T = 0.56                    # similar-size neighbour window ends
_EDGE_BAND_TURN = (math.radians(15.0), math.radians(45.0))


def _corner_wear(mesh):
    """Per-corner paint-wear drive, one float per mesh loop (constant over
    the corners of each face).

    ``t = A_f / (A_f + A_g)`` is the share of face f in the pair (f, g) that
    meets across an edge at one of f's corners, with that edge's convex turn
    angle.  A face wears when one of its corners has an edge where either

    * ``t <= 0.25``: f is at most a fifth of the pair — f is a small face
      (bevel strip, corner sphere, panel border) next to the big faces it
      borders.  The big flat faces sharing those corners have t near 1 and
      stay painted, whatever the bevel width or segment count;
    * ``t <= 0.56`` with a gentle turn (15..45 degrees): f is part of a
      curved band whose neighbour is similar in size.  Sharp 90-degree
      edges (a plain cube) and near-coplanar ones (cylinder sides, smooth
      spheres) fall outside the turn window.

    Only the two faces meeting at each edge are read, so the value is
    identical whether the bevel sits alone, next to an inset panel, or
    joined with a hundred other parts."""
    edge_faces = {}
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            ei = mesh.loops[li].edge_index
            lst = edge_faces.get(ei)
            if lst is None:
                edge_faces[ei] = [poly.index]
            else:
                lst.append(poly.index)
    turn = {}
    for ei, polys in edge_faces.items():
        if len(polys) != 2:
            continue
        f1 = mesh.polygons[polys[0]]
        f2 = mesh.polygons[polys[1]]
        n1, n2 = f1.normal, f2.normal
        e = mesh.edges[ei]
        v0, v1 = e.vertices
        p1 = next((v for v in f1.vertices if v != v0 and v != v1), None)
        p2 = next((v for v in f2.vertices if v != v0 and v != v1), None)
        if p1 is None or p2 is None:
            continue
        s = (n2 - n1).dot(mesh.vertices[p2].co - mesh.vertices[p1].co)
        ang = n1.angle(n2)
        if s >= 0.0 and ang >= _EDGE_MIN_TURN:
            turn[ei] = ang
    lo, hi = _EDGE_BAND_TURN
    out = [0.0] * len(mesh.loops)
    for poly in mesh.polygons:
        af = poly.area
        if af <= 0.0:
            continue
        lis = poly.loop_indices
        wear = False
        for j in range(len(lis)):
            for li in (lis[j], lis[j - 1]):
                ei = mesh.loops[li].edge_index
                ang = turn.get(ei)
                if ang is None:
                    continue
                polys = edge_faces[ei]
                gi = polys[1] if polys[0] == poly.index else polys[0]
                ag = mesh.polygons[gi].area
                t = af / (af + ag)
                if t <= _EDGE_SMALL_T or (t <= _EDGE_BAND_T and lo <= ang <= hi):
                    wear = True
                    break
            if wear:
                break
        if wear:
            for li in lis:
                out[li] = 1.0
    return out


def prepare(obj):
    """Store what the materials need on a finished mesh in its rest pose.
    Call once per object; overwrites previous ``mats_*`` attributes."""
    if getattr(obj, 'type', None) != 'MESH':
        raise ValueError("prepare needs a mesh object")
    mesh = obj.data
    # rest positions and the 'prepared' flag
    a = mesh.attributes.get(_ATTR_REST)
    if a is None:
        a = mesh.attributes.new(_ATTR_REST, 'FLOAT_VECTOR', 'POINT')
    elif a.data_type != 'FLOAT_VECTOR' or a.domain != 'POINT':
        raise ValueError(f"attribute {_ATTR_REST!r} exists with wrong type")
    for i, v in enumerate(mesh.vertices):
        a.data[i].vector = v.co
    ok = _float_attr(mesh, _ATTR_OK)
    for i in range(len(mesh.vertices)):
        ok.data[i].value = 1.0
    # mean signed dihedral angle per vertex (radians): dirt in crevices
    bm = None
    try:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        acc = [0.0] * len(bm.verts)
        cnt = [0] * len(bm.verts)
        for e in bm.edges:
            lf = e.link_faces
            if len(lf) != 2:
                continue
            f1, f2 = lf
            n1, n2 = f1.normal, f2.normal
            ev = set(e.verts)
            p1 = next((v for v in f1.verts if v not in ev), None)
            p2 = next((v for v in f2.verts if v not in ev), None)
            if p1 is None or p2 is None:
                continue
            s = (n2 - n1).dot(p2.co - p1.co)
            if abs(s) < 1e-14:
                sg = 0.0
            else:
                ang = e.calc_face_angle()
                sg = ang if s > 0.0 else -ang
            i0, i1 = e.verts[0].index, e.verts[1].index
            acc[i0] += sg
            cnt[i0] += 1
            acc[i1] += sg
            cnt[i1] += 1
        curv = _float_attr(mesh, _ATTR_CURV)
        for i in range(len(bm.verts)):
            curv.data[i].value = acc[i] / cnt[i] if cnt[i] else 0.0
    finally:
        if bm is not None:
            bm.free()
    # per-corner paint-wear drive (see _corner_wear)
    a = mesh.attributes.get(_ATTR_EDGE)
    if a is None:
        a = mesh.attributes.new(_ATTR_EDGE, 'FLOAT', 'CORNER')
    elif a.data_type != 'FLOAT' or a.domain != 'CORNER':
        mesh.attributes.remove(a)
        a = mesh.attributes.new(_ATTR_EDGE, 'FLOAT', 'CORNER')
    vals = _corner_wear(mesh)
    for i, v in enumerate(vals):
        a.data[i].value = v