"""Procedural nature materials for Blender 4.5 (bpy only, shader nodes).

Three kinds: ``ground``, ``rock`` and ``water``.  ``make(kind, seed=0,
name=None)`` returns a ``bpy.types.Material``; the same kind, seed and name
give the same material (cached, so node trees never pile up).  Only ``bpy``
is used; no selection, mode or active object dependencies and no image
files.  Patterns are in metres: every texture samples the surface position
in metres (object coordinates -- the island objects sit at the origin with
identity transforms -- or the rest-position attribute ``mats_rest`` stored
by ``mats.prepare`` when the object was prepared), so pattern sizes do not
stretch with object size.

``ground``  grass on flat, gentle ground; dirt at the shore and on edges;
            layered rock on steep and lower parts.  Blended by slope and
            height with irregular borders: the slopes come from the shading
            normal (flat-shaded faces give crisp bands), the height from the
            surface position, and the optional per-point attribute
            ``nd_dirt`` (0..1, written by the island generator for shore and
            stream-bank dirt) adds dirt patches where it is there.
``rock``    weathered stone in warm grey and umber, a little moss on top
            faces; bump from two noise scales for a crisp, faceted look.
``water``   clear blue-green water with small ripples (bump), foam at the
            shore and in the waterfall from the per-point attribute
            ``nd_foam`` (0..1) mixed over a transparent base, so it reads
            well over the pond bottom.

Four further kinds serve the plants generator (studio/plants.py); they read
the optional per-point attribute ``nd_tone`` (0..1) when the mesh carries
it -- brighter towards the top and outside of a crown, up a grass blade,
towards a petal tip -- and fall back to a neutral tone without it:
``bark``    warm brown trunk and branch bark with vertical streaks.
``leaves``  stylised leaf faces: deep shaded green inside and
            below, bright on top and outside, noisy variation.  Takes one
            optional param ``green``: three RGB triples (dark, mid,
            bright) for the palette, so broad-leaved trees, a golden tree,
            conifers and bushes can differ.
``grass``   grass blades: dark at the root, bright at the tip.
``flower``  flower petals in a ``color`` param (RGB triple), lighter and
            darker with noise.

Four more kinds serve the house generator (studio/house.py); they read the
per-point colour attribute ``nd_tint`` (RGB, around 0..2.5) that the house
generator writes on every mesh it makes (white where a part has no tint of
its own), so every part can carry its own colour: ``plaster``  warm cream
wall plaster with soft mottling.
``wood``    plank wood driven by the tint (the door colour), with grain
            streaks and fine fibre.  ``tiles``  roof tiles driven by the
            tint (the tile colour), with per-tile shading noise and a
            slight sheen.  ``stone``  warm grey building stone driven by
            the tint (per-stone variation), mottled and grainy.
"""

import math

import bpy

__all__ = ["make", "KINDS"]

KINDS = ("ground", "rock", "water", "bark", "leaves", "grass", "flower",
         "plaster", "wood", "tiles", "stone")

# optional per-point float attributes the island generator writes
_ATTR_DIRT = "nd_dirt"
_ATTR_FOAM = "nd_foam"
# optional per-point float attribute the plants generator writes
_ATTR_TONE = "nd_tone"
# optional per-point colour attribute the house generator writes
_ATTR_TINT = "nd_tint"

_CACHE = {}


# ------------------------------------------------------------------ helpers
def _seed_w(seed):
    """A 4D-noise W offset that differs clearly between seeds."""
    return 0.37 + (seed * 97.13) % 211.0


def _int(v, what):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{what} must be an int, got {v!r}")
    return v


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


def _mixc(nt, fac, a, b):
    """Colour mix (ShaderNodeMix, data type RGBA); returns the colour."""
    node = _n(nt, 'ShaderNodeMix', data_type='RGBA')
    node.clamp_factor = True
    _link(nt, fac, node.inputs[0])
    _link(nt, a, node.inputs[6])
    _link(nt, b, node.inputs[7])
    return node.outputs[2]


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
    """Surface position in metres.  Uses the rest position stored by
    ``mats.prepare`` when the attribute exists, else object coordinates
    (the same size for the island objects, which are never deformed)."""
    rest = _n(nt, 'ShaderNodeAttribute')
    rest.attribute_name = 'mats_rest'
    ok = _n(nt, 'ShaderNodeAttribute')
    ok.attribute_name = 'mats_ok'
    tc = _n(nt, 'ShaderNodeTexCoord')
    node = _n(nt, 'ShaderNodeMix', data_type='VECTOR')
    node.clamp_factor = True
    _link(nt, ok.outputs['Fac'], node.inputs[0])
    _link(nt, tc.outputs['Object'], node.inputs[4])
    _link(nt, rest.outputs['Vector'], node.inputs[5])
    return node.outputs[1]


def _attr(nt, name):
    node = _n(nt, 'ShaderNodeAttribute')
    node.attribute_name = name
    return node.outputs['Fac']


def _attr_color(nt, name):
    node = _n(nt, 'ShaderNodeAttribute')
    node.attribute_name = name
    return node.outputs['Color']


def _scale_col(nt, col, fac):
    """Colour (vector) times a scalar socket."""
    node = _n(nt, 'ShaderNodeVectorMath')
    node.operation = 'SCALE'
    _link(nt, col, node.inputs[0])
    _link(nt, fac, node.inputs['Scale'])
    return node.outputs['Vector']


def _tinted(nt, bsdf, col):
    """Feed ``col`` to the base colour after multiplying by ``nd_tint``."""
    tint = _attr_color(nt, _ATTR_TINT)
    vm = _n(nt, 'ShaderNodeVectorMath')
    vm.operation = 'MULTIPLY'
    _link(nt, col, vm.inputs[0])
    _link(nt, tint, vm.inputs[1])
    _link(nt, vm.outputs['Vector'], bsdf.inputs['Base Color'])


def _noise(nt, vec, scale, w, detail=4.0, roughness=0.5):
    node = _n(nt, 'ShaderNodeTexNoise', noise_dimensions='4D')
    _link(nt, vec, node.inputs['Vector'])
    node.inputs['W'].default_value = float(w)
    node.inputs['Scale'].default_value = float(scale)
    node.inputs['Detail'].default_value = float(detail)
    node.inputs['Roughness'].default_value = float(roughness)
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


def _normal_z(nt):
    """Z component of the shading normal (face normal on flat shading)."""
    geo = _n(nt, 'ShaderNodeNewGeometry')
    sep = _n(nt, 'ShaderNodeSeparateXYZ')
    _link(nt, geo.outputs['Normal'], sep.inputs['Vector'])
    return sep.outputs['Z']


# ----------------------------------------------------------------- builders
def _build_ground(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    nz = _normal_z(nt)
    slope = _math(nt, 'SUBTRACT', 1.0, nz)          # 0 flat, 1 vertical

    sep = _n(nt, 'ShaderNodeSeparateXYZ')
    _link(nt, V, sep.inputs['Vector'])
    z = sep.outputs['Z']                            # height in metres

    # irregular borders: noise-perturbed thresholds
    brk = _noise(nt, V, 1.3, w + 1.7, detail=3.0)
    fine = _noise(nt, V, 7.0, w + 2.9, detail=3.0)

    # steep parts -> layered rock
    steep = _maprange(nt, slope, 0.30, 0.55, 0.0, 1.0)
    # lower parts -> rock as well; where nd_dirt is high (the rim ring) the
    # border is pushed down, so the grass ends in an irregular edge that
    # hangs a little over the cliff instead of stopping on it
    dirt_a = _attr(nt, _ATTR_DIRT)
    zlow = _math(nt, 'SUBTRACT', z,
                 _math(nt, 'MULTIPLY', dirt_a, 0.45))
    low = _maprange(nt, zlow, -0.25, -0.90, 0.0, 1.0)
    rock_mix = _math(nt, 'MAXIMUM', steep, low)
    # break the border up with noise, then re-sharpen it
    rock_mix = _math(nt, 'ADD', rock_mix,
                     _math(nt, 'MULTIPLY',
                           _math(nt, 'SUBTRACT', brk, 0.5), 0.50))
    rock_mix = _maprange(nt, rock_mix, 0.35, 0.72, 0.0, 1.0)

    # grass: two greens varied by large and fine noise
    g1 = _noise(nt, V, 0.55, w + 5.3, detail=2.0)
    g2 = _noise(nt, V, 4.5, w + 4.7, detail=2.0)
    grass = _mixc(nt, g1, (0.055, 0.185, 0.038), (0.145, 0.335, 0.075))
    grass = _mixc(nt, _math(nt, 'MULTIPLY', g2, 0.55), grass,
                  (0.20, 0.30, 0.06))

    # dirt: the attribute (shore, stream bank) plus noise-driven patches
    dirt_n = _maprange(nt, _noise(nt, V, 0.9, w + 6.1, detail=2.0),
                       0.66, 0.86, 0.0, 0.35)
    dirt = _math(nt, 'MAXIMUM', dirt_a, dirt_n)
    col = _mixc(nt, dirt, grass, (0.155, 0.105, 0.07))
    rough = _maprange(nt, dirt, 0.0, 1.0, 0.80, 0.93)

    # layered rock colour: warm greys and umbers in horizontal bands
    band = _n(nt, 'ShaderNodeMapping')
    _link(nt, V, band.inputs['Vector'])
    # stretched flat in x/y so the noise reads as horizontal strata
    band.inputs['Scale'].default_value = (0.15, 0.15, 1.0)
    bn = _noise(nt, band.outputs['Vector'], 1.2, w + 8.3, detail=2.0)
    # sharpen the noise into crisp horizontal bands, with the occasional
    # deep-shadow bed between them
    sharp = _maprange(nt, bn, 0.42, 0.58, 0.0, 1.0)
    rock_col = _mixc(nt, sharp, (0.30, 0.24, 0.18), (0.55, 0.46, 0.34))
    deep = _maprange(nt, bn, 0.30, 0.40, 0.0, 1.0)
    rock_col = _mixc(nt, deep, rock_col, (0.16, 0.13, 0.10))
    # the deeper rock is darker: a horizontal depth gradient that always
    # reads as layers even where the noise is calm
    depth = _maprange(nt, z, -1.5, -5.5, 0.0, 1.0)
    rock_col = _mixc(nt, depth, rock_col, (0.24, 0.19, 0.15))
    # creases and cracks read darker: pointiness is low in concave folds
    geo2 = _n(nt, 'ShaderNodeNewGeometry')
    crack = _maprange(nt, geo2.outputs['Pointiness'], 0.44, 0.50, 1.0, 0.0)
    rock_col = _mixc(nt, _math(nt, 'MULTIPLY', crack, 0.75), rock_col,
                     (0.13, 0.105, 0.09))

    col = _mixc(nt, rock_mix, col, rock_col)
    # moss hanging just below the grass edge over the cliff
    moss_e = _math(nt, 'MULTIPLY',
                   _math(nt, 'MULTIPLY', dirt_a,
                         _maprange(nt, z, -0.30, -0.95, 1.0, 0.0)),
                   _maprange(nt, _noise(nt, V, 2.0, w + 9.1, detail=2.0),
                             0.40, 0.70, 0.0, 1.0))
    col = _mixc(nt, moss_e, col, (0.085, 0.16, 0.05))
    # roughness: matte dirt and rock, a little less on the grass
    rough = _maprange(nt, dirt, 0.0, 1.0, 0.82, 0.93)
    rough = _math(nt, 'SUBTRACT', rough,
                  _math(nt, 'MULTIPLY',
                        _maprange(nt, rock_mix, 0.0, 1.0, 0.0, 1.0), 0.06))
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45

    # crisp bump: fine grain plus the band structure
    h = _math(nt, 'ADD',
              _math(nt, 'MULTIPLY', fine, 0.30),
              _math(nt, 'MULTIPLY', bn, 0.85))
    h = _math(nt, 'ADD', h, _math(nt, 'MULTIPLY', dirt, 0.15))
    _bump(nt, bsdf, h, 0.02, 0.35)


def _build_rock(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    mottle = _noise(nt, V, 2.2, w + 12.7, detail=3.0)
    grain = _noise(nt, V, 11.0, w + 13.9, detail=2.0)
    base = _mixc(nt, mottle, (0.22, 0.19, 0.165), (0.44, 0.385, 0.315))
    base = _mixc(nt, _maprange(nt, grain, 0.55, 0.85, 0.0, 0.6),
                 base, (0.14, 0.115, 0.10))
    # a little moss on top faces
    up = _maprange(nt, _normal_z(nt), 0.50, 0.80, 0.0, 1.0)
    moss_n = _noise(nt, V, 3.0, w + 15.1, detail=2.0)
    moss = _math(nt, 'MULTIPLY', up,
                 _maprange(nt, moss_n, 0.40, 0.68, 0.0, 0.9))
    col = _mixc(nt, moss, base, (0.085, 0.17, 0.055))
    rough = _maprange(nt, mottle, 0.0, 1.0, 0.72, 0.92)
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf,
          _math(nt, 'ADD',
                _math(nt, 'MULTIPLY', grain, 0.5),
                _math(nt, 'MULTIPLY', mottle, 0.5)),
          0.015, 0.4)


def _build_water(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.33
    # small ripples: noise stretched along one axis reads as thin marks
    rip = _n(nt, 'ShaderNodeMapping')
    _link(nt, V, rip.inputs['Vector'])
    rip.inputs['Scale'].default_value = (6.0, 1.2, 6.0)
    rn = _noise(nt, rip.outputs['Vector'], 3.5, w + 21.3, detail=2.0)
    rn2 = _noise(nt, V, 14.0, w + 22.7, detail=2.0)
    _bump(nt, bsdf,
          _math(nt, 'ADD', _math(nt, 'MULTIPLY', rn, 0.6),
                _math(nt, 'MULTIPLY', rn2, 0.4)),
          0.012, 0.25)
    # foam from the attribute over a clear blue-green base
    foam = _attr(nt, _ATTR_FOAM)
    foam = _maprange(nt, foam, 0.25, 0.75, 0.0, 0.9)
    col = _mixc(nt, foam, (0.16, 0.44, 0.40), (0.92, 0.96, 0.97))
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, _maprange(nt, foam, 0.0, 1.0, 0.04, 0.55),
          bsdf.inputs['Roughness'])
    # mostly transparent so the pond bottom shows through
    trans = _maprange(nt, foam, 0.0, 1.0, 0.85, 0.10)
    try:
        _link(nt, trans, bsdf.inputs['Transmission Weight'])
    except (KeyError, AttributeError):
        bsdf.inputs['Transmission'].default_value = 0.85


def _build_bark(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    # vertical streaks: noise stretched along z reads as bark grain
    smap = _n(nt, 'ShaderNodeMapping')
    _link(nt, V, smap.inputs['Vector'])
    smap.inputs['Scale'].default_value = (9.0, 9.0, 1.0)
    streak = _noise(nt, smap.outputs['Vector'], 1.6, w + 31.7, detail=3.0)
    grain = _noise(nt, V, 14.0, w + 32.9, detail=2.0)
    col = _mixc(nt, streak, (0.130, 0.085, 0.055), (0.300, 0.215, 0.140))
    col = _mixc(nt, _maprange(nt, grain, 0.60, 0.85, 0.0, 0.5),
                col, (0.090, 0.060, 0.045))
    rough = _maprange(nt, streak, 0.0, 1.0, 0.80, 0.93)
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf,
          _math(nt, 'ADD',
                _math(nt, 'MULTIPLY', streak, 0.6),
                _math(nt, 'MULTIPLY', grain, 0.4)),
          0.012, 0.45)


def _build_leaves(nt, w, green=None):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    tone = _attr(nt, _ATTR_TONE)
    n1 = _noise(nt, V, 3.0, w + 41.3, detail=2.0)
    n2 = _noise(nt, V, 9.0, w + 42.7, detail=2.0)
    dark = (0.035, 0.100, 0.030)
    mid = (0.085, 0.235, 0.055)
    bright = (0.280, 0.460, 0.100)
    if green is not None:
        dark, mid, bright = green
    col = _mixc(nt, tone, dark, mid)
    col = _mixc(nt, _maprange(nt, tone, 0.55, 0.95, 0.0, 0.85),
                col, bright)
    col = _mixc(nt, _math(nt, 'MULTIPLY', n2, 0.30), col,
                tuple(min(1.0, c * 1.45 + 0.02) for c in mid))
    col = _mixc(nt, _math(nt, 'MULTIPLY', n1, 0.25), col,
                tuple(c * 0.65 for c in dark))
    rough = _maprange(nt, n1, 0.0, 1.0, 0.55, 0.75)
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf, n2, 0.008, 0.25)


def _build_grass(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    tone = _attr(nt, _ATTR_TONE)
    n1 = _noise(nt, V, 5.0, w + 51.1, detail=2.0)
    col = _mixc(nt, tone, (0.050, 0.135, 0.035), (0.300, 0.480, 0.110))
    col = _mixc(nt, _math(nt, 'MULTIPLY', n1, 0.35), col,
                (0.180, 0.360, 0.070))
    rough = _maprange(nt, n1, 0.0, 1.0, 0.60, 0.78)
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45


def _build_flower(nt, w, color):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    if color is None:
        color = (0.92, 0.70, 0.10)
    tone = _attr(nt, _ATTR_TONE)
    n1 = _noise(nt, V, 18.0, w + 61.7, detail=2.0)
    light = tuple(min(1.0, c * 1.25 + 0.10) for c in color)
    deep = tuple(c * 0.55 for c in color)
    col = _mixc(nt, _math(nt, 'MULTIPLY', tone, 0.5), color, light)
    col = _mixc(nt, _maprange(nt, n1, 0.35, 0.75, 0.0, 0.45),
                col, deep)
    rough = _maprange(nt, n1, 0.0, 1.0, 0.45, 0.65)
    _link(nt, col, bsdf.inputs['Base Color'])
    _link(nt, rough, bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45


def _build_plaster(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    n1 = _noise(nt, V, 1.5, w + 71.3, detail=3.0)
    n2 = _noise(nt, V, 7.0, w + 72.9, detail=2.0)
    col = _mixc(nt, _maprange(nt, n1, 0.35, 0.78, 0.0, 0.40),
                (0.855, 0.795, 0.655), (0.700, 0.635, 0.510))
    col = _mixc(nt, _maprange(nt, n2, 0.58, 0.88, 0.0, 0.28),
                col, (0.600, 0.545, 0.440))
    _tinted(nt, bsdf, col)
    _link(nt, _maprange(nt, n2, 0.0, 1.0, 0.86, 0.95),
          bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf,
          _math(nt, 'ADD',
                _math(nt, 'MULTIPLY', n1, 0.35),
                _math(nt, 'MULTIPLY', n2, 0.65)),
          0.012, 0.28)


def _build_wood(nt, w):
    """The tint drives the colour; grain modulates its brightness."""
    V = _coords(nt)
    bsdf = _bsdf(nt)
    tint = _attr_color(nt, _ATTR_TINT)
    smap = _n(nt, 'ShaderNodeMapping')
    _link(nt, V, smap.inputs['Vector'])
    smap.inputs['Scale'].default_value = (6.5, 6.5, 0.55)
    streak = _noise(nt, smap.outputs['Vector'], 2.1, w + 81.7, detail=3.0)
    fine = _noise(nt, V, 15.0, w + 83.1, detail=2.0)
    # k in about 0.62..1.22: streaks darker, fine fibre a touch more
    k = _math(nt, 'ADD', 0.62, _math(nt, 'MULTIPLY', streak, 0.50))
    k = _math(nt, 'MULTIPLY', k,
              _math(nt, 'ADD', 0.82, _math(nt, 'MULTIPLY', fine, 0.36)))
    _link(nt, _scale_col(nt, tint, k), bsdf.inputs['Base Color'])
    _link(nt, _maprange(nt, streak, 0.0, 1.0, 0.52, 0.78),
          bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf,
          _math(nt, 'ADD',
                _math(nt, 'MULTIPLY', streak, 0.65),
                _math(nt, 'MULTIPLY', fine, 0.35)),
          0.010, 0.35)


def _build_tiles(nt, w):
    """The tint is the tile colour; noise gives per-tile shading."""
    V = _coords(nt)
    bsdf = _bsdf(nt)
    tint = _attr_color(nt, _ATTR_TINT)
    n1 = _noise(nt, V, 9.0, w + 91.3, detail=2.0)
    n2 = _noise(nt, V, 2.2, w + 93.7, detail=3.0)
    k = _math(nt, 'ADD', 0.78, _math(nt, 'MULTIPLY', n1, 0.42))
    k = _math(nt, 'MULTIPLY', k,
              _math(nt, 'ADD', 0.84, _math(nt, 'MULTIPLY', n2, 0.30)))
    _link(nt, _scale_col(nt, tint, k), bsdf.inputs['Base Color'])
    _link(nt, _maprange(nt, n1, 0.0, 1.0, 0.42, 0.72),
          bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf, n1, 0.008, 0.30)


def _build_stone(nt, w):
    V = _coords(nt)
    bsdf = _bsdf(nt)
    tint = _attr_color(nt, _ATTR_TINT)
    mottle = _noise(nt, V, 2.6, w + 101.9, detail=3.0)
    grain = _noise(nt, V, 10.0, w + 103.3, detail=2.0)
    base = _mixc(nt, mottle, (0.395, 0.355, 0.300), (0.600, 0.545, 0.465))
    base = _mixc(nt, _maprange(nt, grain, 0.58, 0.86, 0.0, 0.45),
                 base, (0.255, 0.225, 0.185))
    k = _math(nt, 'ADD', 0.80, _math(nt, 'MULTIPLY', grain, 0.34))
    vm = _n(nt, 'ShaderNodeVectorMath')
    vm.operation = 'MULTIPLY'
    _link(nt, base, vm.inputs[0])
    _link(nt, _scale_col(nt, tint, k), vm.inputs[1])
    _link(nt, vm.outputs['Vector'], bsdf.inputs['Base Color'])
    _link(nt, _maprange(nt, mottle, 0.0, 1.0, 0.70, 0.92),
          bsdf.inputs['Roughness'])
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.45
    _bump(nt, bsdf,
          _math(nt, 'ADD',
                _math(nt, 'MULTIPLY', mottle, 0.55),
                _math(nt, 'MULTIPLY', grain, 0.45)),
          0.014, 0.40)


# -------------------------------------------------------------------- make
def make(kind, name=None, seed=0, **params):
    """Return a material of ``kind``; see the module docstring.  Raises
    ValueError for an unknown kind, a non-int seed or unknown params.
    ``flower`` takes one optional param: ``color``, an RGB triple.
    ``leaves`` takes one optional param: ``green``, three RGB triples."""
    if kind not in KINDS:
        raise ValueError(f"unknown material kind {kind!r}; "
                         f"expected one of {KINDS}")
    seed = _int(seed, "seed")
    color = None
    for k in params:
        if kind == 'flower' and k == 'color':
            continue
        if kind == 'leaves' and k == 'green':
            continue
        raise ValueError(f"{kind} takes no param {k!r}")
    if kind == 'flower' and 'color' in params:
        color = params['color']
        try:
            color = tuple(float(c) for c in color)
        except (TypeError, ValueError):
            raise ValueError(f"flower color must be a sequence of 3 numbers, "
                             f"got {color!r}")
        if len(color) != 3 or not all(0.0 <= c <= 1.0 for c in color):
            raise ValueError(f"flower color must be 3 numbers in [0, 1], "
                             f"got {color!r}")
    green = None
    if kind == 'leaves' and 'green' in params:
        green = params['green']
        try:
            green = tuple(tuple(float(c) for c in tri) for tri in green)
        except (TypeError, ValueError):
            raise ValueError(f"leaves green must be 3 RGB triples, "
                             f"got {green!r}")
        if len(green) != 3 or any(len(t) != 3
                                  or not all(0.0 <= c <= 1.0 for c in t)
                                  for t in green):
            raise ValueError(f"leaves green must be 3 RGB triples in [0, 1], "
                             f"got {green!r}")
    key = (kind, seed, name, color, green)
    mat = _CACHE.get(key)
    if mat is not None:
        return mat
    if name is None:
        name = f"nature_{kind}_{seed}"
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    w = _seed_w(seed)
    if kind == 'ground':
        _build_ground(nt, w)
    elif kind == 'rock':
        _build_rock(nt, w)
    elif kind == 'water':
        _build_water(nt, w)
    elif kind == 'bark':
        _build_bark(nt, w)
    elif kind == 'leaves':
        _build_leaves(nt, w, green)
    elif kind == 'grass':
        _build_grass(nt, w)
    elif kind == 'plaster':
        _build_plaster(nt, w)
    elif kind == 'wood':
        _build_wood(nt, w)
    elif kind == 'tiles':
        _build_tiles(nt, w)
    elif kind == 'stone':
        _build_stone(nt, w)
    else:
        _build_flower(nt, w, color)
    _CACHE[key] = mat
    return mat