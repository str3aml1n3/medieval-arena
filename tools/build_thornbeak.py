"""Builds the Thornbeak (an original creature) from its Nano Banana drawings and exports glTF.

Run:  python3.13 -m venv v && v/bin/pip install 'bpy==5.3.*' scipy Pillow && v/bin/python tools/build_thornbeak.py -- models/thornbeak.glb
(or Blender 5.3 with scipy and Pillow added to its Python: blender --background --factory-startup --python tools/build_thornbeak.py -- models/thornbeak.glb)

Body, legs, feet, tail and thorns are measured from the normal and depth maps in art/thornbeak (see bird_maps.py), half of
each, since they are symmetrical. Here the halves are thinned, unwrapped, given textures (textures/thornbeak-*.jpg: one
colour map per kind of Thornbeak, and shared normal and roughness maps), mirrored and put together into one mesh, `Skin`,
tied to the joints game.js moves. Only the glowing eyes are modelled here.

What game.js needs to know travels in the file: each vertex follows up to three joints (_JOINT numbers from JOINTS, and
their _WEIGHT), and `bind` on a joint is how far it is turned about X in the drawn pose. Game space: Y up, +Z forward.
"""
import bpy, bmesh, math, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd, sparse
from scipy.sparse import csgraph
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bird_maps as maps

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else 'thornbeak.glb')
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'textures')
ATLAS = 2048
LIFT = -0.035                      # the game's stances bend the legs a little more than the drawing does
LEG_X = 0.41                       # how far out the legs stand
#        triangles in the measured half, texture detail
PARTS = {'body': (10500, 1.0), 'leg': (2000, 0.9), 'foot': (1100, 0.85), 'tail': (1000, 0.75), 'thorn': (70, 0.28)}
JOINTS = ['Body', 'Neck1', 'Neck2', 'Head', 'Jaw', 'Tail', 'HipL', 'KneeL', 'AnkleL', 'HipR', 'KneeR', 'AnkleR']
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
to_blender = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1)
to_game = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)
ease = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))


def turn(a, axis):
    c, s = math.cos(a), math.sin(a); return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


# ------------------------------------------------------------------ joints
def empty(name, parent, at, **extra):
    e = bpy.data.objects.new(name, None); scn.collection.objects.link(e); e.parent = parent; e.location = to_blender(np.array([at], float))[0]
    for k, v in extra.items():
        e[k] = v
    return e


def chain(a, b, t):
    """b as seen from a, with a turned back by t about X."""
    return turn(-t, 'x') @ np.array([0, b[0] - a[0], b[1] - a[1]])


up = lambda a, b: math.atan2(b[1] - a[1], b[0] - a[0])  # how far a bone leans forward from straight up
lean1, lean2 = up(maps.NECK1, maps.NECK2), up(maps.NECK2, maps.HEAD); thigh, shin = (math.atan2(-(b[1] - a[1]), a[0] - b[0]) for a, b in ((maps.HIP, maps.KNEE), (maps.KNEE, maps.ANKLE)))
GAPE = 0.27
root = empty('Thornbeak', None, (0, 0, 0)); body = empty('Body', root, (0, 1.2, 0), bind=0.0)
low = 1.2 - LIFT  # the body's joint in the drawing's own heights
neck1 = empty('Neck1', body, (0, maps.NECK1[0] - low, maps.NECK1[1]), bind=lean1)
neck2 = empty('Neck2', neck1, chain(maps.NECK1, maps.NECK2, lean1), bind=lean2 - lean1)
head = empty('Head', neck2, chain(maps.NECK2, maps.HEAD, lean2), bind=-lean2)
empty('Jaw', head, (0, maps.JAW[0] - maps.HEAD[0], maps.JAW[1] - maps.HEAD[1]), bind=GAPE)
empty('Tail', body, (0, maps.TAIL[0] - low, maps.TAIL[1]), bind=0.1)
for s, sx in (('L', 1), ('R', -1)):
    h = empty('Hip' + s, body, (sx * LEG_X, maps.HIP[0] - low, maps.HIP[1]), bind=thigh)
    k = empty('Knee' + s, h, chain(maps.HIP, maps.KNEE, thigh), bind=shin - thigh)
    empty('Ankle' + s, k, chain(maps.KNEE, maps.ANKLE, shin), bind=-shin)


def follow(kind, g):
    """How much each point of the bird, in the drawn pose, follows each joint."""
    W = np.zeros((len(g), len(JOINTS))); J = JOINTS.index; y, z = g[:, 1], g[:, 2]
    along = lambda o, d: ((y - o[0]) * d[0] + (z - o[1]) * d[1]) / math.hypot(*d)
    if kind == 'leg':
        shin_ = ease(along(maps.KNEE, (maps.ANKLE[0] - maps.HIP[0], maps.ANKLE[1] - maps.HIP[1])), -0.12, 0.12); W[:, J('HipL')], W[:, J('KneeL')] = 1 - shin_, shin_
    elif kind in ('foot', 'tail'):
        W[:, J({'foot': 'AnkleL', 'tail': 'Tail'}[kind])] = 1
    else:
        a = ease(along(maps.NECK1, (maps.NECK2[0] - maps.NECK1[0], maps.NECK2[1] - maps.NECK1[1])), -0.14, 0.14) * ease(z, 0.42, 0.62)
        b = ease(along(maps.NECK2, (maps.HEAD[0] - maps.NECK1[0], maps.HEAD[1] - maps.NECK1[1])), -0.13, 0.13) * a
        c = ease(along(maps.HEAD, (0.6, 0.8)), -0.08, 0.08) * b
        # the jaw: what lies below a line from the corner of the mouth through the gap
        dy, dz = y - maps.JAW[0], z - maps.JAW[1]; d = ease(-np.arctan2(dy, np.maximum(dz, 1e-4)), 0.10, 0.27) * ease(dz, 0.0, 0.10) * (dz < 0.572) * c  # beyond the lower beak's tip hangs the hook of the upper one
        W[:, J('Body')], W[:, J('Neck1')], W[:, J('Neck2')], W[:, J('Head')], W[:, J('Jaw')] = 1 - a, a - b, b - c, c - d, d
    return W


# ------------------------------------------------------------------ the measured halves
def half(kind):
    v, q, see = getattr(maps, kind)(); me = bpy.data.meshes.new(kind); me.from_pydata(to_blender(v).tolist(), [], q.tolist())
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(1, 0, 0), clear_inner=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.to_mesh(me); n = len(bm.faces); bm.free()
    ob = bpy.data.objects.new(kind, me); scn.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    p = to_game(np.array([a.co[:] for a in me.vertices])); d = ob.modifiers.new('thin', 'DECIMATE'); d.ratio = PARTS[kind][0] / n
    if kind == 'body':  # the head keeps more, and the seam keeps its line
        keep = np.where((p[:, 2] > 1.05) & (p[:, 1] > 2.15), 0.25, 1.0); vg = ob.vertex_groups.new(name='give')
        for w in (0.25, 1.0):
            vg.add(np.flatnonzero(keep == w).tolist(), w, 'REPLACE')
        d.vertex_group = 'give'; d.vertex_group_factor = 1.0
    bpy.ops.object.modifier_apply(modifier='thin')
    bm = bmesh.new(); bm.from_mesh(me)
    for e in bm.edges:
        if e.is_boundary:
            for a in e.verts:
                a.co.x = 0
    bm.verts.ensure_lookup_table(); seen = set(); lone = []
    for s in bm.verts:  # loose crumbs
        if s in seen:
            continue
        part, todo = [], [s]; seen.add(s)
        while todo:
            a = todo.pop(); part.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in seen:
                    seen.add(b); todo.append(b)
        if len(part) < 20:
            lone += part
    bmesh.ops.delete(bm, geom=lone, context='VERTS'); bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.normal_update(); bm.verts.index_update()
    g = to_game(np.array([a.co[:] for a in bm.verts])); n = np.array([a.normal[:] for a in bm.verts]); n = to_game(n)
    tri = np.array([[a.index for a in f.verts] for f in bm.faces]); bm.free(); bpy.data.objects.remove(ob); print('%s: %d triangles' % (kind, len(tri)))
    edge = np.abs(g[:, 0]) < 1e-5; n[edge, 0] = 0; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return dict(kind=kind, g=g, n=n, tri=tri, see=see)


def unwrap(part, slot):
    """Each face lies flat in the view it faces most, and neighbours agree with each other so that the pieces stay large."""
    g, tri = part['g'], part['tri']; c = g[tri]; fn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); mid = c.mean(1)
    fine = (mid[:, 2] > 1.12) & (mid[:, 1] > 2.2) if part['kind'] == 'body' else np.zeros(len(tri), bool)
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1); f = np.tile(np.arange(len(tri)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]
    same = (e[1:] == e[:-1]).all(1); pairs = np.stack([f[:-1][same], f[1:][same]], 1)
    k = 0.8 if part['kind'] == 'body' else 1.0; own = np.stack([fn[:, 0], fn[:, 1] * k, -fn[:, 1] * k, fn[:, 2] * k, -fn[:, 2] * k], 1); face = own
    for _ in range(12):
        t = face.copy()
        for a in (0, 1):
            np.add.at(t, pairs[:, a], face[pairs[:, 1 - a]] * 0.8)
        face = t / 3.4 * 0.75 + 0.25 * own
    view = face.argmax(1)
    for _ in range(25):  # crumbs join the piece beside them
        ok = (view[pairs[:, 0]] == view[pairs[:, 1]]) & (fine[pairs[:, 0]] == fine[pairs[:, 1]]); q = pairs[ok]
        _, piece = csgraph.connected_components(sparse.coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(tri),) * 2), directed=False)
        crumb = np.bincount(piece)[piece] < 25; vote = np.zeros((len(tri), 5))
        for a in (0, 1):
            i, j = pairs[:, a], pairs[:, 1 - a]; ok = crumb[i] & (view[i] != view[j]); np.add.at(vote, (i[ok], view[j[ok]]), np.maximum(own[i[ok], view[j[ok]]], 0.01))
        go = vote.max(1) > 0; view[go] = vote[go].argmax(1)
    lost = np.take_along_axis(own, view[:, None], 1)[:, 0] < 0.15; view[lost] = own[lost].argmax(1)
    flats = [lambda p: (-p[..., 2], p[..., 1]), lambda p: (p[..., 0], -p[..., 2]), lambda p: (p[..., 0], p[..., 2]), lambda p: (p[..., 0], p[..., 1]), lambda p: (-p[..., 0], p[..., 1])]
    uv = np.empty((len(tri), 3, 2))
    for i in range(5):
        m = view == i; uv[m] = np.stack(flats[i](c[m]), -1) * (PARTS[part['kind']][1] * np.where(fine[m], 1.9, 1.0))[:, None, None] + np.stack([i * 9 + fine[m] * 4, np.full(m.sum(), slot * 9)], 1)[:, None]
    part['uv'] = uv


def pack(parts):
    g = np.concatenate([p['g'] + [0, 0, 10 * i] for i, p in enumerate(parts)]); off = np.cumsum([0] + [len(p['g']) for p in parts]); tri = np.concatenate([p['tri'] + o for p, o in zip(parts, off)])
    me = bpy.data.meshes.new('atlas'); me.from_pydata(g.tolist(), [], tri.tolist()); ob = bpy.data.objects.new('atlas', me); scn.collection.objects.link(ob)
    bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active = ob; ob.select_set(True); uv = np.concatenate([p['uv'] for p in parts]) * 0.1
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv.ravel())
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, margin=0.0015, margin_method='FRACTION', shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(len(tri) * 6); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 3, 2); bpy.data.objects.remove(ob); at = 0
    for p in parts:
        p['uv'] = uv[at:at + len(p['tri'])]; at += len(p['tri'])


# ------------------------------------------------------------------ textures
def dress(col, plume, rust, belly, other, k):
    """The same feathers in another kind's colours: k says what a texel is (plume, rust, belly, anything else)."""
    lum = (col @ [0.3, 0.59, 0.11])[:, None]; out = col * other * k[:, 3:]
    for i, (c, gain, power) in enumerate((plume, rust, belly)):
        out = out + k[:, i:i + 1] * np.array(c) * gain * np.maximum(lum, 1e-3) ** power
    return np.clip(out, 0, 1)


def textures(parts):
    T = np.full((ATLAS, ATLAS), -1, np.int32); L = np.zeros((ATLAS, ATLAS, 3), np.float32); uv = np.concatenate([p['uv'] for p in parts]); px = uv * [ATLAS, -ATLAS] + [0, ATLAS] - 0.5
    lo = np.maximum(np.floor(px.min(1)).astype(int), 0); hi = np.minimum(np.ceil(px.max(1)).astype(int), ATLAS - 1)
    for i in range(len(px)):
        a, b, c = px[i]; (x0, y0), (x1, y1) = lo[i], hi[i]; area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-9:
            continue
        X = np.arange(x0, x1 + 1)[None, :]; Y = np.arange(y0, y1 + 1)[:, None]
        v = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / area; w = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / area; u = 1 - v - w
        m = (u >= -0.01) & (v >= -0.01) & (w >= -0.01); T[y0:y1 + 1, x0:x1 + 1][m] = i; L[y0:y1 + 1, x0:x1 + 1][m] = np.stack([u, v, w], -1)[m]
    on = T >= 0; print('atlas %.0f %% used' % (100 * on.mean())); t_all, l_all = T[on], L[on]
    col, nor, rough, sort = np.zeros((len(t_all), 3)), np.zeros((len(t_all), 3)), np.zeros(len(t_all)), np.zeros((len(t_all), 4)); at = 0
    for p in parts:
        n_ = len(p['tri']); me = (t_all >= at) & (t_all < at + n_); t, l = t_all[me] - at, l_all[me][..., None]; at += n_; g, tri, uv = p['g'], p['tri'], p['uv']
        P = (g[tri[t]] * l).sum(1); N = (p['n'][tri[t]] * l).sum(1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        c, fine = maps.paint(p['kind'], P, N, p['see'])
        if p['kind'] == 'body':  # the roof and floor of the mouth, which no drawing shows
            dy, dz = P[:, 1] - maps.JAW[0], P[:, 2] - maps.JAW[1]; a = -np.arctan2(dy, np.maximum(dz, 1e-4)); m = ease(np.abs(N[:, 1]), 0.35, 0.6) * ease(dz, 0.02, 0.06) * ease(dz, 0.50, 0.42) * np.where(N[:, 1] < 0, (a > -0.06) & (a < 0.18), (a > 0.12) & (a < 0.42))
            c = c * (1 - m[:, None]) + m[:, None] * np.array([0.30, 0.09, 0.09]); fine = fine * (1 - 0.8 * m[:, None])
        col[me] = c
        # the fine slope along the atlas's own right and up, as the game's shader will rebuild it
        e1, e2 = g[tri[:, 1]] - g[tri[:, 0]], g[tri[:, 2]] - g[tri[:, 0]]; d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
        unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); side = lambda a: unit(a[t] - N * (a[t] * N).sum(1, keepdims=True))
        R, U = side((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det), side((e2 * d1[:, :1] - e1 * d2[:, :1]) / det); nor[me] = unit(np.stack([(fine * R).sum(1), (fine * U).sum(1), np.ones(len(t))], 1))
        r, gr, b = c.T; lum = c @ [0.3, 0.59, 0.11]; sat = (c.max(1) - c.min(1)) / np.maximum(c.max(1), 0.02); k = np.zeros((len(c), 4))
        red = ease(r - gr, 0.10, 0.22) * ease((r - gr) - 1.6 * (gr - b), 0.0, 0.08); tan = ease(sat, 0.22, 0.40) * (1 - red); bare = np.zeros(len(c))
        if p['kind'] == 'body':  # face, beak and mouth keep their own colours
            bare = np.maximum(ease(P[:, 2], 1.36, 1.46) * ease(P[:, 1], 2.0, 2.1), ease(np.hypot(P[:, 1] - maps.EYE[0], P[:, 2] - maps.EYE[1]), 0.10, 0.06))
        elif p['kind'] == 'leg':
            bare = 1 - ease(P[:, 1], 0.50, 0.56)
        elif p['kind'] == 'tail':
            bare = ease(lum, 0.42, 0.55) * ease(P[:, 2], 0.5, 0.7)
        else:
            bare += 1
        k[:, 0], k[:, 1], k[:, 2], k[:, 3] = (1 - red - tan) * (1 - bare), red * (1 - bare), tan * (1 - bare), bare; sort[me] = k
        horn = {'body': ease(P[:, 2], 1.47, 1.55), 'thorn': 1.0, 'foot': ease(0.22 - lum, 0, 0.1), 'tail': bare}.get(p['kind'], 0); rough[me] = 0.88 - 0.36 * horn - 0.12 * bare * (1 - horn)
    fill = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)  # bleed past the edges of the pieces

    def save(name, a, q, size=ATLAS):
        im = np.zeros((ATLAS, ATLAS, 3)); im[on] = a; im = Image.fromarray(np.uint8(np.clip(im[tuple(fill)] * 255 + 0.5, 0, 255)))
        (im if size == ATLAS else im.resize((size, size), Image.LANCZOS)).save(os.path.join(TEX, f'thornbeak-{name}.jpg'), quality=q, subsampling=0 if name == 'normal' else 2)
    save('color', col, 86); save('normal', nor * 0.5 + 0.5, 84); save('rough', np.stack([np.zeros(len(rough)), rough, np.zeros(len(rough))], 1), 80, 1024)
    save('ashen', dress(col, ((1.0, 0.90, 0.76), 1.05, 0.85), ((1.0, 0.68, 0.24), 1.35, 0.8), ((1.0, 0.88, 0.70), 1.1, 0.8), (1.0, 0.97, 0.92), sort), 86)
    save('bloodcrest', dress(col, ((0.88, 0.80, 0.85), 0.72, 1.05), ((1.0, 0.09, 0.07), 0.85, 0.95), ((1.0, 0.62, 0.50), 0.72, 1.0), (0.72, 0.64, 0.62), sort), 86)


# ------------------------------------------------------------------ putting it together
def together(parts):
    P = {p['kind']: p for p in parts}; V, F, UV, W, K = [], [], [], [], [0]; mirror = np.array([-1, 1, 1])

    def put(kind, place, weights, flips):
        """Adds the half and its mirror, moved into the drawn pose by place(points, side)."""
        p = P[kind]
        for f in flips:
            g = place(p['g'] * (mirror if f[0] < 0 else 1)) * (mirror if f[1] < 0 else 1); tri = p['tri'] + K[0]; uv = p['uv']; w = weights(g * (mirror if f[1] < 0 else 1))
            if f[1] < 0:
                w = w.copy(); w[:, 6:9], w[:, 9:12] = w[:, 9:12].copy(), w[:, 6:9].copy()
            if f[0] * f[1] < 0:
                tri, uv = tri[:, ::-1], uv[:, ::-1]
            V.append(g); F.append(tri); UV.append(uv); W.append(w); K[0] += len(g)
    both, four = ((1, 1), (-1, 1)), ((1, 1), (-1, 1), (1, -1), (-1, -1))
    put('body', lambda g: g, lambda g: follow('body', g), both)
    put('leg', lambda g: g + [LEG_X, 0, 0], lambda g: follow('leg', g), four)
    put('foot', lambda g: g + [LEG_X, 0, maps.ANKLE[1]], lambda g: follow('foot', g), four)
    tilt = turn(math.pi + maps.TAIL_LIFT, 'x')  # the fan is measured lying forward
    put('tail', lambda g: (g * [1, -1, 1]) @ tilt.T + [0, maps.TAIL[0], maps.TAIL[1] + 0.06], lambda g: follow('tail', g), both)
    # thorns down the back, a smaller row on each side, and the crest of horns: height is looked up on the measured back
    see = P['body']['see']; h, ys, zs = see['h'], see['y'], see['z']

    def back(x, z):
        c = np.argmin(np.abs(zs - z)); return ys[np.flatnonzero(h[:, c] > max(abs(x), 0.02))[0]]
    row = [(0.58, 0.25, 0.55), (0.41, 0.34, 0.6), (0.21, 0.41, 0.62), (0.0, 0.43, 0.62), (-0.21, 0.40, 0.62), (-0.42, 0.35, 0.65), (-0.62, 0.28, 0.7), (-0.80, 0.21, 0.75)]
    spikes = [(0.0, back(0, z), z, size, lean, 0.0) for z, size, lean in row] + [(0.20, back(0.20, z), z, size * 0.62, lean + 0.05, 0.45) for z, size, lean in [(a - 0.10, s, t) for a, s, t in row[1:6]]]
    spikes += [(0.0, 2.655, 1.17, 0.36, 1.15, 0.0), (0.075, 2.63, 1.19, 0.30, 1.2, 0.28), (0.125, 2.52, 1.13, 0.20, 1.35, 0.55)]
    for x, y, z, size, lean, out in spikes:
        M = (turn(-out, 'z') @ turn(-lean, 'x')) * size; base = np.array([x, y, z]) - M @ np.array([0, 0.13, 0])
        put('thorn', lambda g: g @ M.T + base, lambda g: np.repeat(follow('body', np.array([[x, y, z]])), len(g), 0), both if x == 0 else four)
    V, F, UV, W = (np.concatenate(a) for a in (V, F, UV, W)); V = V + [0, LIFT, 0]
    me = bpy.data.meshes.new('Skin'); me.from_pydata(to_blender(V).tolist(), [], F.tolist()); me.uv_layers.new(name='UVMap').data.foreach_set('uv', UV.ravel())
    top = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, top, 1); w /= w.sum(1, keepdims=True)
    me.attributes.new('_JOINT', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', top.astype(np.float32).ravel()); me.attributes.new('_WEIGHT', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', w.astype(np.float32).ravel())
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if v.is_boundary], dist=1e-5)  # join the halves
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me); bm.free(); me.validate(); ob = bpy.data.objects.new('Skin', me); scn.collection.objects.link(ob); ob.parent = root; me.materials.append(bpy.data.materials.new('Skin')); return ob


def shade(ob):
    """Contact shadows baked into the vertex colours."""
    me = ob.data; scn.world = bpy.data.worlds.new('BakeWorld'); scn.world.light_settings.distance = 0.35
    scn.render.engine = 'CYCLES'; scn.cycles.device = 'CPU'; scn.cycles.samples = 48; scn.render.bake.target = 'VERTEX_COLORS'
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob; me.color_attributes.active_color = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); bpy.ops.object.bake(type='AO')
    a = np.empty(len(me.vertices) * 4, np.float32); me.color_attributes['Col'].data.foreach_get('color', a); k = 0.5 + 0.5 * np.minimum(1, np.clip(a.reshape(-1, 4)[:, 0], 0, 1) * 1.35); me.color_attributes['Col'].data.foreach_set('color', np.stack([k, k, k, np.ones_like(k)], 1).astype(np.float32).ravel())


def eyes(see):
    c, r = np.argmin(np.abs(see['z'] - maps.EYE[1])), np.argmin(np.abs(see['y'] - maps.EYE[0])); out = see['h'][r - 3:r + 4, c - 3:c + 4].max()
    for name, size, sink in (('Eye', maps.EYE_R, 0.68), ('Pupil', 0.016, -0.42)):
        me = bpy.data.meshes.new(name); bm = bmesh.new()
        for sx in (1, -1):
            x = out - maps.EYE_R * sink if name == 'Eye' else out + maps.EYE_R * (1 - 0.68) - 0.0125
            m = bpy.data.objects.new('t', None); m.location = to_blender(np.array([[sx * x, maps.EYE[0] - maps.HEAD[0], maps.EYE[1] - maps.HEAD[1]]]))[0]; bpy.context.view_layer.update()
            bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=size, matrix=m.matrix_basis)
        for f in bm.faces:
            f.smooth = True
        bm.to_mesh(me); bm.free(); me.materials.append(bpy.data.materials.new(name)); ob = bpy.data.objects.new(name + 's', me); scn.collection.objects.link(ob); ob.parent = head


parts = [half(k) for k in PARTS]
for i, p in enumerate(parts):
    unwrap(p, i)
pack(parts); textures(parts); skin = together(parts); shade(skin); eyes(parts[0]['see'])
print('THORNBEAK: %d triangles' % len(skin.data.polygons))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_yup=True, export_apply=True, export_cameras=False, export_lights=False, export_extras=True,
                          export_attributes=True, export_all_vertex_colors=False, export_vertex_color='NAME', export_vertex_color_name='Col')
print('EXPORTED', OUT, os.path.getsize(OUT), 'bytes')
