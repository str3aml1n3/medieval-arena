"""Builds the hero (an original medieval sell-sword) from his Nano Banana drawings and exports glTF.

Run:  python3.13 -m venv v && v/bin/pip install 'bpy==5.3.*' scipy Pillow && v/bin/python tools/build_hero.py -- models/hero.glb
(or Blender 5.3 with scipy and Pillow added to its Python: blender --background --factory-startup --python tools/build_hero.py -- models/hero.glb)

His whole body, head to boots, is measured from the normal and depth maps in art/hero (see hero_maps.py) in the pose they
were drawn in, arms held out. Here that shape is thinned to a game mesh, unwrapped, given textures (textures/hero-color,
-normal and -metal.jpg, projected from the same drawings) and tied to the joints game.js moves (Hips, Spine, Neck, Head,
Shoulder/Elbow/Hand L/R, Hip/Knee L/R), which are plain named nodes placed where his own joints are.

What game.js needs to know travels in the file: each vertex follows up to three joints (_JOINT numbers from JOINTS, and
their _WEIGHT); `bind` on a joint is how far it is turned about Z in the drawn pose; `grip` on a hand is where the fist holds.
The sword (grip at origin, blade along +Z) and the scabbard are modelled here, and are separate root nodes so the game can
move the sword between hand and hip. Built in game space (Y up, +Z forward), converted to Blender axes on the fly.
"""
import bpy, bmesh, math, os, sys
import numpy as np
from PIL import Image
from mathutils import Vector, Matrix, noise
from scipy import ndimage as nd, sparse
from scipy.sparse import csgraph
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hero_maps as maps

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else 'hero.glb')
TEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'textures')
TRIANGLES = 64000
ATLAS = 2048
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
V = lambda x, y, z: Vector((x, y, z))
TAU = 2 * math.pi


def G(v):
    return Vector((v[0], -v[2], v[1]))


# ------------------------------------------------------------------ materials (named; the game swaps in its own)
MAT_ORDER = ['Leather', 'Iron', 'Brass', 'Metal']
REPEAT = {'Leather': 5.0, 'Iron': 6.0, 'Brass': 6.0, 'Metal': 4.0}  # how often each one's texture repeats per metre
MATS = {n: bpy.data.materials.new(n) for n in MAT_ORDER + ['Body']}


# ------------------------------------------------------------------ geometry helpers (game space)
class Part:
    def __init__(self):
        self.bm = bmesh.new()
        self.col = self.bm.verts.layers.float_color.new('Col')
        self.uv = self.bm.loops.layers.uv.new('UVMap')

    def add(self, verts, faces, mat, tints, uvs=None):
        """uvs: per face, one (u, v) per corner, in texture repeats; without it the part is box-projected."""
        vs = []
        for p, t in zip(verts, tints):
            v = self.bm.verts.new(G(p)); v[self.col] = (*t, 1.0) if hasattr(t, '__len__') else (t, t, t, 1.0); vs.append(v)
        mi = MAT_ORDER.index(mat); rep = REPEAT[mat]
        for k, f in enumerate(faces):
            if len(set(f)) < 3:
                continue
            try:
                face = self.bm.faces.new([vs[i] for i in f])
            except ValueError:
                continue
            face.material_index = mi; face.smooth = True
            if uvs:
                for lp, uv in zip(face.loops, uvs[k]):
                    lp[self.uv].uv = uv
            else:
                q = [verts[i] for i in f]; n = (q[1] - q[0]).cross(q[2] - q[0]); ax = max(range(3), key=lambda m: abs(n[m]))
                for lp, c in zip(face.loops, q):
                    lp[self.uv].uv = [(c.z, c.y), (c.x, c.z), (c.x, c.y)][ax][0] * rep, [(c.z, c.y), (c.x, c.z), (c.x, c.y)][ax][1] * rep


def frames(path, up_hint):
    out = []
    for i in range(len(path)):
        t = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
        h = up_hint if abs(t.dot(up_hint)) < 0.95 else V(1, 0, 0)
        side = t.cross(h).normalized(); up = side.cross(t).normalized()
        out.append((side, up))
    return out


def resample(rows, n):
    """Linearly resample a list of equal-length tuples to n rows (more rings → room for surface detail)."""
    out = []
    for k in range(n):
        x = k / (n - 1) * (len(rows) - 1); i = min(len(rows) - 2, int(x)); u = x - i
        out.append(tuple(a + (b - a) * u for a, b in zip(rows[i], rows[i + 1])))
    return out


def tube(part, path, radii, mat, n=16, tip=None, cap=True, up_hint=V(0, 0, 1), tint=1.0, mod=None, grad=(1.0, 1.0), endcap=True):
    fr = frames(path, up_hint)
    verts, faces, tints, uvs = [], [], [], []
    L = len(path); rep = REPEAT[mat]
    around = max(1, round(TAU * sum(rx + ry for rx, ry in radii) / (2 * L) * rep))  # whole repeats, so it closes
    vv = [0.0]
    for p, q in zip(path, path[1:]):
        vv.append(vv[-1] + (q - p).length * rep)
    for i, (p, (s, u)) in enumerate(zip(path, fr)):
        rx, ry = radii[i]
        g = grad[0] + (grad[1] - grad[0]) * i / max(1, L - 1)
        for j in range(n):
            a = TAU * j / n
            k = mod(i, a) if mod else 1.0
            verts.append(p + s * (math.cos(a) * rx * k) + u * (math.sin(a) * ry * k))
            tints.append((tint(i, j) if callable(tint) else tint) * g)
    for i in range(L - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
            u0, u1 = j / n * around, (j + 1) / n * around
            uvs.append(((u0, -vv[i]), (u1, -vv[i]), (u1, -vv[i + 1]), (u0, -vv[i + 1])))
    disc = lambda i, j: (math.cos(TAU * j / n) * radii[i][0] * rep, math.sin(TAU * j / n) * radii[i][1] * rep)
    t0 = tint(0, 0) if callable(tint) else tint
    if cap:
        c = len(verts); verts.append(path[0].copy()); tints.append(t0 * grad[0])
        for j in range(n):
            faces.append((c, (j + 1) % n, j)); uvs.append(((0, 0), disc(0, j + 1), disc(0, j)))
    if endcap:
        end = tip if tip is not None else path[-1].copy()
        c = len(verts); verts.append(end); tints.append(t0 * grad[1])
        base = (L - 1) * n
        for j in range(n):
            faces.append((base + j, base + (j + 1) % n, c)); uvs.append((disc(-1, j), disc(-1, j + 1), (0, 0)))
    part.add(verts, faces, mat, tints, uvs)


def ellipsoid(part, center, radii, mat, seg=20, rings=14, deform=None, rot=None, tint=1.0):
    verts, faces, tints = [], [], []

    def xf(p):
        if deform:
            p = deform(p)
        if rot:
            p = rot @ p
        return center + p
    for r in range(1, rings):
        th = math.pi * r / rings
        for s in range(seg):
            ph = TAU * s / seg
            verts.append(xf(V(math.sin(th) * math.sin(ph) * radii[0], math.cos(th) * radii[1], math.sin(th) * math.cos(ph) * radii[2]))); tints.append(tint)
    top = len(verts); verts.append(xf(V(0, radii[1], 0))); tints.append(tint)
    bot = len(verts); verts.append(xf(V(0, -radii[1], 0))); tints.append(tint)
    for r in range(rings - 2):
        for s in range(seg):
            a, b = r * seg + s, r * seg + (s + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    last = (rings - 2) * seg
    for s in range(seg):
        faces.append((top, (s + 1) % seg, s)); faces.append((bot, last + s, last + (s + 1) % seg))
    part.add(verts, faces, mat, tints)


# ------------------------------------------------------------------ joints, where the drawings show them (metres above his soles)
LIFT = 0.045  # the game's stances put the soles this far above the hero's origin with the legs straight
P_ = dict(Shoulder=(0.222, 1.465, -0.020), Elbow=(0.366, 1.216, -0.010), Hand=(0.452, 1.050, 0.012), Fist=(0.492, 0.978, 0.036), Hip=(0.100, 0.895, 0.0), Knee=(0.112, 0.495, -0.005))
JOINTS = ['Hips', 'Spine', 'Neck', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'HipR', 'KneeR']
OBJS = []


def empty(name, parent, offset, **extra):
    e = bpy.data.objects.new(name, None); scn.collection.objects.link(e); e.empty_display_size = 0.05
    e.parent = parent; e.location = G(offset)
    for k, v in extra.items():
        e[k] = v
    return e


root = empty('Hero', None, (0, 0, 0))
hips = empty('Hips', root, (0, 0.98, 0))
spine = empty('Spine', hips, (0, 0.1, 0))
neck = empty('Neck', spine, (0, 1.545 + LIFT - 1.08, -0.01))
empty('Head', neck, (0, 0.085, 0))
lean = lambda a, b: math.atan2(b[0] - a[0], a[1] - b[1])  # how far a limb is held out from straight down
upper, fore = lean(P_['Shoulder'], P_['Elbow']), lean(P_['Elbow'], P_['Hand'])
for side, sx in (('L', 1), ('R', -1)):
    down = lambda a, b, t: Matrix.Rotation(-t, 3, 'Z') @ (Vector(P_[b]) - Vector(P_[a]))
    flip = lambda v: (v.x * sx, v.y, v.z)
    sh = empty('Shoulder' + side, spine, (sx * P_['Shoulder'][0], P_['Shoulder'][1] + LIFT - 1.08, P_['Shoulder'][2]), bind=sx * upper)
    el = empty('Elbow' + side, sh, flip(down('Shoulder', 'Elbow', upper)), bind=sx * (fore - upper))
    empty('Hand' + side, el, flip(down('Elbow', 'Hand', fore)), grip=list(flip(down('Hand', 'Fist', fore))))
    hp = empty('Hip' + side, hips, (sx * P_['Hip'][0], P_['Hip'][1] + LIFT - 0.98, P_['Hip'][2]))
    empty('Knee' + side, hp, (sx * (P_['Knee'][0] - P_['Hip'][0]), P_['Knee'][1] - P_['Hip'][1], P_['Knee'][2] - P_['Hip'][2]))


def follow(g, link):
    """How much each point of the body follows each joint. Told from where it lies along the limbs, then evened out over
    the surface so that cloth and skin stretch gradually."""
    W = np.zeros((len(g), len(JOINTS))); J = JOINTS.index; ax, y, z = np.abs(g[:, 0]), g[:, 1], g[:, 2]
    ease = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
    p = np.stack([ax, y, z], 1); a, b, h, f = (np.array(P_[k]) for k in ('Shoulder', 'Elbow', 'Hand', 'Fist'))
    line = lambda o, e: (p - o) @ ((e - o) / np.linalg.norm(e - o))  # distance along a bone
    off = np.linalg.norm((p - a - np.outer(line(a, b), (b - a) / np.linalg.norm(b - a)))[:, :2], axis=1)
    arm = ease(line(a, b), -0.03, 0.09) * np.where(ax > 0.29, 1, 1 - ease(off, 0.085, 0.115)) * (y < 1.62)
    leg = np.where(y > 0.645, 0.85 * ease(-y, -0.86, -0.67) * ease(ax, 0.0, 0.05), 1.0) * (1 - arm)  # the skirt lifts with the thighs
    skull = ease(y, 1.555, 1.60) * np.where(z < -0.03, ease(y, 1.60, 1.66), 1) * (1 - arm)          # the hood stays on his back
    rest = 1 - np.maximum(np.maximum(arm, leg), skull); up = ease(y, 0.975, 1.095)
    W[:, J('Hips')], W[:, J('Spine')], W[:, J('Neck')] = rest * (1 - up), rest * up, skull
    fore, hand, shin = ease(line(b, h), -0.045, 0.045), ease(line(h, f), -0.025, 0.020), ease(-y, -P_['Knee'][1] - 0.045, -P_['Knee'][1] + 0.045)
    for s, m in (('L', g[:, 0] >= 0), ('R', g[:, 0] < 0)):
        W[m, J('Shoulder' + s)] = (arm * (1 - fore))[m]; W[m, J('Elbow' + s)] = (arm * fore * (1 - hand))[m]; W[m, J('Hand' + s)] = (arm * fore * hand)[m]
        W[m, J('Hip' + s)] = (leg * (1 - shin))[m]; W[m, J('Knee' + s)] = (leg * shin)[m]
    A = sparse.coo_matrix((np.ones(len(link) * 2), (np.r_[link[:, 0], link[:, 1]], np.r_[link[:, 1], link[:, 0]])), shape=(len(g),) * 2).tocsr()
    A = sparse.diags(1 / np.maximum(A.sum(1).A1 if hasattr(A.sum(1), 'A1') else np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(8):
        W = 0.5 * W + 0.5 * (A @ W)
    return W


# ------------------------------------------------------------------ the body: thin the measured shape, unwrap it, tie it to the joints
def make_body():
    shape = maps.calibrate(); v, q, see = maps.mesh(shape, maps.solve(shape)); print('measured shape: %d faces' % len(q))
    me = bpy.data.meshes.new('Body'); me.from_pydata(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).tolist(), [], q.tolist())
    ob = bpy.data.objects.new('Body', me); scn.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    # thin it, but keep the face and hands finer: the weight says how readily a part gives up its triangles
    y, x = v[:, 1], np.abs(v[:, 0])
    keep = np.where((y > 1.58) & (v[:, 2] > -0.02), 0.12, np.where((y > 1.55) | ((x > 0.44) & (y < 1.07)), 0.45, 1.0))
    vg = ob.vertex_groups.new(name='give')
    for w in np.unique(keep):
        vg.add(np.flatnonzero(keep == w).tolist(), float(w), 'REPLACE')
    d = ob.modifiers.new('thin', 'DECIMATE'); d.ratio = TRIANGLES / (2 * len(q)); d.vertex_group = 'give'; d.vertex_group_factor = 1.0
    bpy.ops.object.modifier_apply(modifier='thin'); ob.vertex_groups.clear()
    bm = bmesh.new(); bm.from_mesh(me); lone = []  # loose crumbs
    seen = set()
    for s in bm.verts:
        if s in seen:
            continue
        part, todo = [], [s]; seen.add(s)
        while todo:
            a = todo.pop(); part.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in seen:
                    seen.add(b); todo.append(b)
        if len(part) < 400:
            lone += part
    bmesh.ops.delete(bm, geom=lone, context='VERTS'); bmesh.ops.triangulate(bm, faces=bm.faces[:])
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me); bm.free(); me.validate(); me.update()

    nf = len(me.polygons); N = np.empty(nf * 3); me.polygons.foreach_get('normal', N); N = N.reshape(-1, 3)
    n = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1)  # game axes
    tri = np.array([p.vertices[:] for p in me.polygons]); co = np.array([p.co[:] for p in me.vertices]); g = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1)
    link = np.array(me.edge_keys)
    W = follow(g, link); limb = np.array([0, 0, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5])[W.argmax(1)][tri[:, 0]]  # torso, head, arms, legs
    mid = g[tri].mean(1); out = (limb == 0) & (np.abs(mid[:, 0]) > 0.235) & (mid[:, 1] > 1.1); limb[out] = np.where(mid[out, 0] > 0, 2, 3)  # the shoulder plates go with the arms

    # unwrap: each face lies flat in the view it faces most (front, back, his two sides, above and below), limb by limb
    edges = {}; pairs = []
    for f in me.polygons:
        for k in f.edge_keys:
            if k in edges:
                pairs.append((edges[k], f.index))
            else:
                edges[k] = f.index
    pairs = np.array(pairs); own = np.stack([n[:, 2], -n[:, 2], n[:, 0], -n[:, 0], n[:, 1] * 0.8, -n[:, 1] * 0.8], 1); face = own
    for _ in range(14):  # neighbours agree with each other, so the pieces stay large
        t = face.copy()
        for a in (0, 1):
            np.add.at(t, pairs[:, a], face[pairs[:, 1 - a]] * 0.8)
        face = t / 3.4 * 0.75 + 0.25 * own
    view = face.argmax(1)
    for _ in range(30):  # crumbs join the piece beside them
        same = (view[pairs[:, 0]] == view[pairs[:, 1]]) & (limb[pairs[:, 0]] == limb[pairs[:, 1]]); e = pairs[same]
        k, piece = csgraph.connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nf, nf)), directed=False)
        small = np.bincount(piece)[piece] < 60; vote = np.zeros((nf, 36))
        for a in (0, 1):
            i, o = pairs[:, a], pairs[:, 1 - a]; ok = small[i] & ((view[i] != view[o]) | (limb[i] != limb[o])); i, o = i[ok], o[ok]
            np.add.at(vote, (i, view[o] * 6 + limb[o]), np.maximum(own[i, view[o]], 0.01))  # rather one that sees it well
        go = vote.max(1) > 0; best = vote[go].argmax(1); view[go], limb[go] = best // 6, best % 6
    lost = np.take_along_axis(own, view[:, None], 1)[:, 0] < 0.2; view[lost] = own[lost].argmax(1)  # never so slanted that its texture smears
    print('unwrapped in %d pieces' % k)
    c = g[tri].mean(1); zoom = np.where(c[:, 1] > 1.575, 1.75, np.where((np.abs(c[:, 0]) > 0.45) & (c[:, 1] < 1.05), 1.3, 1.0))
    flat = [lambda p: (p[..., 0], p[..., 1]), lambda p: (-p[..., 0], p[..., 1]), lambda p: (-p[..., 2], p[..., 1]), lambda p: (p[..., 2], p[..., 1]), lambda p: (p[..., 0], -p[..., 2]), lambda p: (p[..., 0], p[..., 2])]
    uv = np.empty((nf, 3, 2))
    for k in range(6):
        m = view == k; uv[m] = np.stack(flat[k](g[tri[m]]), -1) * zoom[m][:, None, None] * 0.2 + np.stack([k * 3 + limb[m] * 0.5, limb[m] * 3], 1)[:, None]
    layer = me.uv_layers.new(name='UVMap'); layer.data.foreach_set('uv', uv.ravel())
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, margin=0.0015, margin_method='FRACTION', shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(nf * 6); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(nf, 3, 2)
    textures(g, tri, uv, me, see, link, (W[:, :3].sum(1) > 0.4) & ~((np.abs(g[:, 0]) > 0.235) & (g[:, 1] > 1.1)))

    top = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, top, 1); w /= w.sum(1, keepdims=True)
    me.attributes.new('_JOINT', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', top.astype(np.float32).ravel())
    me.attributes.new('_WEIGHT', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', w.astype(np.float32).ravel())
    ob.parent = root; ob.matrix_parent_inverse = Matrix(); ob.location = G((0, LIFT, 0))
    a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.ones(len(me.vertices) * 4, np.float32))
    me.materials.append(MATS['Body']); OBJS.append(ob); return ob


def textures(g, tri, uv, me, see, link, trunk):
    """Fills the atlas: every texel's place on the body is looked up in the drawings."""
    T = np.full((ATLAS, ATLAS), -1, np.int32); L = np.zeros((ATLAS, ATLAS, 3), np.float32); px = uv * [ATLAS, -ATLAS] + [0, ATLAS] - 0.5
    lo = np.maximum(np.floor(px.min(1)).astype(int), 0); hi = np.minimum(np.ceil(px.max(1)).astype(int), ATLAS - 1)
    for i in range(len(tri)):
        a, b, c = px[i]; (x0, y0), (x1, y1) = lo[i], hi[i]; area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-9:
            continue
        X = np.arange(x0, x1 + 1)[None, :]; Y = np.arange(y0, y1 + 1)[:, None]
        v = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / area; w = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / area; u = 1 - v - w
        m = (u >= -0.01) & (v >= -0.01) & (w >= -0.01)
        T[y0:y1 + 1, x0:x1 + 1][m] = i; L[y0:y1 + 1, x0:x1 + 1][m] = np.stack([u, v, w], -1)[m]
    on = T >= 0; t = T[on]; l = L[on][..., None]; print('atlas %.0f %% used' % (100 * on.mean()))
    vn = np.array([p.normal[:] for p in me.vertices]); vn = np.stack([vn[:, 0], vn[:, 2], -vn[:, 1]], 1)
    P = (g[tri[t]] * l).sum(1); N = (vn[tri[t]] * l).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True)
    draw = maps.Drawings(); say = [(a[tri[t]] * (l if a.ndim > 1 else l[..., 0])).sum(1) for a in maps.views(g, vn, see, link, trunk, draw)]
    col, nor, met = maps.project(P, N, *say, see, draw)
    # the fine normal, relative to the mesh: along the atlas's own right and up, as the game's shader will rebuild it
    e1, e2 = g[tri[:, 1]] - g[tri[:, 0]], g[tri[:, 2]] - g[tri[:, 0]]; d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    side = lambda a: unit(a[t] - N * (a[t] * N).sum(1, keepdims=True))
    R, U = side((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det), side((e2 * d1[:, :1] - e1 * d2[:, :1]) / det)
    nor = unit(nor + N * 0.15); k = np.stack([(nor * R).sum(1), (nor * U).sum(1), np.maximum((nor * N).sum(1), 0.25)], 1); k = unit(k)
    lum = col @ [0.3, 0.59, 0.11]; rough = np.where(met > 0.5, 0.62 - 0.35 * lum, np.where((P[:, 1] > 1.55) | ((np.abs(P[:, 0]) > 0.44) & (P[:, 1] < 1.05)), 0.68, 0.88))
    fill = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)  # bleed past the edges of the pieces

    def save(name, a, q):
        im = np.zeros((ATLAS, ATLAS, 3)); im[on] = a; im = im[tuple(fill)]
        Image.fromarray(np.uint8(np.clip(im * 255 + 0.5, 0, 255))).save(os.path.join(TEX, f'hero-{name}.jpg'), quality=q, subsampling=0 if name == 'normal' else 2)
    save('color', col, 88); save('normal', k * 0.5 + 0.5, 88); save('metal', np.stack([np.zeros(len(met)), rough, met], 1), 85)


body = make_body()

def finalize(part, name, parent):
    bm = part.bm
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for e in bm.edges:  # crisp metal edges, smooth everything else
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(48):
            e.smooth = False
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for m in MAT_ORDER:
        me.materials.append(MATS[m])
    ob = bpy.data.objects.new(name, me); scn.collection.objects.link(ob); ob.parent = parent; OBJS.append(ob)
    return ob


# ------------------------------------------------------------------ sword (grip at origin, blade along +Z) and scabbard
P = Part()
GR = [V(0, 0, -0.105 + 0.0052 * k) for k in range(41)]
tube(P, GR, [(0.0165 + 0.0035 * math.sin(math.pi * k / 40),) * 2 for k in range(41)], 'Leather', n=14, up_hint=V(0, 1, 0), mod=lambda i, a: 1 + 0.07 * math.cos(i * 1.55 + a))  # cord-bound grip
ellipsoid(P, V(0, 0, 0.0), (0.0225, 0.0225, 0.006), 'Brass', seg=16, rings=6)
for z in (-0.105, 0.103):
    ellipsoid(P, V(0, 0, z), (0.0205, 0.0205, 0.006), 'Brass', seg=16, rings=6)
ellipsoid(P, V(0, 0, -0.135), (0.036, 0.015, 0.036), 'Iron', seg=28, rings=10, deform=lambda p: V(p.x, max(-0.011, min(0.011, p.y)), p.z))  # wheel pommel
for s2 in (-1, 1):
    ellipsoid(P, V(0, s2 * 0.0105, -0.135), (0.016, 0.004, 0.016), 'Brass', seg=16, rings=6)
GX = [(-0.142, -0.02, 0.012, 0.0135), (-0.13, -0.016, 0.0155, 0.015), (-0.10, -0.009, 0.0115, 0.0105), (-0.05, -0.002, 0.012, 0.0115), (0, 0, 0.0165, 0.017), (0.05, -0.002, 0.012, 0.0115), (0.10, -0.009, 0.0115, 0.0105), (0.13, -0.016, 0.0155, 0.015), (0.142, -0.02, 0.012, 0.0135)]
GX = resample(GX, 25)
tube(P, [V(x, y * 0.3, 0.117 - y * 0.9) for x, y, _, _ in GX], [(w, h) for _, _, w, h in GX], 'Iron', n=10, up_hint=V(0, 1, 0))  # cross-guard, its ends turned to the blade
# blade: lens-edged with a fuller down the first two thirds (a real groove), drawn out to a point
vs, fs, ts = [], [], []
BL = resample([(0.118, 0.0300), (0.4, 0.0272), (0.7, 0.0238), (0.86, 0.0205), (0.96, 0.0145), (1.02, 0.0075), (1.055, 0.0012)], 28)
for z, w in BL:
    f = max(0.0, min(1.0, (0.76 - z) / 0.08)); tk = 0.0062 * (0.45 + 0.55 * w / 0.03)
    g = tk * (1 - 0.62 * f)
    for x, y in ((-1, 0), (-0.42, tk * 0.86), (-0.27, tk * 0.94), (0, g), (0.27, tk * 0.94), (0.42, tk * 0.86), (1, 0), (0.42, -tk * 0.86), (0.27, -tk * 0.94), (0, -g), (-0.27, -tk * 0.94), (-0.42, -tk * 0.86)):
        vs.append(V(x * w, y, z)); ts.append(1.0)
for i in range(len(BL) - 1):
    for j in range(12):
        a, b = i * 12 + j, i * 12 + (j + 1) % 12
        fs.append((a, b, b + 12, a + 12))
P.add(vs, fs, 'Metal', ts)
finalize(P, 'Sword', None)

P = Part()
SC = resample([(0.115, 0.040, 0.0165), (0.5, 0.036, 0.015), (0.9, 0.029, 0.013), (0.99, 0.022, 0.011)], 24)
tube(P, [V(0, 0, z) for z, _, _ in SC], [(w, t) for _, w, t in SC], 'Leather', n=20, up_hint=V(0, 1, 0), tip=V(0, 0, 1.03), mod=lambda i, a: 1 + 0.10 * math.exp(-(math.cos(a) / 0.16) ** 2), tint=0.75)
for z0, z1, w, t in ((0.108, 0.165, 0.044, 0.0205), (0.29, 0.315, 0.0415, 0.0195)):
    tube(P, [V(0, 0, z0), V(0, 0, z0 + 0.006), V(0, 0, z1 - 0.006), V(0, 0, z1)], [(w, t), (w + 0.002, t + 0.002), (w + 0.002, t + 0.002), (w, t)], 'Brass', n=20, up_hint=V(0, 1, 0))
tube(P, [V(0, 0, 0.88), V(0, 0, 0.886), V(0, 0, 0.96), V(0, 0, 1.01)], [(0.033, 0.0165), (0.034, 0.0175), (0.028, 0.015), (0.017, 0.011)], 'Brass', n=20, up_hint=V(0, 1, 0), tip=V(0, 0, 1.045))  # chape
finalize(P, 'Scabbard', None)

# ------------------------------------------------------------------ contact shadows baked into the vertex colours, and wear on the sword
def bake():
    for ob, x in ((bpy.data.objects['Sword'], 10), (bpy.data.objects['Scabbard'], 12)):
        ob.location = (x, 0, 0)  # out of the way, and out of each other's shadow
    scn.world = bpy.data.worlds.new('BakeWorld'); scn.world.light_settings.distance = 0.10
    scn.render.engine = 'CYCLES'; scn.cycles.device = 'CPU'; scn.cycles.samples = 48; scn.render.bake.target = 'VERTEX_COLORS'
    bpy.ops.object.select_all(action='DESELECT')
    for ob in OBJS:
        ob.data.color_attributes.active_color = ob.data.color_attributes.new('AO', 'FLOAT_COLOR', 'POINT'); ob.select_set(True)
    bpy.context.view_layer.objects.active = OBJS[0]; bpy.ops.object.bake(type='AO')
    for ob in OBJS:
        me = ob.data; ao = np.empty(len(me.vertices) * 4, np.float32); me.color_attributes['AO'].data.foreach_get('color', ao); ao = np.clip(ao.reshape(-1, 4)[:, 0], 0, 1)
        col = me.color_attributes['Col']
        if ob.name == 'Body':
            k = 0.45 + 0.55 * np.minimum(1, ao * 1.35); col.data.foreach_set('color', np.stack([k, k, k, np.ones_like(k)], 1).astype(np.float32).ravel())
        else:
            for i, v in enumerate(me.vertices):
                k = (0.45 + 0.55 * ao[i]) * (1 + 0.13 * noise.noise(v.co * 9.0) + 0.06 * noise.noise(v.co * 40.0))
                col.data[i].color = (*(Vector(col.data[i].color[:3]) * k), 1.0)
        me.color_attributes.remove(me.color_attributes['AO'])
    for k in ('Sword', 'Scabbard'):
        bpy.data.objects[k].location = (0, 0, 0)


bake()
print('HERO: %d triangles' % sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in OBJS))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
# colours by name: with 'ACTIVE' Blender 5.3 puts a plain white set first, and that is the one the game reads
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_yup=True, export_apply=True, export_cameras=False, export_lights=False, export_extras=True,
                          export_attributes=True, export_all_vertex_colors=False, export_vertex_color='NAME', export_vertex_color_name='Col')
print('EXPORTED', OUT, os.path.getsize(OUT), 'bytes')
